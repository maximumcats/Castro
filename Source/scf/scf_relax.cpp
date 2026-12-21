#include <numbers>

#include <Castro.H>
#include <fundamental_constants.H>
#include <Gravity.H>
#include <Rotation.H>

using namespace amrex;

#ifdef GRAVITY
#ifdef ROTATION

namespace {

    // Along an isotherm at fixed composition, dH = dP/rho = P_rho d(log rho).
    // Thermodynamic enthalpy e + P/rho would also include T ds.
    struct Barotrope {
        static constexpr int intervals = 4096;
        Real rho_surface;
        Real dlogrho;
        Real surface_pressure;
        Real h_max;
        Gpu::DeviceVector<Real> enthalpy{};

        Barotrope (const MultiFab& state, const Box& domain, Real rho_max)
            : rho_surface(state.min(URHO)),
              enthalpy(intervals + 1)
        {
            if (!(rho_surface > 0 && rho_surface < rho_max)) {
                amrex::Abort("SCF requires an ambient density between zero and the peak density");
            }

            dlogrho = std::log(rho_max / rho_surface) / intervals;

            // The initial model supplies uniform temperature and mass fractions.
            const auto& iv = domain.smallEnd();
            FArrayBox sample(Box(iv, iv), NUM_STATE, The_Pinned_Arena());
            state.copyTo(sample);
            Gpu::streamSynchronize();
            eos_t eos_state;
            eos_state.T = sample(iv, UTEMP);
            for (int n = 0; n < NumSpec; ++n) {
                eos_state.xn[n] = sample(iv, UFS+n) / sample(iv, URHO);
            }
#if NAUX_NET > 0
            for (int n = 0; n < NumAux; ++n) {
                eos_state.aux[n] = sample(iv, UFX+n) / sample(iv, URHO);
            }
#endif
            Vector<Real> h(intervals + 1, 0.0_rt);
            Real prev = 0.0_rt;
            for (int n = 0; n <= intervals; ++n) {
                eos_state.rho = rho_surface * std::exp(n * dlogrho);
                eos(eos_input_rt, eos_state);
                if (!(eos_state.dpdr > 0) || !std::isfinite(eos_state.dpdr)) {
                    amrex::Abort("SCF requires positive isothermal compressibility");
                }
                if (n == 0) {
                    surface_pressure = eos_state.p;
                } else {
                    h[n] = h[n-1] + 0.5_rt * dlogrho * (prev + eos_state.dpdr);
                }
                prev = eos_state.dpdr;
            }
            h_max = h.back();
            for (auto& value : h) {
                value /= h_max;
            }
            Gpu::copy(Gpu::hostToDevice, h.begin(), h.end(), enthalpy.begin());
        }
    };

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real invert_barotrope (Real h, const Real* table, Real rho_surface, Real dlogrho)
    {
        if (h <= 0.0_rt) {
            return rho_surface;
        }
        int lo = 0;
        int hi = Barotrope::intervals;
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            if (table[mid] < h) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const Real fraction = (h - table[lo]) / (table[hi] - table[lo]);
        return rho_surface * std::exp((lo + fraction) * dlogrho);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    GpuArray<Real, 3> displacement (int i, int j, int k, const GeometryData& geomdata)
    {
        GpuArray<Real, 3> r{};
        position(i, j, k, geomdata, r);
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            r[d] -= problem::center[d];
        }
        return r;
    }

    // Interpolate on the finest level containing the entire stencil. Combining
    // independently masked coarse and fine weights need not preserve constants.
    Real surface_phi (Castro& star, int finest, int axis, Real radius)
    {
        for (int lev = finest; lev >= 0; --lev) {
            auto& level = star.getLevel(lev);
            const auto& phi = level.get_new_data(PhiGrav_Type);
            const auto geomdata = level.Geom().data();
            IntVect lower;
            GpuArray<Real, AMREX_SPACEDIM> frac{};
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                Real x = problem::center[d] + (d == axis ? radius : 0.0_rt);
                Real u = (x - geomdata.ProbLo(d)) / geomdata.CellSize(d) - 0.5_rt;
                if (geomdata.Coord() == 1 && d == 0 && axis != d) {
                    u = 0.0_rt;
                }
                lower[d] = static_cast<int>(std::floor(u));
                frac[d] = u - lower[d];
            }
            const Box stencil(lower, lower + IntVect(1));
            if (!phi.boxArray().contains(stencil)) {
                continue;
            }
            FArrayBox values(stencil, 1, The_Pinned_Arena());
            phi.copyTo(values);
            Gpu::streamSynchronize();
            Real result = 0.0_rt;
            for (int corner = 0; corner < (1 << AMREX_SPACEDIM); ++corner) {
                IntVect iv = lower;
                Real weight = 1.0_rt;
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    const int offset = (corner >> d) & 1;
                    iv[d] += offset;
                    weight *= offset ? frac[d] : 1.0_rt - frac[d];
                }
                result += weight * values(iv, 0);
            }
            return result;
        }
        amrex::Abort("SCF surface interpolation stencil lies outside the domain");
        return 0.0_rt;
    }
}

void Castro::scf_relaxation() {

    AMREX_ASSERT(level == 0);

    // First do some sanity checks.

    // Maximum density must be set.

    if (scf_maximum_density <= 0) {
        amrex::Error("castro.scf_maximum_density must be set for SCF relaxation.");
    }

    // Equatorial radius and polar radius must both
    // be positive, and the polar radius cannot be
    // larger than the equatorial radius.

    if (scf_equatorial_radius <= 0) {
        amrex::Error("Equatorial radius must be positive for SCF relaxation.");
    }

    if (scf_polar_radius <= 0) {
        amrex::Error("Polar radius must be positive for SCF relaxation.");
    }

    if (scf_polar_radius > scf_equatorial_radius) {
        amrex::Error("Polar radius must not be larger than equatorial radius for SCF relaxation.");
    }

    // Now do the SCF solve.

    do_hscf_solve();

    // Update the gravitational field. Since we don't need this
    // during the iterations, we only do it once at the end.

    for (int lev = 0; lev <= parent->finestLevel(); ++lev)
    {
        MultiFab& grav_new = getLevel(lev).get_new_data(Gravity_Type);
        gravity->get_new_grav_vector(lev, grav_new, getLevel(lev).state[Gravity_Type].curTime());
    }

    // Perform a final pass to ensure we're consistent with AMR.

    for (int lev = parent->finestLevel()-1; lev >= 0; --lev) {
        getLevel(lev).avgDown();
    }

}

void
Castro::do_hscf_solve()
{

    const int pole = rot_axis - 1;
    const int equator = pole == 0 ? 1 : 0;
    const Real ratio = scf_polar_radius / scf_equatorial_radius;
    Real radius = scf_equatorial_radius;
    if (pole >= AMREX_SPACEDIM || equator >= AMREX_SPACEDIM || geom.IsSPHERICAL() ||
        (ratio < 1 && (!do_rotation || !rotation_include_centrifugal))) {
        amrex::Abort("SCF requires a Cartesian or RZ star with a consistent rotation axis");
    }

    if (scf_relax_tol <= 0.0_rt || scf_max_iterations < 1) {
        amrex::Abort("SCF requires positive tolerance and iteration limit");
    }

    const Barotrope eos_table(get_new_data(State_Type), geom.Domain(), scf_maximum_density);
    const auto* table = eos_table.enthalpy.data();
    const Real rho_surface = eos_table.rho_surface;
    const Real dlogrho = eos_table.dlogrho;
    const Real p_surface = eos_table.surface_pressure;

    Real previous_scale = 0.0_rt;
    for (int iter = 1; iter <= scf_max_iterations; ++iter) {
        const int finest = parent->finestLevel();
        Vector<MultiFab> enthalpy(finest + 1);
        // A positive H outside the box cannot be distinguished from a
        // truncated star. Require the whole spheroid to fit.
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            const Real extent = d == pole ? radius * ratio : radius;
            const bool on_axis = geom.IsRZ() && d == 0;
            if ((!on_axis && problem::center[d] - extent < geom.ProbLo(d)) ||
                problem::center[d] + extent > geom.ProbHi(d)) {
                amrex::Abort("SCF star extends outside the domain");
            }
        }
        const Real phi_eq = surface_phi(*this, finest, equator, radius);
        const Real old_period = rotational_period;
        if (ratio == 1.0_rt) {
            rotational_period = 0.0_rt;
        } else {
            // Equal effective potentials at pole and equator determine Omega.
            const Real phi_pole = surface_phi(*this, finest, pole, radius * ratio);
            const Real omega2 = 2.0_rt * (phi_eq - phi_pole) / (radius * radius);
            if (!(omega2 > 0.0_rt)) {
                amrex::Abort("SCF found a nonpositive squared angular velocity");
            }
            rotational_period = 2.0_rt * std::numbers::pi_v<Real> / std::sqrt(omega2);
        }
        const Real omega = get_omega();
        const Real bernoulli = phi_eq - 0.5_rt * omega * omega * radius * radius;
        Real peak = 0.0_rt;

        for (int lev = 0; lev <= finest; ++lev) {
            auto& star = getLevel(lev);
            enthalpy[lev].define(star.grids, star.dmap, 1, 0);
            const auto& phi = star.get_new_data(PhiGrav_Type);
            const auto gd = star.geom.data();
            const MultiFab* mask = lev < finest ? &getLevel(lev+1).build_fine_mask() : nullptr;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(phi, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const auto valid = mask ? mask->const_array(mfi) : Array4<const Real>{};
                const auto potential = phi.const_array(mfi);
                const auto h = enthalpy[lev].array(mfi);
                amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    const auto r = displacement(i, j, k, gd);
                    const Real r2 = r[0]*r[0] + r[1]*r[1] + r[2]*r[2];
                    // Outside the oblate star the centrifugal term can make H
                    // positive again. Exclude that disconnected exterior.
                    if (r2 > radius * radius || (valid && !valid(i,j,k))) {
                        h(i,j,k) = 0.0_rt;
                    } else {
                        h(i,j,k) = bernoulli - potential(i,j,k)
                            - rotational_potential(r, get_omega_vec(gd, j), gd.Coord());
                    }
                });
            }
            peak = std::max(peak, enthalpy[lev].max(0));
        }
        if (!(peak > 0.0_rt)) {
            amrex::Abort("SCF found no positive enthalpy inside the star");
        }

        ReduceOps<ReduceOpMax> update;
        ReduceData<Real> data(update);
        using UpdateTuple = typename decltype(data)::Type;
        for (int lev = 0; lev <= finest; ++lev) {
            auto& star = getLevel(lev);
            auto& state = star.get_new_data(State_Type);
            const auto gd = star.geom.data();
            const MultiFab* mask = lev < finest ? &getLevel(lev+1).build_fine_mask() : nullptr;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(state, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const auto valid = mask ? mask->const_array(mfi) : Array4<const Real>{};
                const auto s = state.array(mfi);
                const auto h = enthalpy[lev].const_array(mfi);
                update.eval(mfi.tilebox(), data,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) -> UpdateTuple {
                    if (valid && !valid(i,j,k)) {
                        return {0.0_rt};
                    }
                    const Real old = s(i,j,k,URHO);
                    eos_t zone;
                    zone.T = s(i,j,k,UTEMP);
                    for (int n = 0; n < NumSpec; ++n) {
                        zone.xn[n] = s(i,j,k,UFS+n) / old;
                    }
#if NAUX_NET > 0
                    for (int n = 0; n < NumAux; ++n) {
                        zone.aux[n] = s(i,j,k,UFX+n) / old;
                    }
#endif
                    zone.rho = invert_barotrope(h(i,j,k) / peak, table, rho_surface, dlogrho);
                    eos(eos_input_rt, zone);
                    s(i,j,k,URHO) = zone.rho;
                    s(i,j,k,UTEMP) = zone.T;
                    s(i,j,k,UEINT) = zone.rho * zone.e;
                    s(i,j,k,UEDEN) = s(i,j,k,UEINT);
                    s(i,j,k,UMX) = 0.0_rt;
                    s(i,j,k,UMY) = 0.0_rt;
                    s(i,j,k,UMZ) = 0.0_rt;
                    for (int n = 0; n < NumSpec; ++n) {
                        s(i,j,k,UFS+n) = zone.rho * zone.xn[n];
                    }
#if NAUX_NET > 0
                    for (int n = 0; n < NumAux; ++n) {
                        s(i,j,k,UFX+n) = zone.rho * zone.aux[n];
                    }
#endif
                    return {std::abs(zone.rho - old)};
                });
            }
        }
        Real delta = amrex::get<0>(data.value());
        ParallelDescriptor::ReduceRealMax(delta);
        enthalpy.clear();

        for (int lev = finest-1; lev >= 0; --lev) {
            getLevel(lev).avgDown(State_Type);
        }
        if (parent->maxLevel() > 0) {
            parent->regrid(0, state[State_Type].curTime());
        }

        // Regridding can add or remove levels and change the grid layout.
        const int new_finest = parent->finestLevel();
        gravity->multilevel_solve_for_new_phi(0, new_finest);

        // Use the updated state and solved potential on uncovered cells.
        ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum> sums;
        ReduceData<Real, Real, Real, Real> totals(sums);
        using SumTuple = typename decltype(totals)::Type;
        for (int lev = 0; lev <= new_finest; ++lev) {
            auto& star = getLevel(lev);
            const auto& updated = star.get_new_data(State_Type);
            const auto& phi = star.get_new_data(PhiGrav_Type);
            const auto gd = star.geom.data();
            const MultiFab* mask = lev < new_finest ? &getLevel(lev+1).build_fine_mask() : nullptr;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(updated, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const auto valid = mask ? mask->const_array(mfi) : Array4<const Real>{};
                const auto s = updated.const_array(mfi);
                const auto potential = phi.const_array(mfi);
                const auto vol = star.volume.const_array(mfi);
                sums.eval(mfi.tilebox(), totals,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) -> SumTuple {
                    if (valid && !valid(i,j,k)) {
                        return {0.0_rt, 0.0_rt, 0.0_rt, 0.0_rt};
                    }
                    eos_t zone;
                    zone.rho = s(i,j,k,URHO);
                    zone.T = s(i,j,k,UTEMP);
                    for (int n = 0; n < NumSpec; ++n) {
                        zone.xn[n] = s(i,j,k,UFS+n) / zone.rho;
                    }
#if NAUX_NET > 0
                    for (int n = 0; n < NumAux; ++n) {
                        zone.aux[n] = s(i,j,k,UFX+n) / zone.rho;
                    }
#endif
                    eos(eos_input_rt, zone);
                    const auto r = displacement(i, j, k, gd);
                    const Real dm = zone.rho * vol(i,j,k);
                    const Real dK = -rotational_potential(r, get_omega_vec(gd, j), gd.Coord()) * dm;
                    return {dm, dK, 0.5_rt * potential(i,j,k) * dm, (zone.p - p_surface) * vol(i,j,k)};
                });
            }
        }
        auto [mass, kinetic, binding, pressure] = totals.value();
        ParallelDescriptor::ReduceRealSum(mass);
        ParallelDescriptor::ReduceRealSum(kinetic);
        ParallelDescriptor::ReduceRealSum(binding);
        ParallelDescriptor::ReduceRealSum(pressure);
        const Real virial = std::abs(2.0_rt * kinetic + binding + 3.0_rt * pressure) / std::abs(binding);
        const Real scale = eos_table.h_max / peak;
        const Real period_change = ratio == 1.0_rt ? 0.0_rt : std::abs(old_period / rotational_period - 1.0_rt);
        const Real residual = delta / scf_maximum_density;

        Print() << "   Relaxation iterations completed: " << iter << "\n"
                << "   Maximum density change / peak density: " << residual << "\n"
                << "   Enthalpy scale: " << scale << "\n"
                << "   Equatorial radius (cm): " << radius << "\n"
                << "   Rotational period (s): " << rotational_period << "\n"
                << "   Kinetic energy: " << kinetic << "\n"
                << "   Potential energy: " << binding << "\n"
                << "   Pressure integral above ambient: " << pressure << "\n"
                << "   Virial error: " << virial << "\n"
                << "   Mass: " << mass / C::M_solar << " solar masses\n";

        if (residual < scf_relax_tol && period_change < scf_relax_tol &&
            std::abs(scale - 1.0_rt) < scf_relax_tol) {
            Print() << "  Relaxation completed!\n";
            return;
        }

        // At fixed shape and central density the potential scales as R^2.
        // Wait until the change in the scale estimate is small compared
        // with the correction. Repeated corrections while the density is
        // still responding to the previous radius can overshoot the box.
        constexpr Real settling_fraction = 0.1_rt;
        if (previous_scale > 0.0_rt &&
            std::abs(scale - previous_scale) < settling_fraction * std::abs(scale - 1.0_rt)) {
            radius *= std::sqrt(scale);
            previous_scale = 0.0_rt;
        } else {
            previous_scale = scale;
        }
    }
    amrex::Abort("SCF failed to converge within castro.scf_max_iterations");
}
#endif
#endif
