#include <limits>
#include <numbers>

#include <Castro.H>
#include <fundamental_constants.H>
#include <Gravity.H>
#include <Rotation.H>

using namespace amrex;

#ifdef GRAVITY
#ifdef ROTATION

#if __has_include(<problem_scf_check.H>)
#include <problem_scf_check.H>
#endif

namespace {

    struct scf_eos_t : eos_t {
        bool converged{};
    };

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
            ReduceOps<ReduceOpSum> reduce_op;
            ReduceData<Real> reduce_data(reduce_op);
            using ReduceTuple = typename decltype(reduce_data)::Type;

            for (MFIter mfi(phi, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box bx = mfi.tilebox() & stencil;
                if (!bx.ok()) {
                    continue;
                }

                const auto phi_arr = phi.const_array(mfi);

                reduce_op.eval(bx, reduce_data,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
                {
                    const IntVect iv(AMREX_D_DECL(i, j, k));
                    Real weight = 1.0_rt;
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        weight *= iv[d] == lower[d] ? 1.0_rt - frac[d] : frac[d];
                    }
                    return {weight * phi_arr(i,j,k)};
                });
            }

            Real result = amrex::get<0>(reduce_data.value());
            ParallelDescriptor::ReduceRealSum(result);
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

    const auto& state_new = get_new_data(State_Type);
    // Regridding can recompute UTEMP from the interpolated energy.
    // Keep the initial isotherm fixed throughout relaxation.
    const Real temperature = state_new.max(UTEMP);
    const Real rho_surface = state_new.min(URHO);
    if (!(rho_surface > 0 && rho_surface < scf_maximum_density)) {
        amrex::Abort("SCF requires an ambient density between zero and the peak density");
    }

    // The temperature and composition supplied by initdata are uniform,
    // so we only need to do this reduction on the coarse level.
    // At fixed temperature dg = dP/rho. For a cold EOS dh = dP/rho.
    const bool use_gibbs = is_input_valid(eos_input_tg);
    if (!use_gibbs && !is_input_valid(eos_input_th)) {
        amrex::Abort("SCF requires (T,g) or a cold EOS supporting (T,h)");
    }

    Real h_max, surface, p_surface;
    {
        ReduceOps<ReduceOpMax, ReduceOpMax, ReduceOpMax> reduce_op;
        ReduceData<Real, Real, Real> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(state_new, TilingIfNotGPU()); mfi.isValid(); ++mfi) {

            const Box& bx = mfi.tilebox();

            const auto state_arr = state_new.const_array(mfi);

            reduce_op.eval(bx, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
            {
                eos_t eos_state;

                eos_state.rho = castro::scf_maximum_density;
                eos_state.T   = state_arr(i,j,k,UTEMP);
                for (int n = 0; n < NumSpec; ++n) {
                    eos_state.xn[n] = state_arr(i,j,k,UFS+n) / state_arr(i,j,k,URHO);
                }
#if NAUX_NET > 0
                for (int n = 0; n < NumAux; ++n) {
                    eos_state.aux[n] = state_arr(i,j,k,UFX+n) / state_arr(i,j,k,URHO);
                }
#endif

                eos(eos_input_rt, eos_state);

                if (!use_gibbs && eos_state.dsdr != 0.0_rt) {
                    amrex::Abort("SCF requires (T,g) for a thermal EOS");
                }
                const Real target = use_gibbs ? eos_state.g : eos_state.h;

                eos_state.rho = rho_surface;
                eos(eos_input_rt, eos_state);
                const Real ambient = use_gibbs ? eos_state.g : eos_state.h;

                return {target - ambient, ambient, eos_state.p};
            });
        }

        const auto hv = reduce_data.value();
        h_max = amrex::get<0>(hv);
        surface = amrex::get<1>(hv);
        p_surface = amrex::get<2>(hv);
    }

    ParallelDescriptor::ReduceRealMax(h_max);
    ParallelDescriptor::ReduceRealMax(surface);
    ParallelDescriptor::ReduceRealMax(p_surface);

    if (!(h_max > 0.0_rt)) {
        amrex::Abort("SCF requires a positive enthalpy difference");
    }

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
                    scf_eos_t zone;
                    zone.T = temperature;
                    for (int n = 0; n < NumSpec; ++n) {
                        zone.xn[n] = s(i,j,k,UFS+n) / old;
                    }
#if NAUX_NET > 0
                    for (int n = 0; n < NumAux; ++n) {
                        zone.aux[n] = s(i,j,k,UFX+n) / old;
                    }
#endif
                    const Real H = h_max * (h(i,j,k) / peak);
                    if (H <= 0.0_rt) {
                        zone.rho = rho_surface;
                        eos(eos_input_rt, zone);
                    } else {
                        zone.rho = old;
                        if (use_gibbs) {
                            zone.g = surface + H;
                            eos(eos_input_tg, zone);
                        } else {
                            zone.h = surface + H;
                            eos(eos_input_th, zone);
                        }
                        if (!zone.converged) {
                            return {std::numeric_limits<Real>::max()};
                        }
                    }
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
        if (delta == std::numeric_limits<Real>::max()) {
            amrex::Abort("SCF density inversion failed to converge");
        }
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
        const Real scale = h_max / peak;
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
#if __has_include(<problem_scf_check.H>)
            problem_scf_check(*this, new_finest, radius, mass, rotational_period,
                              kinetic, binding, virial);
#endif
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
