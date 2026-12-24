#ifndef CASTRO_SCF_COMPOSITION_H
#define CASTRO_SCF_COMPOSITION_H

#include <scf_eos.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_iMultiFab.H>

namespace scf {

    using namespace amrex;

    using Composition = GpuArray<Real, NumSpec>;

    /// Linear weights used both to deposit mass and to reconstruct composition.
    struct MassInterval {
        int index;
        Real fraction;

        AMREX_GPU_HOST_DEVICE
        MassInterval (Real H, Real spacing, int intervals)
        {
            const Real u = amrex::max(0.0_rt, amrex::min(H / spacing, static_cast<Real>(intervals)));
            index = amrex::min(static_cast<int>(u), intervals - 1);
            fraction = u - index;
        }
    };

    /// A uniform star needs just the surface state. In a stratified star
    /// interpolate the composition and the zero point of g on H surfaces.
    struct Barotrope {
        Isotherm surface;
        const Isotherm* nodes;
        int intervals;
        Real spacing;

        AMREX_GPU_HOST_DEVICE
        Isotherm at (Real H) const
        {
            if (intervals == 0) {
                return surface;
            }
            const auto [i, f] = MassInterval(H, spacing, intervals);
            Isotherm result = surface;
            result.surface_value = (1-f)*nodes[i].surface_value + f*nodes[i+1].surface_value;
            for (int n = 0; n < NumSpec; ++n) {
                result.composition[n] = (1-f)*nodes[i].composition[n] + f*nodes[i+1].composition[n];
            }
            return result;
        }
    };

    /// Sum a one-dimensional mass distribution across devices and ranks.
    inline Vector<Real> global_masses (const Gpu::DeviceVector<Real>& local)
    {
        Vector<Real> mass(local.size());
        Gpu::copy(Gpu::deviceToHost, local.begin(), local.end(), mass.begin());
        ParallelDescriptor::ReduceRealSum(mass.data(), static_cast<int>(mass.size()));
        return mass;
    }

    struct CompositionProfile {
        struct Shell {
            Real mass;
            Composition xn;
        };

        Vector<Shell> initial;
        Gpu::DeviceVector<Isotherm> nodes;
        Real spacing{};
        Real change{};
        Real mass_error{};

        /// Always redistribute the original inventory. Repeatedly remapping
        /// the previous iterate would diffuse the composition interfaces.
        Vector<Composition> redistribute (const Vector<Real>& mass, Real scale) const
        {
            Vector<Composition> result(mass.size());
            int src = 0;
            Real left = initial.front().mass;
            for (int i = 0; i < mass.size(); ++i) {
                if (mass[i] == 0.0_rt) {
                    result[i] = initial[src].xn;
                    continue;
                }
                Real remaining = mass[i] * scale;
                while (remaining > 0.0_rt) {
                    // Absorb roundoff in the last interval.
                    const Real take = src+1 == initial.size() ? remaining : std::min(remaining, left);
                    for (int n = 0; n < NumSpec; ++n) {
                        result[i][n] += take * initial[src].xn[n];
                    }
                    remaining -= take;
                    left -= take;
                    if (left <= 0.0_rt && src+1 < initial.size()) {
                        left = initial[++src].mass;
                    }
                }
                for (auto& x : result[i]) {
                    x /= mass[i] * scale;
                }
            }
            return result;
        }

        /// Match pressure at each midpoint. Evaluate g on both sides with
        /// their own composition so H remains continuous across the interface.
        void update (scf_eos_t& surface, const Vector<Real>& mass, Real scale)
        {
            const auto fractions = redistribute(mass, scale);
            Vector<Isotherm> profile;
            scf_eos_t state = surface;
            for (int i = 0; i < fractions.size(); ++i) {
                const Real H = i == 0 ? 0.0_rt : (i-0.5_rt)*spacing;
                if (i > 0) {
                    state.g = H + profile.back().surface_value;
                    eos(eos_input_tg, state);
                    if (!state.converged) {
                        amrex::Abort("SCF failed to recover the interface pressure");
                    }
                }
                for (int n = 0; n < NumSpec; ++n) {
                    state.xn[n] = fractions[i][n];
                }
#ifdef AUX_THERMO
                set_aux_comp_from_X(state);
#endif
                eos(i == 0 ? eos_input_rt : eos_input_tp, state);
                if (!state.converged) {
                    amrex::Abort("SCF failed to match pressure across a composition change");
                }
                if (i == 0) {
                    surface = state;
                }
                profile.emplace_back(state);
                profile.back().surface_value -= H;
            }
            nodes.resize(profile.size());
            Gpu::copy(Gpu::hostToDevice, profile.begin(), profile.end(), nodes.begin());
        }
    };

} // namespace scf
#endif
