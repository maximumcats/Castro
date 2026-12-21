#ifndef problem_initialize_H
#define problem_initialize_H

#include <prob_parameters.H>
#include <eos.H>
#include <fundamental_constants.H>
#include <fstream>
#include <iomanip>

AMREX_INLINE
void problem_initialize ()
{
    // Sample the EOS independently of the SCF inversion for the spherical ODE.
    if (problem::write_scf_reference && amrex::ParallelDescriptor::IOProcessor()) {
        std::ofstream out("scf_eos.dat");
        out << std::setprecision(17);
        out << C::Gconst << " " << C::M_solar << "\n";
        constexpr int intervals = 4096;
        for (int i = 0; i <= intervals; ++i) {
            eos_t state;
            state.rho = problem::ambient_dens * std::pow(castro::scf_maximum_density /
                        problem::ambient_dens, static_cast<Real>(i) / intervals);
            state.T = problem::temperature;
            for (int n = 0; n < NumSpec; ++n) {
                state.xn[n] = 1.0_rt / NumSpec;
            }
            eos(eos_input_rt, state);
            out << state.rho << " " << state.dpdr << "\n";
        }
        if (!out) {
            amrex::Abort("Could not write scf_eos.dat");
        }
    }
}
#endif
