"""Compare single_star with an n=1 polytrope or an isothermal hydrostatic ODE."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator


HERE = Path(__file__).resolve().parent
K = 4.249e10


def polytrope(gravity, rho_c, rho_surface):
    # Lane-Emden n=1, rho = rho_c sin(x)/x with x = pi r/R.
    radius = np.sqrt(np.pi * K / (2 * gravity))
    mass = 4 * rho_c * radius**3 / np.pi
    r = np.linspace(0, radius, 1001)
    return r, np.maximum(rho_surface, rho_c * np.sinc(r / radius)), mass


def isothermal_star(gravity, rho, dpdrho):
    # Integrate hydrostatic balance directly in log density. This bypasses
    # the SCF enthalpy quadrature, its inversion and the grid gravity solve.
    log_rho = np.log(rho)
    derivative = PchipInterpolator(log_rho, dpdrho)

    def rhs(r, y):
        log_density, mass = y
        slope = derivative(np.clip(log_density, log_rho[0], log_rho[-1]))
        return -gravity * mass / (r*r * slope), 4 * np.pi * r*r * np.exp(log_density)

    def surface(r, y):
        return y[0] - log_rho[0]

    surface.terminal = True
    length = np.sqrt(dpdrho[-1] / (gravity * rho[-1]))
    r0 = 1.e-7 * length
    initial = (log_rho[-1], 4 * np.pi * rho[-1] * r0**3 / 3)
    sol = solve_ivp(rhs, (r0, 10 * length), initial, events=surface,
                    rtol=1.e-10, atol=1.e-12, max_step=length/500)
    if sol.status != 1:
        raise RuntimeError("Hydrostatic integration did not reach the ambient density")
    return sol.t, np.exp(sol.y[0]), sol.y[1, -1]


def diagnostics(args, directory):
    result = subprocess.run(args, cwd=directory, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    if result.returncode or "Relaxation completed!" not in result.stdout:
        raise RuntimeError(f"Castro exited with status {result.returncode}\n{result.stdout[-3000:]}")

    def last(label):
        return float(result.stdout.rsplit(label, 1)[1].split()[0])

    return last


def check_rotation(executable, directory):
    args = [executable, HERE / "inputs_helm_rotating", "amr.n_cell=64 64 64",
            "amr.max_level=0", "amr.plot_files_output=0", "amr.checkpoint_files_output=0"]
    last = diagnostics(args, directory)
    kinetic = last("Kinetic energy:")
    binding = last("Potential energy:")
    period = last("Rotational period (s):")
    virial = last("Virial error:")
    print(f"Rotating 64^3  period={period:.5f} s  T={kinetic:.5e} erg  virial={virial:.3e}")
    if not (kinetic > 0 and binding < 0 and period > 0 and virial < 0.01):
        raise RuntimeError("Invalid rotating equilibrium")
    # Castro's initial integrated diagnostic uses the final gravitational field.
    np.testing.assert_allclose(2 * binding, last("RHO*PHI     ="), rtol=1.e-7)


def run(executable, directory, n, model, radius):
    args = [executable, HERE / "inputs_helm_nonrotating", "max_step=0",
            f"amr.n_cell={n} {n} {n}", "amr.max_level=0",
            "amr.plot_files_output=0", "amr.checkpoint_files_output=0",
            "problem.write_scf_reference=1", "castro.scf_relax_tol=1.e-6",
            f"castro.scf_equatorial_radius={radius}", f"castro.scf_polar_radius={radius}"]
    if model == "polytrope":
        args.extend(["eos.polytrope_gamma=2", f"eos.polytrope_K={K}"])

    last = diagnostics(args, directory)
    eos_file = directory / "scf_eos.dat"
    gravity, solar_mass = np.loadtxt(eos_file, max_rows=1)
    rho, dpdrho = np.loadtxt(eos_file, skiprows=1, unpack=True)
    if model == "polytrope":
        np.testing.assert_allclose(dpdrho, 2 * K * rho)
        r, profile, mass = polytrope(gravity, rho[-1], rho[0])
    else:
        r, profile, mass = isothermal_star(gravity, rho, dpdrho)

    radius_error = abs(last("Equatorial radius (cm):") / r[-1] - 1)
    mass_error = abs(last("Mass:") * solar_mass / mass - 1)
    virial = last("Virial error:")
    print(f"{n}^3  reference R={r[-1]:.7e} cm  M={mass/solar_mass:.7f} Msun  "
          f"relative errors R={radius_error:.3e} M={mass_error:.3e} virial={virial:.3e}")
    return np.column_stack((r, profile)), np.array([radius_error, mass_error, virial])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--model", choices=["polytrope", "helmholtz"], required=True)
    parser.add_argument("--radius", type=float, default=1.e9)
    parser.add_argument("--rotation", action="store_true")
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()

    if args.rotation and args.model != "helmholtz":
        parser.error("--rotation uses the Helmholtz rotating test")

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if args.model == "helmholtz":
            (directory / "helm_table.dat").symlink_to((HERE / "helm_table.dat").resolve(strict=True))
        errors = []
        for n in (32, 64):
            profile, err = run(args.executable.resolve(), directory, n, args.model, args.radius)
            errors.append(err)
        if args.rotation:
            check_rotation(args.executable.resolve(), directory)

    if args.profile:
        np.savetxt(args.profile, profile, header="radius (cm)  density (g/cm^3)")
    if not (np.all(errors[1] < errors[0]) and np.all(errors[1] < 0.01)):
        raise RuntimeError("Expected decreasing radius, mass and virial errors below 1% at 64^3")


if __name__ == "__main__":
    main()
