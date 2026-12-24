"""Minimize the one-step velocity response of a rotating R-Z star."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from relaxation import initialize
from run_scf import EXEC
from scf_residual import response, snapshot, weights


def density_model(seed, successor=None):
    """Smooth corrections on the original isodensity surfaces plus a quadrupole."""
    rho = seed.density
    ambient = rho.min()
    excess = rho - ambient
    mass, radius = weights(seed, True)
    z = (np.arange(rho.shape[1]) + 0.5 - rho.shape[1]/2)[None, :, None] * seed.width / len(rho)
    q = (excess / excess.max())**(1/3)
    angular = (2*z*z - radius**2) / seed.width**2
    modes = np.array([f * g for f in (q, 4*q*(1-q), (1-q)**2) for g in (1, angular)])

    if successor is not None:
        # A seventh direction follows the initial continuity residual. Limit
        # fractional changes near the surface where the excess density vanishes.
        shift = np.zeros_like(rho)
        np.divide(successor.density - rho, excess, out=shift, where=excess > 0)
        # Take up to ten steps' worth of density change, capped at 5 percent.
        modes = np.concatenate((modes, np.clip(100 * 10 * shift, -5, 5)[None]))

    def density(x):
        # Coefficients in percent. Normalize only the material above ambient.
        factor = np.exp(np.tensordot(x/100, modes, axes=1))
        return ambient + excess * (factor / np.average(factor, weights=mass))

    return density, len(modes)


def evolve(args, model, rho, path, dt, steps=1):
    """Rebuild the EOS and gravitational field from the candidate at rest."""
    (path / "helm_table.dat").symlink_to(args.table.resolve())
    values = " ".join(map(str, rho.ravel(order="F").tolist()))
    options = ["castro.do_scf_initial_model=0", "amr.checkpoint_files_output=0",
               f"max_step={steps}", f"amr.plot_int={steps}", "amr.plot_per=-1",
               f"castro.fixed_dt={dt}", f"problem.trial_density = {values}"]
    (path / "inputs").write_text(model + "\n" + "\n".join(options) + "\n")
    with (path / "run.log").open("w") as log:
        subprocess.run([args.exe.resolve(), "inputs"], cwd=path, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    before = snapshot(path, 0, temperature=True)
    after = snapshot(path, steps, temperature=True)
    np.testing.assert_allclose(before.density, rho, rtol=1.e-12)
    np.testing.assert_allclose(after.time, steps*dt)
    if np.any(before.momentum):
        raise ValueError("Expected a stationary initial model")
    data = response(before, after, True)
    mass, _ = weights(before, True)
    data["initial_abs_temp_error_K"] = np.average(abs(before.temperature - 3.e6), weights=mass)
    data["abs_delta_temp_K"] = np.average(abs(after.temperature - before.temperature), weights=mass)
    return data


def main(args):
    start = perf_counter()
    args.output.mkdir(parents=True)
    path, _ = initialize(args, True)
    seed = snapshot(path, 0)
    model = (path / "inputs").read_text()
    baseline = evolve(args, model, seed.density, args.output, args.dt)
    successor = snapshot(args.output, 1) if args.local else None
    density, count = density_model(seed, successor)
    scale = baseline["rms_cm_s2"]
    history = []

    def objective(x):
        # Sum of squared velocity residuals. L-BFGS only needs scalar evaluations.
        rho = density(x)
        with TemporaryDirectory(dir=args.output) as tmp:
            data = evolve(args, model, rho, Path(tmp), args.dt)
        value = (data["rms_cm_s2"] / scale)**2
        history.append([value, *x])
        print(len(history), value, data["density_l1_pct_per_s"], flush=True)
        return value

    result = minimize(objective, np.zeros(count), method="L-BFGS-B", bounds=[(-1, 1)]*count,
                      options={"maxiter": args.iterations, "eps": 1.e-3, "maxls": 6})
    elapsed = perf_counter() - start
    np.savetxt(args.output / "history.csv", history, delimiter=",", header="loss," + ",".join(f"a{i}" for i in range(count)))
    trial = density(result.x)
    mass, volume = weights(seed, True)
    summary = dict(status=str(result.message), iterations=result.nit, evaluations=result.nfev,
                   elapsed_s=elapsed, coefficients=result.x.tolist(),
                   relative_mass_error=float(np.sum(volume*(trial-seed.density))/mass.sum()),
                   redistributed_mass_fraction=float(np.sum(volume*abs(trial-seed.density))/(2*mass.sum())))
    (args.output / "fit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)
    if abs(summary["relative_mass_error"]) > 1.e-12:
        raise ValueError("Trial changed the stellar mass")
    rows = []
    for name, rho in (("original", seed.density), ("optimized", trial)):
        for dt, steps in ((args.dt, 1), (args.dt/2, 1), (args.dt, 16)):
            directory = args.output / f"{name}_{dt}_{steps}"
            directory.mkdir()
            row = dict(model=name, step_s=dt, steps=steps, **evolve(args, model, rho, directory, dt, steps))
            print(row, flush=True)
            rows.append(row)
    with (args.output / "validation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--local", action="store_true", help="include the initial density response in the search")
    parser.add_argument("--table", type=Path, default=EXEC.parent / "external/Microphysics/EOS/helmholtz/helm_table.dat")
    parser.set_defaults(rz=True, stratified=False)
    args = parser.parse_args()
    if args.n <= 0 or args.n % 32 or args.dt <= 0 or args.iterations < 1:
        parser.error("n must be a positive multiple of 32, dt and iterations must be positive")
    main(args)
