"""Compare fixed-period initial models with and without dynamical relaxation."""

import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np

from scf_residual import response, snapshot, weights
from run_scf import EXEC, STARS, SPIN_PERIOD, orbit_case, run


def initialize(args, scf):
    name = "scf" if scf else "spherical"
    if args.rz:
        # Use spherical SCF as the nonrotating reference, as in scf_convergence.
        inputs = STARS / "inputs_helm_rotating"
        options = [f"castro.do_rotation={int(scf)}", f"castro.rotational_period={SPIN_PERIOD}",
                   "castro.scf_relax_tol=1.e-6", "problem.temperature=3.e6",
                   "problem.ambient_dens=1.e-4"]
    else:
        _, _, inputs, _, options = orbit_case(args.exe, args.n, int(scf), 100)
    if args.stratified:
        options += ["problem.mass_S=0.60", "problem.max_hybrid_wd_mass=0.61",
                    "problem.hybrid_wd_he_shell_mass=0.1", "castro.rotational_period=80",
                    "geometry.prob_lo=-3.6e9 -3.6e9 -3.6e9", "geometry.prob_hi=3.6e9 3.6e9 3.6e9"]
    options += ["max_step=0", "amr.checkpoint_files_output=1", "amr.check_int=1",
                "amr.plot_vars=density xmom ymom zmom Temp", "castro.do_sponge=0",
                f"castro.fixed_dt={args.dt}", "castro.init_shrink=1"]
    if args.stratified:
        options += ["amr.plot_vars=density xmom ymom zmom Temp rho_He4 rho_C12 rho_O16",
                    "amr.derive_plot_vars=pressure"]
    run((name, args.exe, inputs, args.n, options), args.output, args.table, args.rz)
    return args.output / name, 0


def advance(args, state, name, steps, options):
    """Advance a copy of a checkpoint, leaving the candidate available for other trials."""
    source, start = state
    path = source / name
    path.mkdir()
    (path / "helm_table.dat").symlink_to((source / "helm_table.dat").resolve())
    (path / "inputs").symlink_to((source / "inputs").resolve())
    end = start + steps
    command = [args.exe.resolve(), (source / "inputs").resolve(),
               f"amr.restart={(source / f'chk{start:05d}').resolve()}",
               "castro.do_scf_initial_model=0", "castro.do_rotation=1",
               f"max_step={end}", f"amr.check_int={end}", f"amr.plot_int={end}",
               "amr.plot_per=-1", *options]
    with (path / "run.log").open("w") as log:
        subprocess.run(command, cwd=path, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not (path / f"plt{end:05d}").is_dir():
        raise RuntimeError(f"Missing final plotfile in {path}")
    return path, end


def damped_evolution(args, seed, isothermal=False):
    """Use the same implicit damping throughout the rotating frame."""
    options = [
        "castro.do_sponge=1", "castro.sponge_implicit=1",
        "castro.sponge_lower_radius=0", "castro.sponge_upper_radius=1",
        "castro.sponge_lower_factor=1", "castro.sponge_upper_factor=1",
        f"castro.sponge_timescale={args.tau}"]
    if isothermal:
        # Only on restart, extend the ambient temperature clamp over the full
        # density range of these tests. The original inputs govern the probe.
        options += ["castro.clamp_ambient_temp=1", "castro.ambient_safety_factor=1.e15"]
        if args.rz:
            options += ["castro.ambient_density=1.e-4", "castro.ambient_temp=3.e6"]
    return advance(args, seed, "isothermal" if isothermal else "damped", args.steps, options)


def probe(args, state):
    return advance(args, state, "probe", 1, ["castro.do_sponge=0", "amr.checkpoint_files_output=0"])


def measure(args, seed, candidate, trial):
    """Apply identical diagnostics to any candidate and its undamped successor."""
    before = snapshot(*candidate, temperature=True)
    after = snapshot(*trial, temperature=True)
    data = response(before, after, args.rz)
    if not np.isclose(data["dt_s"], args.dt) or not np.isclose(before.time, candidate[1] * args.dt):
        raise ValueError("Timesteps differ from the requested fixed step")
    mass, _ = weights(before, args.rz)
    final_mass, _ = weights(after, args.rz)
    target = 3.e6 if args.rz else 1.e7
    if candidate[1] and candidate[0].name == "isothermal" and not np.allclose(before.temperature, target):
        raise ValueError("The isothermal constraint did not cover the full grid")
    delta_temp = np.abs(after.temperature - before.temperature)
    data["probe_abs_delta_temp_K"] = np.average(delta_temp, weights=mass)
    data["probe_mean_temp_K"] = np.average(after.temperature, weights=final_mass)
    if not args.rz:
        # The mean can hide heating in one star and cooling in the other.
        middle = len(mass) // 2
        for label, side in (("primary", slice(None, middle)), ("secondary", slice(middle, None))):
            data[f"{label}_probe_abs_delta_temp_K"] = np.average(delta_temp[side], weights=mass[side])
            data[f"{label}_temp_K"] = np.average(before.temperature[side], weights=mass[side])
            data[f"{label}_probe_temp_K"] = np.average(after.temperature[side], weights=final_mass[side])
    velocity = before.momentum / before.density
    return dict(seed=seed, method="initial" if candidate[1] == 0 else candidate[0].name,
                time_s=before.time, rms_speed_cm_s=np.sqrt(np.average((velocity**2).sum(axis=0), weights=mass)),
                mean_temp_K=np.average(before.temperature, weights=mass), peak_density=before.density.max(), **data)


def candidates(args, seed):
    """Generate trial states independently of the operator used to evaluate them."""
    yield seed
    if args.probe_only:
        return
    if args.analyze_only:
        for name in ("damped", "undamped", "isothermal"):
            if name != "isothermal" or args.isothermal:
                yield seed[0] / name, args.steps
        return
    yield damped_evolution(args, seed)
    yield advance(args, seed, "undamped", args.steps, ["castro.do_sponge=0"])
    if args.isothermal:
        yield damped_evolution(args, seed, isothermal=True)


def main(args):
    if not args.analyze_only:
        args.output.mkdir(parents=True)
    rows = []
    for scf in (False, True):
        name = "scf" if scf else "spherical"
        seed = (args.output / name, 0) if args.analyze_only else initialize(args, scf)
        for state in candidates(args, seed):
            trial = (state[0] / "probe", state[1]+1) if args.analyze_only else probe(args, state)
            row = measure(args, name, state, trial)
            rows.append(row)
            print(f"{name} {row['method']}  RMS acceleration {row['rms_cm_s2']:.5g} cm/s^2", flush=True)
    with (args.output / "response.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--table", type=Path, default=EXEC.parent / "external/Microphysics/EOS/helmholtz/helm_table.dat")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--rz", action="store_true")
    model.add_argument("--stratified", action="store_true")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--tau", type=float, default=0.2)
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--isothermal", action="store_true", help="also damp at fixed temperature")
    experiment.add_argument("--probe-only", action="store_true", help="only measure the initial models")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.dt <= 0 or args.tau <= 0:
        parser.error("steps, dt and tau must be positive")
    main(args)
