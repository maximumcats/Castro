"""Uniform-grid residual of one undamped Castro update in the rotating frame."""

from typing import NamedTuple

import numpy as np


class State(NamedTuple):
    time: float
    density: np.ndarray
    momentum: np.ndarray
    width: float
    temperature: np.ndarray | None


def snapshot(path, step, temperature=False):
    """Read one uniform-grid Castro state."""
    import yt

    yt.set_log_level(40)
    ds = yt.load(str(path / f"plt{step:05d}"))
    # Use the native grid when possible. A covering grid can round its
    # outer edge beyond the nonperiodic domain on the 56-cell mesh.
    if ds.index.num_grids == 1:
        grid = ds.index.grids[0]
    else:
        grid = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
    rho = grid["boxlib", "density"].d
    momentum = np.stack([grid["boxlib", axis + "mom"].d for axis in "xyz"])
    temp = grid["boxlib", "Temp"].d if temperature else None
    return State(float(ds.current_time.to_value("s")), rho, momentum,
                 float(ds.domain_width[0].to_value("cm")), temp)


def weights(state, rz):
    """Common volume factors cancel. In R-Z the annular volume scales with R."""
    rho = state.density
    volume = 1.0
    if rz:
        volume = (np.arange(len(rho)) + 0.5)[:, None, None] * (state.width / len(rho))
    return (rho - rho.min()) * volume, volume


def residual(before, after):
    """Return signed continuity and momentum residuals before any spatial reduction."""
    dt = after.time - before.time
    if dt <= 0 or before.density.shape != after.density.shape or before.width != after.width:
        raise ValueError("Expected successive states on the same grid")
    return (after.density - before.density) / dt, (after.momentum - before.momentum) / dt


def response(before, after, rz):
    """Separate the velocity response into internal and bulk accelerations."""
    drho, dmom = residual(before, after)
    # Delta(rho v) = rho_new Delta(v) + v_old Delta(rho).
    acc = (dmom - before.momentum / before.density * drho) / after.density
    mass, volume = weights(before, rz)
    total = mass.sum()
    rms2 = (mass * np.sum(acc**2, axis=0)).sum() / total
    if rz:
        # Only axial acceleration survives the azimuthal average.
        bulk2 = ((mass * acc[1]).sum() / total)**2
    else:
        # Split the detached pair at the initial midplane between the stars.
        bulk2 = 0.0
        middle = len(mass) // 2
        for side in (slice(None, middle), slice(middle, None)):
            dm = mass[side]
            force = (dm * acc[:, side]).sum(axis=(1, 2, 3))
            bulk2 += force.dot(force) / (dm.sum() * total)
    data = {"dt_s": after.time - before.time,
            "rms_cm_s2": np.sqrt(rms2), "bulk_cm_s2": np.sqrt(bulk2),
            "internal_cm_s2": np.sqrt(max(rms2 - bulk2, 0.0)),
            "density_l1_pct_per_s": 100 * (volume * abs(drho)).sum() / total}
    return data
