"""Check the helium envelope of the 80 s binary described in the SCF README."""

import argparse

import numpy as np
import yt


def secondary(plotfile):
    ds = yt.load(plotfile)
    ambient = ds.all_data().min(("boxlib", "density")).d
    samples = []
    for grid in ds.index.grids:
        rho = grid["boxlib", "density"].d
        # For this detached pair the secondary lies entirely at x > 0.
        mask = (grid["index", "x"].d > 0) & (rho > ambient) & (grid.child_mask > 0)
        dm = (rho[mask] - ambient) * np.prod(grid.dds.d)
        pressure = grid["boxlib", "pressure"].d[mask]
        fractions = [grid["boxlib", f"rho_{k}"].d[mask] / rho[mask]
                     for k in ("He4", "C12", "O16")]
        samples.append(np.array([dm, pressure, *fractions]))

    data = np.concatenate(samples, axis=1)
    dm, _, helium, carbon, oxygen = data[:, np.argsort(-data[1])]
    q = np.cumsum(dm) / dm.sum()
    masses = np.array([dm @ x for x in (helium, carbon, oxygen)])
    print(f"{plotfile}  He, C, O masses (g) {masses}")
    for name, mask in [("inner half", q <= 0.5), ("outer tenth", q > 0.9)]:
        fraction = np.average(helium[mask], weights=dm[mask])
        print(f"  {name} mean helium fraction {fraction:.6g}")
    # Compare the mean enclosed mass coordinate of helium with that of C/O.
    midpoint = q - 0.5 * dm / dm.sum()
    q_he = np.average(midpoint, weights=dm * helium)
    q_co = np.average(midpoint, weights=dm * (carbon + oxygen))
    print(f"  mean mass coordinates He {q_he:.6f}, C/O {q_co:.6f}")
    if q_he <= q_co:
        raise ValueError("Expected helium outside the carbon-oxygen interior")
    return masses, q_he


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial")
    parser.add_argument("relaxed")
    args = parser.parse_args()
    yt.set_log_level(40)
    initial, q_initial = secondary(args.initial)
    relaxed, q_relaxed = secondary(args.relaxed)
    np.testing.assert_allclose(relaxed, initial, rtol=1.e-8, atol=0)
    np.testing.assert_allclose(q_relaxed, q_initial, rtol=0, atol=0.01)
