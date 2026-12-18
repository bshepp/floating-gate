"""Post-hoc diagnostic of the Phase-1b tier-2 failure: why does a small gain error in the per-edge averager
break the in-fabric rule? Observed-only. It was designed AFTER the Phase-1b gate ran, gates nothing, and no
frozen verdict reads it. It uses the pilot seeds 0-9, never the gate's held-out seeds.

Three clean-read measurements, then one training grid:
  leak ratio     the term a gain error adds to an edge's integrated contrast, relative to the contrast
  voltage scale  how far the nudge moves the voltage across a synapse, relative to the voltage already there
  odd symmetry   parity-3 with +-1 inputs on an odd network: pattern -x gives exactly the negated state
  gain grid      averager gain error x nudge strength, the candidate's rule, budget and final-state scoring

See docs/superpowers/findings/2026-12-18-phase1b-infabric-redirect-gate-findings.md."""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "vendor_02"))

from accumulate_fire import TARGET, make_net, train_accumulate_fire
from fg_params import fg_device_config
from infabric_gate import AVERAGER_GAIN_MISMATCH, CANDIDATE, N_STEPS, _be_nice, _shrink, _summarize, _train_one

SEEDS = tuple(range(10))                     # the pilot seeds
BETAS = (3.0, 10.0, 20.0)                    # nudge strengths for the clean-read measurements
GRID_BETAS = (10.0, 20.0)
GRID_ERRORS = (0.0, 3e-4, 1e-3, 3e-3)        # averager gain error (std), around the gate's 1e-3
EDGE_CLASSES = ("input->hidden", "ground->hidden", "hidden->output")


def edge_classes(topo):
    """Class label of every parameter edge, from the nodes it joins (0-2 inputs, 3 ground, readout nodes)."""
    out = np.empty(topo.n_params, object)
    for a, b, idx in topo.param_edges:
        out[idx] = EDGE_CLASSES[2] if b in topo.readout else EDGE_CLASSES[1] if a == 3 else EDGE_CLASSES[0]
    return out


def clean_states(net, cfg, seed, beta, n_steps=N_STEPS):
    """(init, trained) conductances: `n_steps` clean-read writes of the one-pair-per-write rule at `beta`."""
    r = train_accumulate_fire(net, cfg, seed=int(seed), beta=beta, theta=0.0, chunk=1, n_chunks=n_steps,
                              train_sigma=0.0)
    return r["g_init"], r["g_final"]


def leak_ratio(net, g, beta, gain_error=AVERAGER_GAIN_MISMATCH):
    """Per edge: gain_error * |S_nudged| / |S_nudged - S_free| with clean reads. The numerator is what a
    gain error of that size adds to the edge's integrated contrast; the denominator is the contrast."""
    Sf, Sn = net.cocontents(g[None, :], g[None, :], beta=beta, target=TARGET)
    return gain_error * np.abs(Sn[0]) / np.maximum(np.abs(Sn[0] - Sf[0]), 1e-300)


def edge_voltages(net, g, beta):
    """(u_free, u_nudged): the voltage across every parameter edge for every pattern, shape (P, n_params)."""
    Vf = net.free(g[None, :])
    Vn = net.nudged(g[None, :], Vf, beta=beta, target=TARGET)
    Vf, Vn = np.asarray(Vf)[0], np.asarray(Vn)[0]
    a = np.empty(net.topo.n_params, int)
    b = np.empty(net.topo.n_params, int)
    for na, nb, idx in net.topo.param_edges:
        a[idx], b[idx] = na, nb
    return Vf[:, a] - Vf[:, b], Vn[:, a] - Vn[:, b]


def odd_symmetry_deviation(net, g, beta):
    """max |V(-x) + V(x)| over patterns, nodes and both phases. 0 means the state is exactly odd in x."""
    X = np.asarray(net.X)
    partner = np.array([int(np.flatnonzero((X == -x).all(axis=1))[0]) for x in X])
    if not np.allclose(np.asarray(net.y)[partner], -np.asarray(net.y)):
        return float("inf")
    Vf = net.free(g[None, :])
    Vn = net.nudged(g[None, :], Vf, beta=beta, target=TARGET)
    Vf, Vn = np.asarray(Vf)[0], np.asarray(Vn)[0]
    return float(max(np.abs(Vf[partner] + Vf).max(), np.abs(Vn[partner] + Vn).max()))


def mechanism(*, seeds=SEEDS, betas=BETAS, n_steps=N_STEPS, gain_error=AVERAGER_GAIN_MISMATCH):
    """The three clean-read measurements, as medians per (beta, state, edge class) over edges and seeds."""
    net, cfg = make_net(), fg_device_config()
    cls = edge_classes(net.topo)
    rows, worst = [], 0.0
    for beta in betas:
        got = {"init": [], "trained": []}
        for seed in seeds:
            for state, g in zip(("init", "trained"), clean_states(net, cfg, seed, beta, n_steps)):
                Sf, Sn = net.cocontents(g[None, :], g[None, :], beta=beta, target=TARGET)
                uf, un = edge_voltages(net, g, beta)
                got[state].append((np.abs(Sn[0]), np.abs(Sn[0] - Sf[0]), leak_ratio(net, g, beta, gain_error),
                                   np.abs(uf), np.abs(un - uf)))
                worst = max(worst, odd_symmetry_deviation(net, g, beta))
        for state, runs in got.items():
            S, D, R, U, dU = (np.array([r[i] for r in runs]) for i in range(5))
            for c in EDGE_CLASSES:
                k = cls == c
                rows.append({"beta": beta, "state": state, "edge_class": c,
                             "median_abs_S_nudged": float(np.median(S[:, k])),
                             "median_abs_contrast": float(np.median(D[:, k])),
                             "median_leak_ratio": float(np.median(R[:, k])),
                             "frac_leak_ratio_gt_1": float(np.mean(R[:, k] > 1.0)),
                             "median_abs_u_free": float(np.median(U[:, :, k])),
                             "median_abs_nudge_change": float(np.median(dU[:, :, k]))})
    return {"gain_error": gain_error, "rows": rows, "max_odd_symmetry_deviation": worst}


def gain_grid(*, seeds=SEEDS, betas=GRID_BETAS, errors=GRID_ERRORS, nproc=1, quick=False):
    """Final-state SNR of the gate's candidate with only beta and the averager gain error changed."""
    fix = _shrink if quick else (lambda c: c)
    cells = [(b, e) for b in betas for e in errors]
    jobs = [(fix(dict(CANDIDATE, beta=b, gain_mismatch=e)), s) for b, e in cells for s in seeds]
    if nproc > 1:
        with Pool(nproc, initializer=_be_nice) as pool:
            rows = pool.map(_train_one, jobs, chunksize=1)
    else:
        rows = [_train_one(j) for j in jobs]
    n = len(seeds)
    return [dict(beta=b, gain_error=e, **_summarize(rows[i * n:(i + 1) * n])) for i, (b, e) in enumerate(cells)]


def run(*, nproc=1, quick=False):
    seeds = SEEDS[:1] if quick else SEEDS
    steps = 5 if quick else N_STEPS
    return {"config": {"seeds": list(seeds), "n_steps": steps, "candidate": CANDIDATE, "quick": bool(quick),
                       "post_hoc": True},
            "mechanism": mechanism(seeds=seeds, betas=BETAS[1:2] if quick else BETAS, n_steps=steps),
            "gain_grid": gain_grid(seeds=seeds, betas=GRID_BETAS[:1] if quick else GRID_BETAS,
                                   errors=GRID_ERRORS[:2] if quick else GRID_ERRORS, nproc=nproc, quick=quick)}


def _print_summary(res):
    m = res["mechanism"]
    print("=" * 78)
    print("POST-HOC averager-mismatch diagnostic (Observed-only; pilot seeds; gates nothing)")
    print("=" * 78)
    print(f"leak ratio = {m['gain_error']:g} * |S_nudged| / |S_nudged - S_free|   (medians over edges and seeds)")
    for r in m["rows"]:
        print(f"  beta={r['beta']:>4g} {r['state']:<8} {r['edge_class']:<15} |S_n| {r['median_abs_S_nudged']:.3g}  "
              f"contrast {r['median_abs_contrast']:.3g}  leak ratio {r['median_leak_ratio']:.3g}  "
              f">1 on {100 * r['frac_leak_ratio_gt_1']:.0f}%   |u_free| {r['median_abs_u_free']:.3f} V  "
              f"nudge change {1e3 * r['median_abs_nudge_change']:.2f} mV")
    print(f"odd symmetry: max |V(-x) + V(x)| = {m['max_odd_symmetry_deviation']:.3g}")
    print("\n-- gain error x beta: final-state SNR (seeds >= 3) --")
    for r in res["gain_grid"]:
        n = len(r["snr_per_seed"])
        print(f"  beta={r['beta']:>4g} gain error {r['gain_error']:<7g} SNR {r['snr']:.2f} ({round(r['frac_pass'] * n)}/{n})")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Post-hoc averager-mismatch diagnostic (Phase 1b).")
    ap.add_argument("--out", default="averager_mismatch_parity3.json")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="tiny local smoke")
    args = ap.parse_args(argv)
    res = run(nproc=args.nproc, quick=args.quick)
    _print_summary(res)
    with open(args.out, "w") as fp:
        json.dump(res, fp, indent=2)
    print(f"\nraw numbers -> {args.out}")
    return res


if __name__ == "__main__":
    main()
