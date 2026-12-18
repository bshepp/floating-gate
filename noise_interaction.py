"""Why does the in-fabric two-read rule foreclose at the FG operating point? A POST-HOC diagnostic
(added 2026-12-16, after the Phase-1 gate). It is Observed-only: it gates nothing and no frozen verdict
reads it.

Two questions about the vendored 02 coupled rule at the FG nominal:
  independent  read noise x write side: is the foreclosure read noise alone, the write side alone, or
               their interaction? Crosses training read noise with write variants (nonlin / asym).
  shared       does noise that is COMMON to the free and nudged reads (slow relative to the read pair)
               still foreclose the rule? `common` is the fraction of read-noise variance they share.

The only 08-authored physics is the shared-noise draw; common=0 is the vendored rule bit-for-bit
(tests/test_noise_interaction.py)."""
import argparse
import dataclasses
import json
import os
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np

# Make the vendored 02 sim importable when run as a script (conftest only covers pytest).
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "vendor_02"))

from coupled import free_voltages, nudged_solve, _SIGMA
from crossbar import forward
from manhattan import evaluate_separation, init_conductances
from memristor import apply_drift, apply_pulse
from task import separation, verdict as task_verdict
from fg_params import fg_device_config, SIGMA_FG
from transfer_sweep import _build
from verdict import PASS_SNR

# Overrides on the FG nominal (nonlin=2.0, asym=0.3). Everything else (8-bit, write noise) is kept.
WRITE_VARIANTS = {
    "nominal": {},
    "linear": {"nonlin": 0.0},
    "symmetric": {"asym": 1.0},
    "linear_symmetric": {"nonlin": 0.0, "asym": 1.0},
}
SIGMAS = (0.0, 1e-4, 1e-3, 1e-2)
COMMON_SIGMAS = (1e-3, 1e-2, 5e-2)         # fully shared noise (common=1) at the nominal device
# Partially shared noise at sigma_fg: the UNSHARED variance fraction (1 - common) per write variant. The
# unshared part acts like independent noise of std sigma_fg*sqrt(1 - common): 1e-3, 1e-4, 1e-5.
UNSHARED = {"nominal": (1e-2, 1e-4, 1e-6), "linear_symmetric": (1e-2, 1e-4)}


def _noisy_pair(g, sigma, common, cfg, rng):
    """The free and nudged reads of g. Each has total read-noise std sigma*span; a fraction `common` of
    the variance is one draw seen by both. common=0 -> the vendored pair of independent noisy_reads."""
    if sigma <= 0:
        return g.copy(), g.copy()
    span = cfg.g_max - cfg.g_min
    n1, n2 = rng.normal(size=g.shape), rng.normal(size=g.shape)
    if common > 0:
        shared = np.sqrt(common) * rng.normal(size=g.shape)
        n1 = shared + np.sqrt(1.0 - common) * n1
        n2 = shared + np.sqrt(1.0 - common) * n2
    return (np.clip(g + sigma * span * n1, cfg.g_min, cfg.g_max),
            np.clip(g + sigma * span * n2, cfg.g_min, cfg.g_max))


def train_coupled_correlated(topo, X, y, phi, dphi, V_drive, cfg, *, s_fn, n_epochs=300, seed=0,
                             target=0.3, beta=0.1, train_sigma=0.0, common=0.0):
    """The vendored sign-mode train_coupled_noisy with a shared-noise fraction. Returns the best-so-far
    conductances (as the vendored trainer does) and the final ones."""
    if not 0.0 <= common <= 1.0:
        raise ValueError(f"common must be in [0, 1], got {common}")
    rng = np.random.default_rng(seed)
    g = init_conductances(topo, rng, cfg)
    best_sep, best_g = -np.inf, g.copy()
    for _ in range(n_epochs):
        g_free, g_nudge = _noisy_pair(g, train_sigma, common, cfg, rng)
        Vf = free_voltages(topo, g_free, X, phi, dphi, V_drive)
        Vn = nudged_solve(topo, g_nudge, X, y, phi, dphi, V_drive, beta, target, Vf=Vf)
        dg = np.zeros(topo.n_params)
        for (a, b, idx) in topo.param_edges:
            sf = np.asarray(s_fn(Vf[:, a] - Vf[:, b]), float)
            sn = np.asarray(s_fn(Vn[:, a] - Vn[:, b]), float)
            dg[idx] = _SIGMA * float(np.sum(sn - sf)) / beta
        g_new = g.copy()
        pot, dep = dg > 0, dg < 0
        if np.any(pot):
            g_new[pot] = apply_pulse(g[pot], +1, cfg, rng)
        if np.any(dep):
            g_new[dep] = apply_pulse(g[dep], -1, cfg, rng)
        g = apply_drift(g_new, cfg)
        np.clip(g, cfg.g_min, cfg.g_max, out=g)
        ep_sep = separation(forward(topo, g, X, phi, dphi, V_drive), y)
        if ep_sep > best_sep:
            best_sep, best_g = ep_sep, g.copy()
    return {"g": best_g, "g_final": g}


def run_cell(write, train_sigma, common, *, V_drive=1.5, beta=0.1, n_epochs=300, seeds=range(10)):
    """One (write variant, read noise, shared fraction) cell over seeds. `final_weight_std` is the
    spread of the final normalized conductances: ~0 means every weight sits at one value."""
    cfg = dataclasses.replace(fg_device_config(), **WRITE_VARIANTS[write])
    topo, X, y, phi, dphi, s_fn = _build()
    eval_rng = np.random.default_rng(12345)     # same eval convention as transfer_sweep
    snrs, means, stds = [], [], []
    for s in seeds:
        res = train_coupled_correlated(topo, X, y, phi, dphi, V_drive, cfg, s_fn=s_fn, n_epochs=n_epochs,
                                       seed=int(s), beta=beta, train_sigma=train_sigma, common=common)
        sep, floor = evaluate_separation(topo, res["g"], X, y, phi, dphi, V_drive, cfg, eval_rng)
        snrs.append(float(task_verdict(sep, floor)["snr"]))
        G = (res["g_final"] - cfg.g_min) / (cfg.g_max - cfg.g_min)
        means.append(float(G.mean()))
        stds.append(float(G.std()))
    return {"write": write, "train_sigma": float(train_sigma), "common": float(common),
            "snr": float(np.mean(snrs)), "seeds_passing": int(sum(v >= PASS_SNR for v in snrs)),
            "snr_per_seed": snrs, "final_weight_mean": float(np.mean(means)),
            "final_weight_std": float(np.mean(stds))}


def _star(cell, **kw):
    return run_cell(*cell, **kw)


def run_interaction(*, n_epochs=300, seeds=range(10), beta=0.1, nproc=1):
    """Both grids. nproc>1 spreads cells over processes; results do not depend on it."""
    seeds = list(seeds)
    independent = [(w, s, 0.0) for w in WRITE_VARIANTS for s in SIGMAS]
    shared = [("nominal", s, 1.0) for s in COMMON_SIGMAS]
    shared += [(w, SIGMA_FG, 1.0 - u) for w, us in UNSHARED.items() for u in us]
    work = partial(_star, n_epochs=n_epochs, seeds=seeds, beta=beta)
    if nproc > 1:
        with Pool(nproc) as pool:
            rows = pool.map(work, independent + shared, chunksize=1)
    else:
        rows = [work(c) for c in independent + shared]
    return {"post_hoc": True,
            "config": {"beta": beta, "n_epochs": n_epochs, "n_seeds": len(seeds),
                       "nominal_cfg": dataclasses.asdict(fg_device_config())},
            "independent": rows[:len(independent)], "shared": rows[len(independent):]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Post-hoc read-noise x write-side diagnostic (two-read rule).")
    ap.add_argument("--out", default="noise_interaction_parity3.json")
    ap.add_argument("--nproc", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="tiny local smoke")
    args = ap.parse_args(argv)
    kw = dict(n_epochs=3, seeds=range(1)) if args.quick else {}
    res = run_interaction(nproc=args.nproc, **kw)
    for name in ("independent", "shared"):
        print(f"\n-- {name} reads --\n{'write':<18}{'sigma':<9}{'unshared':<10}{'SNR':>6}  pass  weight std")
        for r in res[name]:
            print(f"{r['write']:<18}{r['train_sigma']:<9g}{1.0 - r['common']:<10.1g}{r['snr']:>6.2f}  "
                  f"{r['seeds_passing']:>2}/{len(r['snr_per_seed'])}  {r['final_weight_std']:.3f}")
    with open(args.out, "w") as fp:
        json.dump(res, fp, indent=2)
    print(f"\nraw numbers -> {args.out}")
    return res


if __name__ == "__main__":
    main()
