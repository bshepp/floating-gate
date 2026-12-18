"""Phase-1b in-fabric redirect gate runner. Does ONE pre-registered in-fabric rule learn parity-3 at
sigma_fg on the FG nominal device? Classified by the frozen classify_infabric (verdict.py).

Everything in the PRE-REGISTERED block below was committed before the held-out run. The configuration
was chosen from exploratory pilots on seeds 0-9; the gate runs on seeds 100-119, which no earlier run
touched. Outcomes recorded, not asserted.
See docs/superpowers/specs/2026-12-18-phase1b-infabric-redirect-gate-design.md."""
import argparse
import ctypes
import dataclasses
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "vendor_02"))

from accumulate_fire import make_net, rule_audit, snr_of, train_accumulate_fire
from fg_params import ENDURANCE_BUDGET, SIGMA_FG, fg_device_config
from fg_rules import effective_sigma
from transfer_sweep import _snr_per_seed
from verdict import PASS_SNR, classify_infabric

# ---- PRE-REGISTERED (frozen 2026-12-18, before the held-out run) -------------------------------------
N_STEPS = 300                       # writes per run, as in Phase 0 and Phase 1
READ_BUDGET = 10_000 * N_STEPS      # read pairs per run: Phase 1's largest admitted K, times its steps
HELD_OUT_SEEDS = tuple(range(100, 120))
SWEEP_SEEDS = tuple(range(100, 110))

# The candidate: 02's two-read sign rule, with (1) a strong nudge and (2) each edge's contrast averaged
# over `chunk` read pairs before the sign is taken. theta=0 means a write at the end of every window.
CANDIDATE = dict(beta=10.0, theta=0.0, chunk=10_000, n_chunks=N_STEPS, train_sigma=SIGMA_FG)
# Harness-integrity guard: the vendored rule itself (one pair per write, weak nudge) with clean reads.
GUARD = dict(beta=0.1, theta=0.0, chunk=1, n_chunks=N_STEPS, train_sigma=0.0)
# The candidate's own positive control: clean reads (with no noise the window length is irrelevant).
CANDIDATE_CLEAN = dict(CANDIDATE, chunk=1, train_sigma=0.0)
# The realistic-averager tier: the candidate with a fixed per-edge gain error between the nudged and free
# phases of the integrator. 1e-3 (0.1%) is about the ratio matching of good integrated capacitors; it is
# the EFFECTIVE error after any cancellation (chopping, auto-zero). Required for in_fabric_achieved.
AVERAGER_GAIN_MISMATCH = 1e-3
CANDIDATE_MISMATCH = dict(CANDIDATE, gain_mismatch=AVERAGER_GAIN_MISMATCH)

# Recorded co-equally at sigma_fg, same seeds and read budget. Neither enters the verdict.
RECORDED = {
    # Phase 1's averaged candidate as it was run there (weak nudge), now simulated pair by pair.
    "weak_nudge_same_budget": dict(CANDIDATE, beta=0.1),
    # The threshold ("accumulate-and-fire") variant that the pilots found unstable.
    "accumulate_and_fire": dict(beta=10.0, theta=1.0, chunk=200, n_chunks=READ_BUDGET // 200,
                                train_sigma=SIGMA_FG),
}

# Observed sweeps, one knob at a time around CANDIDATE, on SWEEP_SEEDS.
SWEEPS = {
    "chunk": [100, 300, 1_000, 3_000, 10_000],          # read pairs averaged per write
    "beta": [1.0, 3.0, 10.0, 20.0],                     # nudge strength
    "train_sigma": [0.0, 0.003, 0.01, 0.02, 0.05],      # read noise (independent free/nudged reads)
    "gain_mismatch": [1e-5, 1e-4, 1e-3, 1e-2],          # averager nudged/free gain error (std), effective
    # Leak per read pair. With a write every window this only shortens the effective window to ~2/leak
    # pairs, so it restates the `chunk` sweep as an integrator time constant. No separate hazard.
    "leak": [1e-4, 1e-3, 1e-2, 1e-1],
    # Writes per run at 1e4 pairs each. Beyond 300 this exceeds the read budget; it asks whether the
    # result depends on stopping at the pre-registered step.
    "n_chunks": [100, 300, 1_000],
}
# ---- end PRE-REGISTERED ------------------------------------------------------------------------------

_NET = None


def _be_nice():
    """Drop this process to below-normal priority (Windows); a no-op elsewhere. Never raises."""
    try:
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        return bool(k.SetPriorityClass(k.GetCurrentProcess(), 0x4000))
    except Exception:
        return False


def _train_one(job):
    """One (rule config, seed) run -> its final-state SNR and write/read accounting."""
    global _NET
    config, seed = job
    if _NET is None:
        _NET = make_net()
    cfg = fg_device_config()
    try:
        r = train_accumulate_fire(_NET, cfg, seed=int(seed), **config)
    except RuntimeError as e:               # solver non-convergence: record it; a NaN SNR -> INVALID
        return {"snr": float("nan"), "read_pairs": int(config["chunk"] * config["n_chunks"]),
                "max_pulses_per_cell": 0, "error": repr(e)}
    return {"snr": snr_of(_NET, cfg, r["g_final"]), "read_pairs": r["n_cycles"],
            "max_pulses_per_cell": r["max_pulses_per_cell"]}


def _vendored_one(job):
    """Cross-check through the vendored trainer: K-read averaging as effective read noise sigma/sqrt(K),
    scored best-so-far, exactly as Phase 1's min_reads_to_pass did."""
    beta, K, seed, n_epochs = job
    return _snr_per_seed("full", fg_device_config(), effective_sigma(SIGMA_FG, K), beta=beta,
                         n_epochs=n_epochs, seeds=[int(seed)])[0]


def _summarize(rows):
    snrs = [r["snr"] for r in rows]
    return {"snr": float(np.mean(snrs)), "frac_pass": float(np.mean([v >= PASS_SNR for v in snrs])),
            "snr_per_seed": snrs, "read_pairs": int(max(r["read_pairs"] for r in rows)),
            "max_pulses_per_cell": int(max(r["max_pulses_per_cell"] for r in rows)),
            "n_failed_runs": int(sum("error" in r for r in rows))}


def run_config(config, seeds, mapper=map):
    """Train `config` on each seed and summarize."""
    return _summarize(list(mapper(_train_one, [(config, s) for s in seeds])))


def _sweep_config(knob, value):
    return dict(CANDIDATE, **{knob: value})


def _shrink(config):
    """--quick: same wiring, tiny budgets."""
    return dict(config, chunk=min(config["chunk"], 4), n_chunks=min(config["n_chunks"], 5))


def _key(knob, value):
    return f"sweep/{knob}/{value!r}"


def run_gate(*, nproc=1, quick=False):
    """Run the guard, the candidate, its clean control, the recorded comparators, the vendored
    cross-check and the Observed sweeps; classify with the frozen classify_infabric."""
    seeds = HELD_OUT_SEEDS[:2] if quick else HELD_OUT_SEEDS
    sweep_seeds = SWEEP_SEEDS[:1] if quick else SWEEP_SEEDS
    fix = _shrink if quick else (lambda c: c)
    named = {"candidate": (fix(CANDIDATE), seeds), "guard": (fix(GUARD), seeds),
             "candidate_clean": (fix(CANDIDATE_CLEAN), seeds),
             "candidate_mismatch": (fix(CANDIDATE_MISMATCH), seeds)}
    named.update({f"recorded/{k}": (fix(c), seeds) for k, c in RECORDED.items()})
    for knob, values in SWEEPS.items():
        for v in (values[:1] if quick else values):
            named[_key(knob, v)] = (fix(_sweep_config(knob, v)), sweep_seeds)
    jobs = [(name, cfg, s) for name, (cfg, ss) in named.items() for s in ss]
    xjobs = [(CANDIDATE["beta"], K, s, 5 if quick else N_STEPS)
             for K in ((10_000,) if quick else (100, 1_000, 10_000)) for s in (seeds[:1] if quick else seeds)]
    if nproc > 1:
        with Pool(nproc, initializer=_be_nice) as pool:
            rows = pool.map(_train_one, [(c, s) for _, c, s in jobs], chunksize=1)
            xrows = pool.map(_vendored_one, xjobs, chunksize=1)
    else:
        rows = [_train_one((c, s)) for _, c, s in jobs]
        xrows = [_vendored_one(j) for j in xjobs]
    by = {}
    for (name, _, _), row in zip(jobs, rows):
        by.setdefault(name, []).append(row)
    out = {name: _summarize(rs) for name, rs in by.items()}
    cross = {}
    for (_, K, _, _), v in zip(xjobs, xrows):
        cross.setdefault(str(K), []).append(float(v))
    audit = rule_audit()
    cand, guard, mism = out["candidate"], out["guard"], out["candidate_mismatch"]
    verdict = classify_infabric(cand["snr"], cand["frac_pass"], mism["snr"], mism["frac_pass"],
                                guard["snr"], audit.is_physical(),
                                cand["read_pairs"], READ_BUDGET,
                                cand["max_pulses_per_cell"], ENDURANCE_BUDGET)
    sweeps = {knob: [dict(value=v, **out[_key(knob, v)]) for v in values if _key(knob, v) in out]
              for knob, values in SWEEPS.items()}
    return {
        "config": {"candidate": CANDIDATE, "guard": GUARD, "read_budget": READ_BUDGET,
                   "averager_gain_mismatch": AVERAGER_GAIN_MISMATCH,
                   "sigma_fg": SIGMA_FG, "seeds": list(seeds), "sweep_seeds": list(sweep_seeds),
                   "nominal_cfg": dataclasses.asdict(fg_device_config()), "quick": bool(quick)},
        "verdict": verdict, "candidate": cand, "guard": guard, "candidate_clean": out["candidate_clean"],
        "candidate_mismatch": mism,
        "recorded": {k: out[f"recorded/{k}"] for k in RECORDED},
        "sweeps": sweeps,
        "vendored_crosscheck": {K: {"snr": float(np.mean(v)), "snr_per_seed": v,
                                    "frac_pass": float(np.mean([x >= PASS_SNR for x in v]))}
                                for K, v in cross.items()},
        "audit": {"breakdown": {f"{g}|{w}": c for (g, w), c in audit.breakdown().items()},
                  "is_physical": audit.is_physical()},
    }


def _print_summary(res):
    v = res["verdict"]
    line = lambda r: f"SNR {r['snr']:.2f}  {round(r['frac_pass'] * len(r['snr_per_seed']))}/{len(r['snr_per_seed'])} seeds >= 3"
    print("=" * 78)
    print("PHASE-1b in-fabric redirect gate — averaged two-read rule, strong nudge (parity-3, FG nominal)")
    print("=" * 78)
    print(f"GATE (frozen classify_infabric): {v['status']}   in_fabric_achieved={v['in_fabric_achieved']}  "
          f"idealized_pass_only={v['idealized_pass_only']}  provisional={v['provisional']}")
    print(f"  candidate @ sigma_fg : {line(res['candidate'])}  read pairs {v['read_pairs']:,} "
          f"(budget {v['read_budget']:,})  max pulses/cell {v['max_pulses_per_cell']}")
    print(f"  guard (vendored rule, clean reads): {line(res['guard'])}   guard_ok={v['guard_ok']}")
    print(f"  candidate, clean reads            : {line(res['candidate_clean'])}")
    print(f"  candidate, averager mismatch {res['config']['averager_gain_mismatch']:g}: {line(res['candidate_mismatch'])}"
          f"   robust_to_mismatch={v['robust_to_mismatch']}")
    for k, r in res["recorded"].items():
        print(f"  recorded/{k:<24}: {line(r)}  max pulses/cell {r['max_pulses_per_cell']}")
    for K, r in res["vendored_crosscheck"].items():
        print(f"  vendored cross-check K={K:<6}: SNR {r['snr']:.2f} (best-so-far)")
    print(f"  audit is_physical={res['audit']['is_physical']}")
    print("\n-- Observed sweeps (one knob at a time around the candidate) --")
    for knob, rows in res["sweeps"].items():
        print(f"  {knob:<22} " + "  ".join(f"{r['value']:g}:{r['snr']:.2f}" for r in rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase-1b in-fabric redirect gate.")
    ap.add_argument("--out", default="infabric_parity3.json")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="tiny local smoke")
    args = ap.parse_args(argv)
    res = run_gate(nproc=args.nproc, quick=args.quick)
    _print_summary(res)
    with open(args.out, "w") as fp:
        json.dump(res, fp, indent=2)
    print(f"\nraw numbers -> {args.out}")
    return res


if __name__ == "__main__":
    main()
