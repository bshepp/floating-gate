"""Phase-1d gate runner: pre-registered constants, wiring, determinism. No science numbers."""
import json

import infabric_gate as ig
from fg_params import ENDURANCE_BUDGET, SIGMA_FG


def test_candidate_spends_exactly_the_read_budget():
    c = ig.CANDIDATE
    assert c["chunk"] * c["n_chunks"] == ig.READ_BUDGET == 10_000 * 300   # Phase 1's largest K x its 300 steps
    assert c["theta"] == 0.0                                              # write every window: the sign rule


def test_guard_is_the_vendored_rule_with_clean_reads():
    assert ig.GUARD == dict(beta=0.1, theta=0.0, chunk=1, n_chunks=300, train_sigma=0.0)


def test_held_out_seeds_were_never_used_before():
    used = set(range(10))                       # Phase 0, Phase 1, noise_interaction and the pilots
    assert not used & set(ig.HELD_OUT_SEEDS) and len(ig.HELD_OUT_SEEDS) == 20
    assert set(ig.SWEEP_SEEDS) <= set(ig.HELD_OUT_SEEDS)


def test_sweeps_include_the_gate_point_or_span_it():
    assert ig.CANDIDATE["chunk"] in ig.SWEEPS["chunk"] and ig.CANDIDATE["beta"] in ig.SWEEPS["beta"]
    assert SIGMA_FG in ig.SWEEPS["train_sigma"] and 0.0 in ig.SWEEPS["train_sigma"]
    assert ig.CANDIDATE["n_chunks"] in ig.SWEEPS["n_chunks"]
    assert ig.AVERAGER_GAIN_MISMATCH in ig.SWEEPS["gain_mismatch"]


def test_realistic_tier_is_the_candidate_plus_only_the_mismatch():
    assert ig.CANDIDATE_MISMATCH == dict(ig.CANDIDATE, gain_mismatch=1e-3)
    assert all(set(ig._sweep_config(k, v)) <= set(ig.CANDIDATE) | {"gain_mismatch", "leak"}
               for k, vs in ig.SWEEPS.items() for v in vs)


def test_a_failed_solve_is_recorded_not_raised(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("did not converge")
    monkeypatch.setattr(ig, "train_accumulate_fire", boom)
    r = ig.run_config(dict(beta=10.0, theta=0.0, chunk=4, n_chunks=5, train_sigma=0.01), [100])
    assert r["n_failed_runs"] == 1 and r["snr"] != r["snr"]            # NaN -> classify_infabric INVALID


def test_run_config_is_deterministic_and_summarized():
    cfg = dict(beta=10.0, theta=0.0, chunk=4, n_chunks=5, train_sigma=0.01)
    a, b = ig.run_config(cfg, [100, 101]), ig.run_config(cfg, [100, 101])
    assert a == b
    assert a["read_pairs"] == 20 and len(a["snr_per_seed"]) == 2
    assert 0.0 <= a["frac_pass"] <= 1.0 and a["max_pulses_per_cell"] <= 5


def test_run_gate_quick_wiring():
    res = ig.run_gate(nproc=1, quick=True)
    assert {"config", "verdict", "candidate", "guard", "candidate_clean", "candidate_mismatch", "recorded",
            "sweeps", "vendored_crosscheck", "audit"} <= set(res)
    v = res["verdict"]
    assert v["status"] in {"PASS", "BOUNDARY", "FORECLOSE", "INVALID"}
    assert v["snr_candidate"] == res["candidate"]["snr"] and v["snr_guard"] == res["guard"]["snr"]
    assert v["frac_pass"] == res["candidate"]["frac_pass"]
    assert v["snr_mismatch"] == res["candidate_mismatch"]["snr"]
    assert v["read_pairs"] == res["candidate"]["read_pairs"]           # what the run did, not a constant
    assert v["read_budget"] == ig.READ_BUDGET and v["endurance_budget"] == ENDURANCE_BUDGET
    assert v["provisional"] is True and res["audit"]["is_physical"] is True
    assert set(res["sweeps"]) == set(ig.SWEEPS) and json.dumps(res)


def test_main_quick_writes_json(tmp_path):
    out = tmp_path / "gate.json"
    ig.main(["--quick", "--nproc", "1", "--out", str(out)])
    assert json.loads(out.read_text())["verdict"]["read_budget"] == ig.READ_BUDGET


def test_lowering_priority_never_raises():
    assert ig._be_nice() in (True, False)
