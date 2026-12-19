"""Accumulate-and-fire rule: structure, accounting, determinism, and the port check that with a zero
threshold and one cycle per check it IS the vendored two-read sign rule. No science numbers."""
import numpy as np
import pytest

from accumulate_fire import make_net, train_accumulate_fire, snr_of, rule_audit
from fg_params import fg_device_config
from noise_interaction import train_coupled_correlated
from transfer_sweep import _build


@pytest.fixture(scope="module")
def net():
    return make_net()


def _run(net, **kw):
    base = dict(seed=3, beta=0.1, theta=0.0, chunk=1, n_chunks=8, train_sigma=0.0)
    base.update(kw)
    return train_accumulate_fire(net, fg_device_config(), **base)


@pytest.mark.parametrize("sigma", [0.0, 0.01])
def test_zero_threshold_single_cycle_is_the_vendored_sign_rule(net, sigma):
    topo, X, y, phi, dphi, s_fn = _build()
    ref = train_coupled_correlated(topo, X, y, phi, dphi, 1.5, fg_device_config(), s_fn=s_fn, n_epochs=8,
                                   seed=3, beta=0.1, train_sigma=sigma)
    ours = _run(net, train_sigma=sigma)
    np.testing.assert_allclose(ours["g_final"], ref["g_final"], atol=1e-12)


def test_a_noisy_window_sums_the_vendored_per_pair_contrasts(net):
    """The gate's code path (many noisy pairs per window, warm-started, strong nudge) against the vendored
    solver, pair by pair."""
    from coupled import _SIGMA, free_voltages, nudged_solve
    from manhattan import init_conductances
    topo, X, y, phi, dphi, s_fn = _build()
    cfg, B, beta = fg_device_config(), 5, 10.0
    ours = _run(net, seed=3, beta=beta, theta=1e12, chunk=B, n_chunks=1, train_sigma=0.01)["acc_final"]
    rng = np.random.default_rng(3)
    g = init_conductances(topo, rng, cfg)
    span = cfg.g_max - cfg.g_min
    n1, n2 = rng.normal(size=(B, g.size)), rng.normal(size=(B, g.size))
    ref = np.zeros(topo.n_params)
    for k in range(B):
        gf = np.clip(g + 0.01 * span * n1[k], cfg.g_min, cfg.g_max)
        gn = np.clip(g + 0.01 * span * n2[k], cfg.g_min, cfg.g_max)
        Vf = free_voltages(topo, gf, X, phi, dphi, 1.5)
        Vn = nudged_solve(topo, gn, X, y, phi, dphi, 1.5, beta, 0.3, Vf=Vf)
        for (a, b, idx) in topo.param_edges:
            ref[idx] += _SIGMA * float(np.sum(s_fn(Vn[:, a] - Vn[:, b]) - s_fn(Vf[:, a] - Vf[:, b]))) / beta
    np.testing.assert_allclose(ours, ref, rtol=1e-7, atol=1e-10)


def test_deterministic(net):
    a, b = _run(net, train_sigma=0.01, chunk=5, theta=0.5), _run(net, train_sigma=0.01, chunk=5, theta=0.5)
    assert np.array_equal(a["g_final"], b["g_final"]) and a["n_pulses"] == b["n_pulses"]


def test_solver_sub_batch_does_not_change_results(net, monkeypatch):
    import accumulate_fire
    a = _run(net, train_sigma=0.01, chunk=10, n_chunks=3, theta=0.5)
    monkeypatch.setattr(accumulate_fire, "_SUB", 3)
    b = _run(net, train_sigma=0.01, chunk=10, n_chunks=3, theta=0.5)
    np.testing.assert_allclose(a["acc_final"], b["acc_final"], rtol=1e-9, atol=1e-12)
    assert np.array_equal(a["g_final"], b["g_final"])


def test_unreachable_threshold_never_writes(net):
    r = _run(net, theta=1e12, chunk=4, n_chunks=3, train_sigma=0.01)
    assert r["n_pulses"] == 0 and r["max_pulses_per_cell"] == 0
    assert np.array_equal(r["g_final"], r["g_init"])
    assert r["n_cycles"] == 12                               # read budget counts every cycle


def test_pulse_accounting(net):
    r = _run(net, chunk=2, n_chunks=6)
    assert r["n_cycles"] == 12
    assert 0 < r["max_pulses_per_cell"] <= 6                 # at most one pulse per cell per check
    assert r["n_pulses"] <= 6 * net.topo.n_params


def test_fired_edges_reset_and_others_keep_integrating(net):
    # A threshold between the largest and typical per-check contrast: some edges fire, some do not.
    lo = _run(net, chunk=1, n_chunks=1, theta=0.0)
    hi = _run(net, chunk=1, n_chunks=1, theta=1e-3)
    assert 0 < hi["n_pulses"] < lo["n_pulses"]
    assert np.all(hi["acc_final"][hi["g_final"] != hi["g_init"]] == 0.0)
    assert np.any(hi["acc_final"] != 0.0)


def test_gain_mismatch_and_leak_change_the_run(net):
    base = _run(net, chunk=4, theta=0.2, train_sigma=0.01)
    assert not np.array_equal(base["acc_final"], _run(net, chunk=4, theta=0.2, train_sigma=0.01,
                                                      gain_mismatch=0.05)["acc_final"])
    assert not np.array_equal(base["acc_final"], _run(net, chunk=4, theta=0.2, train_sigma=0.01,
                                                      leak=0.01)["acc_final"])


def test_leak_discounts_older_read_pairs_within_a_window(net):
    kw = dict(theta=1e12, chunk=50, n_chunks=1, beta=10.0)     # clean reads: every pair adds the same c
    ideal = _run(net, **kw)["acc_final"]                      # = 50 * c
    lam = 0.02
    leaky = _run(net, leak=lam, **kw)["acc_final"]            # = c * sum_j (1 - lam)**j
    np.testing.assert_allclose(leaky, ideal / 50 * (1 - (1 - lam) ** 50) / lam, rtol=1e-9)
    two = _run(net, leak=lam, theta=1e12, chunk=25, n_chunks=2, beta=10.0)["acc_final"]
    np.testing.assert_allclose(two, leaky, rtol=1e-9)         # the window boundary does not matter


def test_chopping_cancels_the_leaked_common_term(net):
    # Clean reads, no writes: every pair is identical, so the sums are exact multiples of one contrast.
    kw = dict(theta=1e12, chunk=6, n_chunks=1, beta=10.0)
    ideal = _run(net, **kw)["acc_final"]
    raw = _run(net, gain_mismatch=0.05, **kw)
    chopped = _run(net, gain_mismatch=0.05, chop=True, **kw)
    np.testing.assert_allclose(chopped["acc_final"], (1.0 + chopped["gain_err"] / 2.0) * ideal, rtol=1e-9)
    assert np.max(np.abs(raw["acc_final"] - ideal)) > 100 * np.max(np.abs(chopped["acc_final"] - ideal))
    assert np.array_equal(_run(net, chop=True, **kw)["acc_final"], ideal)     # no mismatch: chop is a no-op


def test_curve_records_cycles_and_snr_is_nonnegative(net):
    r = _run(net, chunk=2, n_chunks=6, record_every=2)
    assert [c for c, _ in r["curve"]] == [4, 8, 12]
    assert snr_of(net, fg_device_config(), r["g_final"]) >= 0.0


def test_rule_is_audited_physical_on_both_axes():
    assert rule_audit().is_physical() is True
