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


def test_curve_records_cycles_and_snr_is_nonnegative(net):
    r = _run(net, chunk=2, n_chunks=6, record_every=2)
    assert [c for c, _ in r["curve"]] == [4, 8, 12]
    assert snr_of(net, fg_device_config(), r["g_final"]) >= 0.0


def test_rule_is_audited_physical_on_both_axes():
    assert rule_audit().is_physical() is True
