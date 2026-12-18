"""Batched two-phase relaxation: must agree with the vendored 02 solver it replaces for speed."""
import numpy as np
import pytest

from functools import partial

from batched import BatchedNet, FullDiffNet, HAVE_NUMBA
from crossbar import build_single_rail
from coupled import coupled_update, free_voltages, nudged_solve
from fg_params import fg_device_config
from manhattan import init_conductances
from transfer_sweep import _build


_NETS = {"dense": BatchedNet, "arrow_numpy": partial(FullDiffNet, use_numba=False)}
if HAVE_NUMBA:
    _NETS["arrow_numba"] = partial(FullDiffNet, use_numba=True)


@pytest.fixture(scope="module", params=list(_NETS.values()), ids=list(_NETS))
def setup(request):
    topo, X, y, phi, dphi, s_fn = _build()
    cfg = fg_device_config()
    rng = np.random.default_rng(7)
    G = np.stack([np.clip(init_conductances(topo, rng, cfg) + rng.normal(size=topo.n_params),
                          cfg.g_min, cfg.g_max) for _ in range(5)])
    return topo, X, y, phi, dphi, s_fn, G, request.param(topo, X, y, a=0.4, V_drive=1.5)


def test_free_matches_vendored_per_sample(setup):
    topo, X, y, phi, dphi, s_fn, G, net = setup
    Vf = net.free(G)
    assert Vf.shape == (5, 8, topo.n_nodes)
    for k in range(5):
        np.testing.assert_allclose(Vf[k], free_voltages(topo, G[k], X, phi, dphi, 1.5), atol=1e-9)


@pytest.mark.parametrize("beta", [0.1, 1.0])
def test_nudged_matches_vendored_per_sample(setup, beta):
    topo, X, y, phi, dphi, s_fn, G, net = setup
    Vf = net.free(G)
    Vn = net.nudged(G, Vf, beta=beta, target=0.3)
    for k in range(5):
        ref = nudged_solve(topo, G[k], X, y, phi, dphi, 1.5, beta, 0.3, Vf=Vf[k])
        np.testing.assert_allclose(Vn[k], ref, atol=1e-9)


@pytest.mark.parametrize("beta", [0.1, 1.0, 10.0, 20.0])
def test_contrast_matches_vendored_coupled_update(setup, beta):
    topo, X, y, phi, dphi, s_fn, G, net = setup
    dg = net.contrast(G, G, beta=beta, target=0.3)          # same conductances in both phases
    assert dg.shape == (5, topo.n_params)
    for k in range(5):
        ref = coupled_update(topo, G[k], X, y, phi, dphi, 1.5, s_fn, beta=beta, target=0.3)
        np.testing.assert_allclose(dg[k], ref, rtol=1e-7, atol=1e-9)


def test_contrast_uses_separate_conductances_per_phase(setup):
    topo, X, y, phi, dphi, s_fn, G, net = setup
    a = net.contrast(G, G, beta=0.1, target=0.3)
    b = net.contrast(G, G * 1.01, beta=0.1, target=0.3)
    assert not np.allclose(a, b)


def test_single_vector_is_a_batch_of_one(setup):
    topo, X, y, phi, dphi, s_fn, G, net = setup
    np.testing.assert_allclose(net.contrast(G[0], G[0], beta=0.1, target=0.3)[0],
                               net.contrast(G, G, beta=0.1, target=0.3)[0], atol=1e-12)


def test_warm_start_does_not_change_the_solution(setup):
    topo, X, y, phi, dphi, s_fn, G, net = setup
    cold = net.contrast(G, G * 1.02, beta=10.0, target=0.3)
    warm = net.contrast(G, G * 1.02, beta=10.0, target=0.3, V0=net.free(G[0]))
    np.testing.assert_allclose(warm, cold, rtol=1e-7, atol=1e-9)


def test_fast_path_refuses_other_topologies():
    topo, X, y, *_ = _build()
    with pytest.raises(ValueError):
        FullDiffNet(build_single_rail(8), X, y)
