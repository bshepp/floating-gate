"""Post-hoc averager-mismatch diagnostic. Structure, wiring and the exact identities it relies on;
no science numbers."""
import json

import numpy as np
import pytest

import averager_mismatch as am
from accumulate_fire import TARGET, make_net
from fg_params import fg_device_config
from manhattan import init_conductances


@pytest.fixture(scope="module")
def net():
    return make_net()


def _g(net, seed=0):
    return init_conductances(net.topo, np.random.default_rng(seed), fg_device_config())


def test_edge_classes_follow_the_topology(net):
    cls = am.edge_classes(net.topo)
    assert [int(np.sum(cls == c)) for c in am.EDGE_CLASSES] == [48, 16, 16]
    for a, b, idx in net.topo.param_edges:
        assert (cls[idx] == "input->hidden") == (a in (0, 1, 2))
        assert (cls[idx] == "hidden->output") == (b in net.topo.readout)


def test_leak_ratio_is_the_stated_quotient_and_linear_in_the_gain_error(net):
    g = _g(net)
    Sf, Sn = net.cocontents(g[None, :], g[None, :], beta=10.0, target=TARGET)
    want = 1e-3 * np.abs(Sn[0]) / np.abs(Sn[0] - Sf[0])
    assert np.allclose(am.leak_ratio(net, g, 10.0, 1e-3), want)
    assert np.allclose(am.leak_ratio(net, g, 10.0, 1e-2), 10 * want)


def test_edge_voltages_reproduce_the_cocontent_contrast(net):
    g = _g(net, 1)
    uf, un = am.edge_voltages(net, g, 10.0)
    s = lambda u: 0.5 * u * u + 0.25 * net.a * u ** 4
    Sf, Sn = net.cocontents(g[None, :], g[None, :], beta=10.0, target=TARGET)
    assert uf.shape == (8, net.topo.n_params)
    assert np.allclose(s(uf).sum(axis=0), Sf[0]) and np.allclose(s(un).sum(axis=0), Sn[0])


@pytest.mark.parametrize("beta", [3.0, 20.0])
def test_states_are_odd_in_the_pattern(net, beta):
    assert am.odd_symmetry_deviation(net, _g(net, 2), beta) < 1e-9


def test_odd_quantities_cancel_over_the_pattern_set(net):
    uf, un = am.edge_voltages(net, _g(net, 3), 10.0)
    f = lambda u: u + net.a * u ** 3
    assert np.abs(f(uf).sum(axis=0)).max() < 1e-9 and np.abs((un - uf).sum(axis=0)).max() < 1e-9


def test_clean_states_start_at_init_and_move(net):
    g0, g1 = am.clean_states(net, fg_device_config(), 0, 10.0, n_steps=3)
    assert np.array_equal(g0, _g(net, 0)) and not np.array_equal(g0, g1)


def test_mechanism_rows_cover_every_cell():
    m = am.mechanism(seeds=(0,), betas=(10.0,), n_steps=3)
    assert {(r["state"], r["edge_class"]) for r in m["rows"]} == {(s, c) for s in ("init", "trained")
                                                                 for c in am.EDGE_CLASSES}
    assert m["max_odd_symmetry_deviation"] < 1e-9
    assert all(np.isfinite(r["median_leak_ratio"]) and r["median_abs_u_free"] > 0 for r in m["rows"])


def test_gain_grid_orders_cells_and_solves_every_run():
    rows = am.gain_grid(seeds=(0,), betas=(10.0,), errors=(0.0, 1e-2), quick=True)
    assert [(r["beta"], r["gain_error"]) for r in rows] == [(10.0, 0.0), (10.0, 1e-2)]
    assert all(r["n_failed_runs"] == 0 for r in rows)


def test_main_quick_writes_json(tmp_path):
    out = tmp_path / "am.json"
    am.main(["--quick", "--nproc", "1", "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["config"]["post_hoc"] is True and res["config"]["seeds"] == [0]
    assert set(res) == {"config", "mechanism", "gain_grid"}
