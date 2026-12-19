"""Post-hoc read-noise x write-side interaction diagnostic. Structure/wiring/determinism only (no
science numbers), plus the port check that the correlated-read trainer IS the vendored rule at common=0."""
import json

import numpy as np
import pytest

from fg_params import fg_device_config
from noise_interaction import train_coupled_correlated, run_cell, run_interaction, WRITE_VARIANTS, main
from readnoise import train_coupled_noisy
from transfer_sweep import _build


def _train_both(sigma, common):
    topo, X, y, phi, dphi, s_fn = _build()
    cfg = fg_device_config()
    ours = train_coupled_correlated(topo, X, y, phi, dphi, 1.5, cfg, s_fn=s_fn, n_epochs=8, seed=3,
                                    train_sigma=sigma, common=common)
    ref = train_coupled_noisy(topo, X, y, phi, dphi, 1.5, cfg, n_epochs=8, seed=3, target=0.3, beta=0.1,
                              s_fn=s_fn, train_sigma=sigma, mode="sign")
    return ours, ref


@pytest.mark.parametrize("sigma", [0.0, 0.01])
def test_common_zero_reproduces_vendored_rule_bit_for_bit(sigma):
    ours, ref = _train_both(sigma, 0.0)
    assert np.array_equal(ours["g"], ref["g"])


def test_common_mode_reads_change_the_update():
    ours, ref = _train_both(0.01, 1.0)
    assert not np.array_equal(ours["g_final"], ref["g"])


def test_common_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        _train_both(0.01, 1.5)


def test_write_variants_isolate_the_write_side():
    assert WRITE_VARIANTS["nominal"] == {}
    assert WRITE_VARIANTS["linear_symmetric"] == {"nonlin": 0.0, "asym": 1.0}


def test_run_cell_is_deterministic_and_records_per_seed():
    kw = dict(write="nominal", train_sigma=0.01, common=0.0, n_epochs=5, seeds=[0, 1])
    a, b = run_cell(**kw), run_cell(**kw)
    assert a == b
    assert len(a["snr_per_seed"]) == 2 and a["snr"] >= 0.0 and a["final_weight_std"] > 0.0


def test_main_quick_writes_json(tmp_path):
    out = tmp_path / "ni.json"
    main(["--quick", "--nproc", "1", "--out", str(out)])
    data = json.loads(out.read_text())
    assert data["post_hoc"] is True
    assert {"config", "independent", "shared"} <= set(data)
