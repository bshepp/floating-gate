"""Brute-force the frozen Phase-0 decision function over its input space.

The pre-registration audit: confirm `classify_h5` returns the documented verdict on
representative inputs and at the threshold boundaries, and that the consistency / provisional
flags behave as documented.
"""
import pytest

from verdict import (
    classify_h5, classify_transfer, classify_build,
    PASS_SNR, FORECLOSE_SNR, SIGMA_REALISTIC_FG,
)


def test_pass_when_half_rule_tolerates_realistic_noise():
    """snr_half >= 3 at realistic noise -> PASS (the buildable object survives)."""
    res = classify_h5(snr_half=3.5, snr_full=0.4)
    assert res["status"] == "PASS"


def test_foreclose_when_half_rule_fragile():
    """snr_half < 1 -> FORECLOSE (even the robust half-co-located rule dies)."""
    res = classify_h5(snr_half=0.4, snr_full=0.2)
    assert res["status"] == "FORECLOSE"


def test_boundary_in_between():
    res = classify_h5(snr_half=2.0, snr_full=0.5)
    assert res["status"] == "BOUNDARY"


def test_verdict_keys_only_on_half_rule():
    """A healthy half rule PASSes even though the full (two-read) rule has collapsed."""
    res = classify_h5(snr_half=4.0, snr_full=0.1)
    assert res["status"] == "PASS"
    assert res["full_rule_collapses_as_expected"] is True


def test_threshold_edges_are_inclusive_as_documented():
    assert classify_h5(PASS_SNR, 0.0)["status"] == "PASS"
    assert classify_h5(FORECLOSE_SNR, 0.0)["status"] == "BOUNDARY"   # SNR==1 not foreclosed
    assert classify_h5(FORECLOSE_SNR - 1e-9, 0.0)["status"] == "FORECLOSE"


def test_full_rule_collapse_flag_tracks_snr_full():
    """The consistency check: collapse flag is True iff snr_full < FORECLOSE_SNR."""
    assert classify_h5(3.5, 0.5)["full_rule_collapses_as_expected"] is True
    assert classify_h5(3.5, 2.0)["full_rule_collapses_as_expected"] is False


def test_verdict_is_provisional_until_device_noise_confirmed():
    """Default operating point is provisional; flips to final once confirmed."""
    prov = classify_h5(3.5, 0.4)
    assert prov["provisional"] is True
    assert prov["sigma_fg"] == SIGMA_REALISTIC_FG
    final = classify_h5(3.5, 0.4, sigma_fg=0.008, sigma_confirmed=True)
    assert final["provisional"] is False


def test_later_phase_verdicts_are_not_yet_frozen():
    with pytest.raises(NotImplementedError):
        classify_build()


def test_transfer_pass_when_half_transfers_and_endurance_ok():
    res = classify_transfer(snr_half=8.0, snr_full=0.0, snr_robust=0.0,
                            writes_per_cell=300, endurance_budget=100_000, robust_reads_K=10_000)
    assert res["status"] == "PASS"
    assert res["endurance_ok"] is True
    assert res["provisional"] is True


def test_transfer_forecloses_when_half_rule_dies():
    res = classify_transfer(snr_half=0.4, snr_full=0.0, snr_robust=0.0,
                            writes_per_cell=300, endurance_budget=100_000, robust_reads_K=10_000)
    assert res["status"] == "FORECLOSE"
    assert res["endurance_ok"] is True   # foreclosed by SNR, not by endurance


def test_transfer_forecloses_when_endurance_blown_even_if_half_passes():
    res = classify_transfer(snr_half=8.0, snr_full=0.0, snr_robust=0.0,
                            writes_per_cell=200_000, endurance_budget=100_000, robust_reads_K=10_000)
    assert res["status"] == "FORECLOSE"
    assert res["endurance_ok"] is False


def test_transfer_boundary_in_between():
    res = classify_transfer(snr_half=2.0, snr_full=0.0, snr_robust=0.0,
                            writes_per_cell=300, endurance_budget=100_000, robust_reads_K=1)
    assert res["status"] == "BOUNDARY"
    assert res["endurance_ok"] is True
    assert res["provisional"] is True


def test_transfer_records_elevated_in_fabric_verdicts():
    res = classify_transfer(snr_half=8.0, snr_full=0.0, snr_robust=4.0,
                            writes_per_cell=300, endurance_budget=100_000, robust_reads_K=10_000)
    assert res["full_status"] == "FORECLOSE"      # two-read rule dead on read noise
    assert res["robust_status"] == "PASS"         # multi-read averaging clears the bar
    assert res["in_fabric_achieved"] is True
    assert res["robust_reads_K"] == 10_000


def test_transfer_in_fabric_not_achieved_when_robust_subthreshold():
    res = classify_transfer(snr_half=8.0, snr_full=0.0, snr_robust=0.5,
                            writes_per_cell=300, endurance_budget=100_000, robust_reads_K=10_000)
    assert res["in_fabric_achieved"] is False


def test_transfer_flips_to_final_when_params_confirmed():
    res = classify_transfer(snr_half=8.0, snr_full=0.0, snr_robust=0.0,
                            writes_per_cell=300, endurance_budget=100_000, robust_reads_K=1,
                            params_confirmed=True)
    assert res["provisional"] is False


# --- Phase-1b: classify_access (frozen 2026-11-05) --------------------------------------------------
from verdict import classify_access, ACCESS_BUDGET_USD   # noqa: E402


def test_access_buy_for_affordable_exposed_floating_gate():
    res = classify_access(is_floating_gate=True, price_usd=2499, fg_programming_user_exposed=True)
    assert res["status"] == "BUY"
    assert res["replaces_characterization_tapeout"] is True
    assert res["budget_usd"] == ACCESS_BUDGET_USD


def test_access_forecloses_switched_cap_part_even_if_cheap():
    res = classify_access(is_floating_gate=False, price_usd=156, fg_programming_user_exposed=False)
    assert res["status"] == "FORECLOSE"
    assert res["reason"].startswith("not a floating-gate")
    assert res["replaces_characterization_tapeout"] is False


def test_access_forecloses_when_fg_programming_not_exposed():
    res = classify_access(True, 2499, fg_programming_user_exposed=False)
    assert res["status"] == "FORECLOSE"
    assert "not user-exposed" in res["reason"]


def test_access_forecloses_over_budget_and_budget_edge_is_inclusive():
    assert classify_access(True, ACCESS_BUDGET_USD + 1, True)["status"] == "FORECLOSE"
    assert classify_access(True, ACCESS_BUDGET_USD, True)["status"] == "BUY"
    assert classify_access(True, 6000, True, budget_usd=7000)["status"] == "BUY"


def test_access_foreclosure_precedence_device_before_exposure_before_price():
    res = classify_access(False, 10_000, False)
    assert res["reason"].startswith("not a floating-gate")
    res = classify_access(True, 10_000, False)
    assert "not user-exposed" in res["reason"]


def test_access_in_fabric_records_are_elevated_not_gating():
    for flag, ceiling, path in [(True, "(physical, physical)", "device"),
                                (False, "(cpu, physical)", "mpw"),
                                (None, "(cpu, physical)", "unknown")]:
        res = classify_access(True, 2499, True, run_mode_local_write=flag)
        assert res["status"] == "BUY"                     # the purchase does not hinge on it
        assert res["audit_ceiling"] == ceiling
        assert res["in_fabric_path"] == path
        assert res["vendor_query_needed"] is (flag is None)


# --- classify_infabric (Phase 1d), FROZEN 2026-12-18 --------------------------------------------------
import itertools

from verdict import classify_infabric, MIN_FRAC_PASS

_OK = dict(snr_guard=5.0, is_physical=True, read_pairs=3_000_000, read_budget=3_000_000,
           max_pulses_per_cell=500, endurance_budget=100_000)
_MM = dict(snr_mismatch=4.0, frac_pass_mismatch=1.0)          # survives the realistic averager
_NO = dict(snr_mismatch=0.0, frac_pass_mismatch=0.0)          # does not


def test_infabric_pass_needs_mean_and_most_seeds():
    assert classify_infabric(snr_candidate=4.0, frac_pass=0.8, **_MM, **_OK)["status"] == "PASS"
    # a mean carried by a few seeds is not a PASS
    assert classify_infabric(snr_candidate=4.0, frac_pass=0.5, **_MM, **_OK)["status"] == "BOUNDARY"
    assert classify_infabric(snr_candidate=4.0, frac_pass=MIN_FRAC_PASS, **_MM, **_OK)["status"] == "PASS"


def test_infabric_foreclose_and_boundary_bands():
    assert classify_infabric(snr_candidate=0.5, frac_pass=0.0, **_MM, **_OK)["status"] == "FORECLOSE"
    assert classify_infabric(snr_candidate=2.0, frac_pass=0.1, **_MM, **_OK)["status"] == "BOUNDARY"
    assert classify_infabric(snr_candidate=3.0, frac_pass=1.0, **_MM, **_OK)["status"] == "PASS"
    assert classify_infabric(snr_candidate=1.0, frac_pass=0.0, **_MM, **_OK)["status"] == "BOUNDARY"


def test_infabric_idealized_pass_is_not_in_fabric_achieved():
    res = classify_infabric(snr_candidate=6.0, frac_pass=1.0, **_NO, **_OK)
    assert res["status"] == "PASS"
    assert res["in_fabric_achieved"] is False and res["idealized_pass_only"] is True
    res = classify_infabric(snr_candidate=6.0, frac_pass=1.0, **_MM, **_OK)
    assert res["in_fabric_achieved"] is True and res["idealized_pass_only"] is False
    # the realistic tier has its own per-seed floor
    res = classify_infabric(snr_candidate=6.0, frac_pass=1.0, snr_mismatch=4.0, frac_pass_mismatch=0.5, **_OK)
    assert res["robust_to_mismatch"] is False and res["in_fabric_achieved"] is False


def test_infabric_invalid_when_harness_guard_fails():
    kw = dict(_OK, snr_guard=2.9)
    for snr in (0.0, 2.0, 50.0):
        res = classify_infabric(snr_candidate=snr, frac_pass=1.0, **_MM, **kw)
        assert res["status"] == "INVALID" and res["in_fabric_achieved"] is False


def test_infabric_invalid_when_any_snr_is_not_finite():
    nan, inf = float("nan"), float("inf")
    for bad in (dict(snr_candidate=nan), dict(snr_mismatch=nan), dict(snr_guard=nan), dict(snr_candidate=inf)):
        kw = dict(snr_candidate=6.0, frac_pass=1.0, **_MM, **_OK)
        kw.update(bad)
        res = classify_infabric(**kw)
        assert res["status"] == "INVALID" and res["in_fabric_achieved"] is False


def test_infabric_learner_that_is_not_in_fabric_cannot_pass():
    res = classify_infabric(snr_candidate=9.0, frac_pass=1.0, **_MM, **dict(_OK, is_physical=False))
    assert res["status"] == "BOUNDARY" and res["in_fabric_achieved"] is False


def test_infabric_over_read_budget_cannot_pass():
    res = classify_infabric(snr_candidate=9.0, frac_pass=1.0, **_MM, **dict(_OK, read_pairs=3_000_001))
    assert res["status"] == "BOUNDARY" and res["within_read_budget"] is False


def test_infabric_endurance_blown_forecloses():
    res = classify_infabric(snr_candidate=9.0, frac_pass=1.0, **_MM, **dict(_OK, max_pulses_per_cell=100_001))
    assert res["status"] == "FORECLOSE" and res["endurance_ok"] is False


def test_infabric_provisional_until_params_confirmed():
    assert classify_infabric(snr_candidate=4.0, frac_pass=1.0, **_MM, **_OK)["provisional"] is True
    assert classify_infabric(snr_candidate=4.0, frac_pass=1.0, params_confirmed=True, **_MM, **_OK)["provisional"] is False


def test_infabric_brute_force_invariants():
    for snr, frac, mm, fmm, guard, phys, pairs, pulses in itertools.product(
            (0.0, 0.99, 1.0, 2.99, 3.0, 20.0), (0.0, 0.74, 0.75, 1.0), (0.0, 2.99, 3.0), (0.74, 0.75),
            (0.0, 2.99, 3.0), (True, False), (1, 3_000_000, 3_000_001), (0, 100_000, 100_001)):
        res = classify_infabric(snr, frac, mm, fmm, guard, phys, pairs, 3_000_000, pulses, 100_000)
        assert res["status"] in {"PASS", "BOUNDARY", "FORECLOSE", "INVALID"}
        assert res["in_fabric_achieved"] == (res["status"] == "PASS" and mm >= 3.0 and fmm >= 0.75)
        assert res["idealized_pass_only"] == (res["status"] == "PASS" and not res["in_fabric_achieved"])
        if res["status"] == "PASS":
            assert (snr >= 3.0 and frac >= 0.75 and guard >= 3.0 and phys
                    and pairs <= 3_000_000 and pulses <= 100_000)
        if guard < 3.0:
            assert res["status"] == "INVALID"
