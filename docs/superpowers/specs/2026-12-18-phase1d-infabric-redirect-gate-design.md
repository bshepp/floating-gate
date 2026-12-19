# Design — Phase 1d: the in-fabric redirect gate (`classify_infabric`)

**Date:** 2026-12-18 · **Status:** pre-registered and frozen in commit `8baf63f`; run once on the held-out
seeds the same day. Result: `docs/superpowers/findings/2026-12-18-phase1d-infabric-redirect-gate-findings.md`.
After the run only this status line and the phase label were edited: the gate was frozen and run as
"Phase 1b" on a branch that predated `main`'s device-access gate (Phase 1b) and differential-pair gate
(Phase 1c), and was renumbered 1d on merge.
**Parent:** `2026-06-25-phase1-transfer-sim-gate-design.md` (Phase 1). **Follows:** the Phase-1 elevated
FORECLOSE of the in-fabric rule, as corrected in
`docs/superpowers/findings/2026-12-16-phase1-noise-interaction-findings.md`.
**Decided without the user in the loop** (overnight autonomous session). The choices in §2–§5 are mine;
they are listed in §8 so they can be overruled. An independent adversarial review was run before the
freeze; §9 records what it changed.

## 0. The question

`08` exists to find an update that stays in the fabric. Phase 1 left that at FORECLOSE: the two-read
coupled rule, the only `(physical, physical)` object, reads SNR 0 at `σ_fg`, and averaging up to 10⁴ reads
did not rescue it. The follow-up showed why: read noise swamps the contrast, and unequal write pulses turn
the resulting random signs into drift.

Phase 1 tested that rule at one nudge strength, `β=0.1`. This gate asks:

> **Does the same in-fabric rule learn parity-3 at `σ_fg` on the FG nominal device, within the read budget
> Phase 1 already admitted, when the nudge is strong?**

## 1. What the pilots showed (exploratory, seeds 0–9; not evidence for the gate)

All at the FG nominal (`fg_params.py`), independent free/nudged reads.

- **`β=0.1` is a very weak nudge.** It moves the output 0.5% of the way to the target. `β=10` moves it 52%;
  `β=30` overshoots (154%) and fails to learn even with clean reads (SNR 0.21).
- **The contrast keeps its direction up to about `β=10`.** Cosine with the true loss gradient at init:
  1.000 (`β=0.1`), 0.998 (1), 0.978 (3), 0.818 (10), 0.437 (30).
- **Signal scales with `β`; read noise in the contrast does not.** Median per-pair signal/noise on the
  input→hidden edges at `σ_fg`: 0.0008 at `β=0.1`, 0.063 at `β=10`.
- **The noise is concentrated in one edge class.** Per-pair signal/noise at `β=10`: input→hidden 0.06,
  ground→hidden 1.2, hidden→output 22.
- **A strong nudge alone is not enough** (one pair per write): `β=10` reads 0 at σ=1e-3.
- **Strong nudge plus averaging passed on the pilot seeds.** The direct evidence for the gate's
  configuration is thin: per-pair simulation, `β=10`, **3 seeds**, final-state SNR 5.69 at 10⁴ pairs per
  write (3/3) and 4.62 at 10³ (3/3). A proxy agrees on 10 seeds: the vendored trainer at effective read
  noise `σ_fg/√K`, best-so-far, gives 6.50 at K=10⁴ (10/10), 4.94 at K=10³ (10/10), 0.00 at K=10²; and at
  K=10⁴ it gives 0.00 for `β=1` and `β=0.1`.
- **A thresholded variant ("accumulate-and-fire") does not**: 1.56 at best (0/3). The quiet hidden→output
  edges fire at almost every check (~15,000 pulses per cell) and the network oscillates.
- **More steps are not better.** 10³ pairs × 3,000 steps ends at 1.54 where × 300 steps ends at 4.62.

Scratch scripts, not kept; every number that matters is re-measured by the gate on new seeds.

## 2. The candidate (one configuration, fixed here)

`02`'s two-read coupled sign rule with two changes, both local to the array:

1. **Strong nudge:** `β = 10`.
2. **Averaging:** each edge integrates its own contrast `s(ΔVᴺ) − s(ΔVᶠ)` over **K = 10⁴** free/nudged read
   pairs, then takes one fixed-size sign pulse and restarts. 300 writes per run, as in Phases 0 and 1.

Read budget: K × 300 = **3×10⁶ pairs**. The number is inherited: Phase 1 searched averaging factors up
to K=10⁴ (`ROBUST_K_GRID`) over 300 steps and would have recorded a pass there as `in_fabric_achieved`.
**The mechanism is not inherited.** Phase 1 modeled averaging as lower effective read noise on the
conductances. Here each edge integrates 10⁴ contrast samples across two time-separated phases. That is a
per-synapse analog integrator: new hardware, simulated pair by pair.

**Audit:** gradient source `physical` (the per-edge two-phase contrast, integrated at the edge), write
`physical` (pulse). No off-array gradient is computed. Whether a per-edge integrator is "the fabric" is a
judgment; §3 makes the verdict depend on how good that integrator has to be.

## 3. The frozen verdict — `classify_infabric` (`verdict.py`)

```
classify_infabric(snr_candidate, frac_pass, snr_mismatch, frac_pass_mismatch, snr_guard, is_physical,
                  read_pairs, read_budget, max_pulses_per_cell, endurance_budget,
                  params_confirmed=False)
```

**Tier 1 — `status`, the rule with an ideal averager:**
- **INVALID** if `snr_guard < 3` or any SNR is not finite (a run failed). No verdict.
- **FORECLOSE** if endurance is exceeded or `snr_candidate < 1`.
- **PASS** iff `snr_candidate ≥ 3` **and** `frac_pass ≥ 0.75` (15 of 20 seeds) **and** physical on both
  axes **and** within the read budget and endurance.
- **BOUNDARY** otherwise.

**Tier 2 — `in_fabric_achieved`, the rule with a realistic averager:** True iff tier 1 is PASS **and** the
same candidate, with a fixed per-edge gain error of **0.1%** (std) between the integrator's nudged and
free phases, also reaches SNR ≥ 3 on ≥ 75% of seeds. A tier-1 PASS without tier 2 is reported as
`idealized_pass_only`. This is the portfolio lesson `idealized-pass-is-not-realistic-pass`, frozen into
the function instead of left to the reader.

Why 0.1%: about the ratio matching of good integrated capacitors, and it is the *effective* error after
any cancellation such as chopping. It was fixed before any run with mismatch; the reviewer's estimate
(§9) is that it is near the rule's tolerance, so tier 2 may well fail.

Three deliberate differences from the earlier gates:
- **It keys on an in-fabric object.** `classify_h5` and `classify_transfer` key on the CPU-gradient rule.
- **Final-state SNR.** The earlier gates score the best checkpoint seen in training; a device cannot pick
  that. Stricter, so not comparable digit-for-digit with Phase 1's 10.92.
- **A per-seed floor**, so a mean carried by a few seeds cannot pass.

## 4. Held-out seeds

The configuration in §2 was chosen on seeds 0–9. The gate runs on **seeds 100–119** (20 seeds), which no
run in this repo has used. Sweeps use seeds 100–109.

## 5. Controls

- **Harness-integrity guard (hard abort → INVALID):** the vendored rule itself (`β=0.1`, one pair per
  write) with clean reads, through the new harness. Pilot on seeds 0–9: final-state 5.24, 9/10.
  The guard does not exercise the candidate's own path (many noisy pairs per window, `β=10`). Tests cover
  that instead: a noisy 5-pair window at `β=10` is checked against the vendored solver pair by pair, and
  the batched contrast is pinned to the vendored one at `β` ∈ {0.1, 1, 10, 20}.
- **Candidate positive control:** the candidate with clean reads. Recorded; not gating.
- **Cross-check:** the candidate through the vendored trainer at effective read noise `σ_fg/√K`, K ∈
  {10², 10³, 10⁴}, best-so-far. An independent code path. Recorded; not gating.

## 6. Recorded co-equally (Observed; none enters the verdict)

- `weak_nudge_same_budget`: `β=0.1`, K=10⁴ — Phase 1's averaged candidate, simulated pair by pair.
- `accumulate_and_fire`: threshold 1.0, check every 200 pairs, same total read budget.
- One-knob sweeps around the candidate (seeds 100–109):
  - pairs per write {100, 300, 10³, 3×10³, 10⁴};
  - `β` {1, 3, 10, 20};
  - read noise {0, 0.003, 0.01, 0.02, 0.05};
  - averager gain error {1e-5, 1e-4, 1e-3, 1e-2} — locates the tolerance tier 2 probes at one point;
  - averager leak per pair {1e-4 … 1e-1} — with a write every window this only shortens the effective
    window to about 2/leak pairs, so it restates the pairs-per-write sweep as a time constant;
  - writes per run {100, 300, 1000} at 10⁴ pairs each — over budget beyond 300; asks whether the result
    depends on stopping at the pre-registered step. **If SNR at 1000 writes is below 3, the findings must
    say the pass depends on an external stop.**
- Not swept: chopping. The model's chopping cancels the gain error exactly, so a sweep of it could not
  fail. Integrator offset is not modeled separately; it acts like the gain error (a fixed bias per edge).

## 7. Components

- `verdict.py` — adds `classify_infabric`. The two frozen functions are byte-identical.
- `batched.py` — batched two-phase solvers, pinned to the vendored solver. Speed only.
- `accumulate_fire.py` — the rule (averaging is its `theta=0` case), with leak, gain error and chopping.
- `infabric_gate.py` — runner; pre-registered constants in one block; `infabric_parity3.json`.
- One pytest module per source module.

## 8. Risks, and the choices to overrule

- **`is_physical` is a judgment.** The integrator is per-synapse hardware Phase 1 did not model. Tier 2
  bounds the judgment from one side (the integrator must not need to be better than 0.1%); a reader who
  holds that no per-edge integrator is "the fabric" should read any PASS here as BOUNDARY.
- **Two things outside the array are still assumed.** The nominal device assumes closed-loop
  program-verify (`fg_params.py`), which is a write controller; and training stops at step 300 by an
  outside schedule. Neither computes a gradient. Both are inherited from Phase 1.
- **One evaluation noise stream is reused for every seed** (eval seed 12345), so per-seed SNRs share
  evaluation noise. Not a leak; it makes seeds slightly less independent than their count suggests.
- **`β=10` is outside the regime where the contrast is the exact gradient** (cosine 0.82 at init). The rule
  still descends; the gate measures whether it learns, not whether it is exact.
- **Independent reads are the hard case.** Any shared noise helps (2026-12-16 findings); none is assumed.
- **Still provisional.** Device parameters are literature values; `params_confirmed=False`.
- **Still parity-3, one topology.** The 300-step cap is inherited; the pilots show longer training can
  lower the final-state SNR, so step count is a real hyperparameter this gate does not explore.
- **Forking paths.** One configuration, one metric, one seed set, fixed before the run. The pilots were
  wide; that is why the gate uses seeds they never saw.

## 9. Pre-freeze review (2026-12-18)

A fresh reviewer, given the code and this spec but not my reasoning, was asked to find ways the gate could
report a false result. No harness bug was found: no information leak (the clean-conductance warm start is
only a Newton starting point; warm vs cold differs by ≤ 1.3e-12 per pair), the noise model matches the
vendored one, accounting and final-state scoring are as stated, seeds 100–119 are unused elsewhere, and
`classify_infabric` matched its spec on 2,304 input combinations.

It changed four things before the freeze:
1. **Tier 2 was added.** The reviewer estimated that at init a 0.1% gain error already outweighs the
   signal on about 22% of edges, and 1% on about 60%. An ideal-averager pass alone would have set
   `in_fabric_achieved`.
2. **The chopped-mismatch sweep was dropped** (it could not fail) and **the leak sweep was relabeled**
   (it only shortens the window).
3. **"Not a new allowance" was withdrawn** (§2).
4. **Pin tests were added** for the candidate's own code path at `β=10`, and a failed solve or non-finite
   SNR now yields INVALID instead of a number.
