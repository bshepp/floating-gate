# Findings — Phase 1d: the in-fabric redirect gate (strong nudge + per-edge averaging)

**Date:** 2026-12-18
**Verdict (frozen `classify_infabric`):** `status = PASS`, **`idealized_pass_only = True`**,
**`in_fabric_achieved = False`**, `provisional = True`.
In words: the in-fabric rule learns parity-3 at realistic read noise if every synapse has an *ideal*
contrast averager. With a 0.1% gain error in that averager it does not. In-fabric learning at `σ_fg` is
**not achieved**.
**Pre-registration:** `docs/superpowers/specs/2026-12-18-phase1d-infabric-redirect-gate-design.md`,
frozen in commit `8baf63f` before the held-out run. The spec, the candidate and the thresholds were chosen
in an overnight autonomous session without the user in the loop; §8 of the spec lists the choices that can
be overruled.
**Artifact:** `infabric_parity3.json`. Reproduce with `python infabric_gate.py --nproc 6` (about 85 minutes
with 6 workers). Seeds 100–119 (gate) and 100–109 (sweeps); no earlier run used them.
**Rule / audit:** `02`'s two-read coupled sign rule with `β=10` and each edge's contrast integrated over
10⁴ read pairs before one sign pulse. Gradient source `physical`, write `physical`, `is_physical=True`.
**Scope (added on merge, 2026-12-18):** the gate ran on the **Phase-1 single-cell nominal**
(`fg_device_config()`: ν=2, asym=0.3, 8-bit, bidirectional pulses), on a branch cut before Phases 1b and 1c
reached the local `main`. Phase 1c's **injection-only differential pair** (`fg_diffpair.py`, raw ν=3) is the
device-faithful write model for the buyable family, and this gate has **not** been run on it. The gate was
frozen and run under the label "Phase 1b" and renumbered 1d on merge.
**Scoring:** final-state SNR (the weights at the last write), not the best checkpoint. Mean over seeds,
with the count of seeds at SNR ≥ 3. One read pair is one free and one nudged relaxation of all 8 patterns.

---

## Observed

### The gate (20 held-out seeds, FG nominal, `σ_fg = 0.01`, 300 writes)

| run | configuration | SNR (mean) | seeds ≥ 3 | min – max |
|---|---|---|---|---|
| **candidate** | `β=10`, 10⁴ pairs per write, `σ_fg` | **5.70** | **19 / 20** | 2.87 – 7.92 |
| **candidate + averager gain error 0.1%** | same, per-edge gain error std 1e-3 | **2.50** | **7 / 20** | 0.47 – 4.76 |
| guard | vendored rule (`β=0.1`, 1 pair per write), clean reads | 4.19 | 14 / 20 | 1.50 – 7.40 |
| candidate, clean reads | `β=10`, 1 pair per write, σ=0 | 5.37 | 17 / 20 | 1.57 – 7.62 |

- Read pairs used: 3,000,000 of a 3,000,000 budget. Most pulses on any one cell: 300 (budget 100,000).
- No run failed to solve (`n_failed_runs = 0` in every cell).
- The gain error lowered SNR on every one of the 20 seeds (paired difference 3.20 ± 0.30 s.e.).
- The candidate's one failing seed is 106 (2.87).
- The stored verdict re-derives from the artifact's numbers through `classify_infabric`.

Verdict fields: `guard_ok=True`, `within_read_budget=True`, `endurance_ok=True`,
`robust_to_mismatch=False`, `params_confirmed=False`.

### Recorded comparators (same seeds, same read budget; none enters the verdict)

| run | configuration | SNR | seeds ≥ 3 | max pulses per cell |
|---|---|---|---|---|
| weak nudge, same budget | `β=0.1`, 10⁴ pairs per write | 0.00 | 0 / 20 | 300 |
| accumulate-and-fire | `β=10`, threshold 1.0, check every 200 pairs | 0.87 | 1 / 20 | 14,893 |

Cross-check through the vendored trainer (a separate code path: averaging modeled as read noise
`σ_fg/√K` on the conductances, scored best-so-far, `β=10`, same 20 seeds):

| K | 10² | 10³ | 10⁴ |
|---|---|---|---|
| SNR (seeds ≥ 3) | 0.00 (0) | 4.06 (18) | 5.78 (20) |

### Sweeps (one knob at a time around the candidate; 10 seeds, 100–109)

SNR (seeds ≥ 3, of 10). The candidate's value on these 10 seeds is 5.60 (9).

| knob | values → SNR (seeds ≥ 3) |
|---|---|
| read pairs per write | 100 → 0.00 (0) · 300 → 0.00 (0) · 10³ → 3.62 (8) · 3×10³ → 4.87 (9) · 10⁴ → 5.60 (9) |
| nudge `β` | 1 → 0.00 (0) · 3 → 4.84 (10) · 10 → 5.60 (9) · 20 → 6.30 (10) |
| read noise σ | 0 → 5.56 (9) · 0.003 → 5.86 (10) · 0.01 → 5.60 (9) · 0.02 → 6.06 (10) · 0.05 → 0.00 (0) |
| averager gain error | 1e-5 → 5.23 (10) · 1e-4 → 5.46 (10) · 1e-3 → 2.61 (3) · 1e-2 → 0.03 (0) |
| averager leak per pair | 1e-4 → 4.94 (10) · 1e-3 → 4.56 (10) · 1e-2 → 0.00 (0) · 1e-1 → 0.00 (0) |
| writes per run (10⁴ pairs each) | 100 → 0.00 (0) · 300 → 5.60 (9) · 1000 → 5.05 (9) |

The statement the spec required about the last row: **SNR at 1000 writes is 5.05 (9/10), above 3.** On
this evidence the pass does not depend on stopping at write 300. It was not tested beyond 1000 writes.

Internal consistency: three sweep cells repeat gate cells on the first ten seeds (10⁴ pairs, gain error
1e-3, σ=0) and reproduce their per-seed values exactly.

### Post-hoc measurements (exploratory, pilot seeds 0–9, made after the gate; no verdict reads them)

Artifact `averager_mismatch_parity3.json`; reproduce with `python averager_mismatch.py --nproc 6`.

**Size of the contrast against what each phase integrates** (clean reads; medians over edges and seeds;
"trained" is after 300 clean writes at that `β`). `S` is the per-edge co-content summed over patterns, the
quantity the integrator accumulates in each phase. "Leak ratio" is `1e-3 · |S_nudged|` divided by
`|S_nudged − S_free|`: the term a 0.1% gain error adds, relative to the contrast the rule needs.

| `β` | edge class | state | `S_nudged` (magnitude) | contrast (magnitude) | leak ratio (median) | edges with ratio > 1 |
|---|---|---|---|---|---|---|
| 10 | input→hidden | init | 9.27 | 0.0082 | 1.1 | 65% |
| 10 | input→hidden | trained | 8.97 | 0.0019 | 4.3 | 83% |
| 10 | ground→hidden | init | 1.49 | 0.025 | 0.06 | 0% |
| 10 | ground→hidden | trained | 2.60 | 0.0049 | 1.2 | 50% |
| 10 | hidden→output | init | 0.022 | 0.021 | 0.001 | 0% |
| 10 | hidden→output | trained | 0.20 | 0.094 | 0.002 | 0% |
| 20 | input→hidden | init | 9.26 | 0.017 | 0.55 | 6% |
| 20 | input→hidden | trained | 9.02 | 0.0030 | 3.0 | 68% |
| 3 | input→hidden | init | 9.27 | 0.0025 | 3.8 | 100% |
| 3 | input→hidden | trained | 9.05 | 0.00063 | 13 | 94% |

**Voltage scale of the same contrast** (`β=10`, clean reads, medians over patterns, edges and seeds). The
nudge moves a hidden node by 6.4 mV at init and 3.7 mV after training. An input synapse has 1.26 V across
it at init and 1.25 V after training. Per pattern, then, the nudge changes the voltage across an input
synapse by about 0.5% at init and 0.3% after training.

**A symmetry of the task.** The 8 input patterns are closed under negation, parity-3 labels flip sign with
the pattern, and the network is odd. Checked directly on 10 seeds, at init and after training, for `β` of
3, 10 and 20: the free and nudged node voltages of pattern `−x` are the negatives of those of `x`
(maximum deviation exactly 0). So any per-edge quantity that
is odd in the voltages sums to exactly zero over the pattern set, and only even quantities, such as the
co-content, survive the sum.

**Averager gain error × nudge strength** (the candidate's rule, read budget and final-state scoring; only
`β` and the gain error change). SNR (seeds ≥ 3, of 10).

| `β` | gain error 0 | 3e-4 | 1e-3 | 3e-3 |
|---|---|---|---|---|
| 10 | 5.88 (10) | 4.96 (10) | 2.20 (3) | 0.19 (0) |
| 20 | 5.68 (10) | 5.09 (10) | 3.49 (6) | 1.12 (0) |

---

## Interpretation

**1. What passed, and what it took.** With an ideal averager the rule learns at `σ_fg`: 19 of 20 unseen
seeds, as well as it learns with clean reads (5.70 against 5.37; the paired difference is 0.33 ± 0.50, not
distinguishable from zero). Both changes were needed. A strong nudge without averaging fails (100 and 300
pairs per write read 0.00). Averaging without a strong nudge fails (`β=0.1` at the full 3×10⁶-pair budget:
0 of 20, which repeats Phase 1's foreclosure pair by pair rather than through an effective-noise proxy).
The thresholded variant fails as the pilots said it would, and puts 50 times as many pulses on its
busiest cell.

**2. One number summarizes the read-noise requirement.** Three sweeps agree if averaging is read as
reducing the noise per write to `σ/√K`:

| route to the same per-write noise | passes at | fails at |
|---|---|---|
| pairs per write at σ=0.01 | 3.2e-4 (K=10³, marginal: 8/10) | 5.8e-4 (K=300) |
| read noise at K=10⁴ | 2.0e-4 (σ=0.02) | 5.0e-4 (σ=0.05) |
| leak, window ≈ 2/leak pairs | 2.2e-4 (leak 1e-3) | 7.1e-4 (leak 1e-2) |

So at `β=10` the rule needs per-write read noise below roughly **3–5 × 10⁻⁴ of the conductance span**. At
`β=0.1` it failed at 1e-5 (2026-12-16 findings). The strong nudge bought well over an order of magnitude;
averaging 10³–10⁴ pairs supplies the rest at `σ_fg`. The agreement of the pair-by-pair simulation with the
vendored effective-noise path (5.70 against 5.78; 0 at K=100 in both) says Phase 1's proxy for averaging
was sound. Its negative result came from the weak nudge.

**3. What failed, and why.** The pass does not survive a 0.1% gain error between the two phases of the
averager (2.50, 7 of 20). The tolerance sits between 1e-4 (10/10) and 1e-3 (3/10) in the gate's sweep;
the post-hoc grid narrows it to between 3e-4 (10/10) and 1e-3 (3/10) on the pilot seeds. The post-hoc
measurement gives the mechanism. On the input→hidden edges each phase integrates a co-content of about 9, because
those edges carry the drive voltage whether or not there is anything to learn. The contrast the rule needs
is about 0.008 at init and 0.002 once trained: **one part in a thousand of what is integrated, falling to
one part in five thousand**. Two factors multiply to give that: the nudge changes the voltage
across an input synapse by only 0.3–0.5% per pattern, and the per-pattern contributions then mostly cancel
when summed over the 8 patterns. A 0.1% gain error therefore adds a term as large as the signal at init
and four times larger after training, with a fixed sign per edge. Those edges are then written by the sign of their gain
error, not by the gradient. They are 48 of the 80 weights.

This is a bias, not noise, so more averaging cannot remove it. A stronger nudge helps only in proportion,
and `β` is capped near 20–30 by overshoot (pilots). The post-hoc grid agrees: at `β=20` a 0.1% error reads
3.49 (6/10) against 2.20 (3/10) at `β=10`, which is better and still short of the 75% seed bar. The same arithmetic applies to any fixed per-edge
offset in the integrator.

**4. Who computes the update?** Each edge does, from its own terminal voltages in two phases, through its
own integrator and comparator, followed by a physical pulse. No gradient is computed off the array. What
remains outside is the pattern and phase clock, the nudge at the output node (which carries the target),
the program-verify write controller the nominal device assumes, and the stop. None of them computes a
gradient. But the per-edge integrator is hardware a bare floating-gate crossbar does not have, and this
gate says it must hold its two phases matched to a few parts in 10⁴. Under the pre-registered
definition that is an idealized pass, not in-fabric learning.

**5. Cost, for scale.** One run is 3×10⁶ read pairs, or 4.8×10⁷ network relaxations, for 300 writes.
Phase 1's buildable rule (CPU gradient) uses 300 single reads. The in-fabric rule pays roughly 10⁴ times
the reads to replace the off-array gradient, and still needs the ideal averager. The two SNRs (5.70 here,
10.92 there) are not comparable digit for digit: this gate scores the final state, Phase 1 the best
checkpoint.

**6. Caveats.**
- **The guard is weaker than I intended.** It cleared its frozen threshold on the mean (4.19), but only
  14 of 20 seeds reach SNR 3, below the 75% bar the candidate had to clear. 300 writes is short for the
  `β=0.1` rule (pilot: 15.5, 10/10 at 1000 writes). The harness is not in doubt (pin tests, cross-check,
  exact repeats), but a future gate should give the guard a seed floor or a longer run.
- **0.1% is my choice of "realistic".** It was fixed before any mismatch run, as the effective error after
  any cancellation. A circuit that puts both phases through one gain path, or chops with a residual of
  3e-4 or less, would pass these sweeps. The model cannot say whether such a circuit exists per synapse: its own
  chopping cancels exactly by construction, which is why no gate swept it.
- **Sweeps are 10 seeds, one knob at a time.** `β=20` reading higher than `β=10` (6.30 against 5.60) is
  within seed spread; on the pilot seeds the order reverses (5.68 against 5.88).
- **The write model is the Phase-1 single cell, not the Phase-1c differential pair.** Every number here is
  for bidirectional pulses on one cell per weight. On the injection-only pair the write side differs (cells
  start at the bottom of range, the step decays with pulse count, pair mismatch is unmodeled), so neither
  the pass nor the matching tolerance carries over without a re-run.
- **Provisional device parameters** (literature values, `params_confirmed=False`); **parity-3, one
  topology**; independent free/nudged reads (the hard case); one evaluation noise stream shared by seeds.
- **The held-out seeds are now used.** Any further gate needs new ones.

---

## Verdict

Recorded, not asserted: **`PASS` at tier 1, `idealized_pass_only`. `in_fabric_achieved = False`.**

- The read-noise foreclosure of the in-fabric rule (Phases 0 and 1) is **lifted in principle**: it was a
  property of the weak nudge and single reads, not of the rule.
- It is **replaced by a matching requirement** on a per-synapse integrator (3e-4 passes, 1e-3 fails), which
  the pre-registered realistic tier (1e-3) does not meet.
- Project hard rule 2 is unaffected: nothing here moves the gradient off the array, and nothing here earns
  an in-fabric learning claim.

## What this licenses next

1. **No change to the access position.** Phase 1b's reading stands: the OTC2902K is a characterization
   instrument and an inference-grade host, and the in-fabric path is a custom cell. This gate adds one
   requirement to that cell: a per-synapse two-phase integrator matched to a few parts in 10⁴.
2. **Re-run on the differential pair.** Phase 1c recorded the two-read rule at SNR 0 for every K up to 10⁴
   on the pair, at `β=0.1`. This gate shows a weak nudge alone produces that reading on the single cell.
   Whether the strong-nudge, averaged rule learns on the pair is untested. It is the cheapest next check,
   and it needs the pair write model wired into `accumulate_fire.py` and its own pre-registration on fresh
   seeds.
3. **The open question is now a circuit question**, and this simulator cannot answer it: can a per-synapse
   two-phase integrator present an effective phase mismatch of about 3e-4 or less, for example by using one
   gain path for both phases or by chopping? An answer needs a residual figure from circuit literature or SPICE. With
   that number, the existing `gain_mismatch` sweep already says pass or fail.
4. **A rule that does not subtract two large numbers** might sidestep the requirement: one that measures
   the small change in each synapse's voltage directly and integrates that. None has been piloted, and
   **parity-3 with ±1 inputs is the wrong task to pilot it on.** By the symmetry recorded above, a fixed
   offset in such a measurement would cancel exactly over the pattern set, so the rule would look immune
   to its main non-ideality for a reason that does not transfer to other tasks. A fair test needs a task
   without that symmetry, pilots on seeds 0–9, and a new pre-registered gate on fresh seeds.
5. **Stopping here is also a clean result.** "In-fabric contrastive learning on this array needs
   per-synapse phase matching of a few parts in 10⁴" is a reusable transfer lesson for the commons.
