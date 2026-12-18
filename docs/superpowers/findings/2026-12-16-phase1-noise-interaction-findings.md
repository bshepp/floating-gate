# Findings — Phase 1 follow-up: why the in-fabric rule forecloses (read noise × unequal write pulses)

**Date:** 2026-12-16
**Scope:** A **post-hoc diagnostic** of the Phase-1 elevated verdict. It asks *why* the fully-co-located
two-read rule reads SNR 0 at the FG nominal. It is Observed-only: it was designed after the Phase-1
result, gates nothing, and no frozen verdict reads it. It exists because the 2026-06-25 findings
attributed the foreclosure to the write side without a zero-read-noise control.
**Artifact:** `noise_interaction_parity3.json`. Reproduce with `python noise_interaction.py`
(H=8, β=0.1, sign pulse, 300 epochs, 10 seeds; FG nominal from `fg_params.py`).
**Rule / audit:** the coupled two-read rule throughout, `(physical, physical)`, `is_physical=True`. The
only 08-authored physics is a shared-noise draw; with no shared noise the trainer reproduces `02`'s
vendored rule bit-for-bit (`tests/test_noise_interaction.py`).
**Term:** an **unequal write** is one whose up and down steps differ at a given `G`. Either `asym≠1` or
`ν>0` causes it: at `asym=1, ν=2` the two steps match only at `G=0.5`.

---

## Observed

### Independent reads: read noise × write variant

SNR (seeds with SNR ≥ 3, of 10). "Write variant" overrides only `nonlin`/`asym`; 8-bit quantization and
write noise are kept.

| write variant | σ=0 | σ=1e-4 | σ=1e-3 | σ=1e-2 (`σ_fg`) |
|---|---|---|---|---|
| nominal (ν=2, asym=0.3) | **6.57** (10) | 0.00 (0) | 0.00 (0) | 0.00 (0) |
| symmetric (ν=2, asym=1) | **16.78** (10) | 0.00 (0) | 0.00 (0) | 0.00 (0) |
| linear (ν=0, asym=0.3) | **25.04** (10) | 2.02 (1) | 0.00 (0) | 0.00 (0) |
| linear + symmetric (ν=0, asym=1) | **9.17** (8) | **8.62** (10) | 0.33 (0) | 0.00 (0) |

### Where the weights end up

Mean and spread of the final normalized conductances `G ∈ [0,1]` at σ=1e-2, against the value at which a
random-sign pulse train has zero mean drift, `(1−G)^ν = asym·G^ν`, i.e. `G* = 1/(1 + asym^(1/ν))`:

| write variant | predicted `G*` | final mean | final spread (σ=1e-2) | spread at σ=0 |
|---|---|---|---|---|
| nominal | 0.646 | 0.646 | 0.028 | 0.339 |
| symmetric | 0.500 | 0.499 | 0.041 | 0.326 |
| linear | drifts to the upper bound | 0.984 | 0.022 | 0.444 |
| linear + symmetric | no drift | 0.512 | 0.294 | 0.316 |

### Shared reads: noise common to the free and nudged reads

"Unshared" is the fraction of read-noise variance that differs between the two reads.

| write variant | σ | unshared | SNR | seeds ≥ 3 |
|---|---|---|---|---|
| nominal | 1e-3 | 0 | 6.56 | 10 |
| nominal | **1e-2** | **0** | **12.87** | **10** |
| nominal | 5e-2 | 0 | 6.89 | 10 |
| nominal | 1e-2 | 1e-6 | 0.00 | 0 |
| nominal | 1e-2 | 1e-4 | 0.00 | 0 |
| nominal | 1e-2 | 1e-2 | 0.00 | 0 |
| linear + symmetric | 1e-2 | 1e-4 | **9.05** | 10 |
| linear + symmetric | 1e-2 | 1e-2 | 1.54 | 1 |

---

## Interpretation

**1. Read noise forecloses the rule at `σ_fg`; unequal pulses set how far the noise must fall before it
recovers.** At `σ_fg=1e-2` with single independent reads the rule reads 0 on all four write variants, so
read noise is sufficient there by itself. The write side alone is not: with clean reads every variant
passes. Between the two there is an interaction. At σ=1e-4 (K=10⁴ averaged reads) the rule passes on a
linear, symmetric write (8.62) and reads 0 on the nominal one. So the Phase-1 K=10⁴ foreclosure is the
combination, and neither factor alone produces it.

**2. The interaction's mechanism is drift to the device's symmetry point.** The rule writes a fixed-size pulse from the
sign of a small contrast. Read noise randomizes that sign; on a device whose up and down pulses differ,
a random-sign pulse train has a net drift toward `G*`. The drift erases the weights faster than the
weakened signal can write them. The predicted `G*` matches the observed final mean to three decimals at
the nominal. This is a known failure of sign/stochastic updates on asymmetric resistive devices (Gokmen &
Haensch 2020, *Front. Neurosci.* 14:103, doi:10.3389/fnins.2020.00103).

**3. Removing the drift helps but is not enough.** A linear, symmetric write raises the tolerated
independent read noise from below 1e-5 (the `transfer_sweep` control) to between 1e-4 and 1e-3. That is
still 10–100× short of `σ_fg=1e-2`. The rest has to come from read averaging (K=10⁴ gives 1e-4) or from
noise the two reads share.

**4. What hurts is the read-noise *difference*, not its level.** Fully shared noise at `σ_fg`, and even at
5×`σ_fg`, leaves the in-fabric rule passing on the nominal device. This is the first point in `08` where
the `(physical, physical)` rule passes at `σ_fg`, and it is **an idealization, not a rescue**: the nominal
device fails with one part in 10⁶ of the variance unshared, so the two reads would have to match
essentially exactly. With a linear, symmetric write the requirement relaxes to between 1e-4 and 1e-2.

**5. "Who computes the update?"** The array, in every row here. No row establishes a realizable in-fabric
learner: each passing row needs clean reads, 10⁴-fold averaging, or near-perfect noise sharing.

**Caveats.**
1. **Post-hoc.** Not pre-registered. Treat it as a diagnosis that shapes the next gate, not as a verdict.
2. **Shared noise is a modeling assumption.** Slow (1/f-type) conductance noise is partly common to two
   closely spaced reads; thermal and shot noise are not. The shared fraction of a real FG is unknown.
3. **One linear + symmetric seed reads 0 and one 2.9 at σ=0** while all ten pass at σ=1e-4. A little
   noise helps that variant (dither); the σ=0 mean is not a ceiling.
4. parity-3, β=0.1, sign pulse, `02`'s task and topology only. `02` Stage 5.x found larger β and
   magnitude pulses tolerate up to ~10× more noise on its default device; neither was tried here.

---

## What this licenses next

A single change does not clear `σ_fg`. The next gate should pre-register a *pair* of changes:
- **a write that does not drift under random signs**: either a linear, symmetric effective write
  (closed-loop programming or pulse co-design), or an auxiliary accumulator array that tolerates
  asymmetry (Gokmen & Haensch's scheme). Either must be audited for who computes the update;
- **a read scheme with ≤ 1e-4 of the noise variance unshared**, or an equivalent averaging budget.

Device question for any characterization run: **how much of the read noise is common to two reads taken one
free/nudged interval apart?** A single-read `σ_fg` measurement does not answer it.
