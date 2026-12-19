"""Accumulate-and-fire: an in-fabric variant of 02's two-read coupled rule for noisy reads.

The vendored rule writes one fixed-size pulse per read pair, from the sign of a single noisy contrast.
Here each edge keeps a local running sum of its own contrast over many read pairs and writes a pulse only
when the sum crosses a threshold; the sum then restarts. The quantity summed is the one the vendored rule
already uses, the per-edge co-content difference of the nudged and free relaxations, so no gradient is
computed off the array. What is added per edge is one analog integrator and one comparator.

With theta=0 and chunk=1 this IS the vendored sign rule (tests/test_accumulate_fire.py).
08-authored; composes vendor_02 primitives and the batched solver."""
import numpy as np

from audit import Audit, PHYSICAL
from batched import FullDiffNet
from coupled import _SIGMA
from manhattan import evaluate_separation, init_conductances
from memristor import apply_drift, apply_pulse
from task import separation, verdict as task_verdict
from transfer_sweep import _build

A_READ, V_DRIVE, TARGET = 0.4, 1.5, 0.3       # 02's task constants, as used by every 08 gate
_SUB = 64                                     # solver sub-batch (speed only; results do not depend on it)


def make_net(H=8):
    topo, X, y, _, _, _ = _build(H, A_READ)
    return FullDiffNet(topo, X, y, a=A_READ, V_drive=V_DRIVE)


def rule_audit():
    """Gradient source: each edge's own two-phase contrast, integrated at the edge. Write: a physical pulse."""
    a = Audit()
    a.record(PHYSICAL, PHYSICAL)
    return a


def _noisy_pairs(g, sigma, common, cfg, rng, B):
    """B (free, nudged) read pairs of g, as noise_interaction._noisy_pair but batched."""
    if sigma <= 0:
        G = np.broadcast_to(g, (B, g.size))
        return G, G
    span = cfg.g_max - cfg.g_min
    n1, n2 = rng.normal(size=(B, g.size)), rng.normal(size=(B, g.size))
    if common > 0:
        shared = np.sqrt(common) * rng.normal(size=(B, g.size))
        n1 = shared + np.sqrt(1.0 - common) * n1
        n2 = shared + np.sqrt(1.0 - common) * n2
    return (np.clip(g + sigma * span * n1, cfg.g_min, cfg.g_max),
            np.clip(g + sigma * span * n2, cfg.g_min, cfg.g_max))


def train_accumulate_fire(net, cfg, *, seed, beta, theta, chunk, n_chunks, train_sigma, common=0.0,
                          leak=0.0, gain_mismatch=0.0, chop=False, target=TARGET, record_every=0):
    """Train with the accumulate-and-fire rule.

    Each of `n_chunks` checks runs `chunk` read pairs, adds every edge's contrast to that edge's
    accumulator, then pulses the edges whose |accumulator| >= theta (potentiate if positive) and zeroes
    those accumulators. Read budget = chunk * n_chunks pairs.

    Accumulator non-idealities (both 0 = ideal):
      leak           fraction of the stored sum lost per read pair (applied pair by pair, so a pair read
                     j pairs before the check counts with weight (1 - leak)**j).
      gain_mismatch  std of a fixed per-edge gain error between the two phases: the edge integrates
                     (1 + e)*S_nudged - S_free, so a share e of the large common term leaks into the sum.
      chop           swap which phase gets the (1 + e) gain on alternate read pairs. This is IDEAL chopping:
                     the leaked term cancels exactly, leaving only a harmless gain (1 + e/2). It shows
                     why chopping helps; it cannot say how well real chopping works, so no gate sweeps it.
                     Read `gain_mismatch` as the effective error left after any such cancellation.
    """
    topo = net.topo
    rng = np.random.default_rng(seed)
    g = init_conductances(topo, rng, cfg)
    g_init = g.copy()
    acc = np.zeros(topo.n_params)
    pulses = np.zeros(topo.n_params, int)
    # separate stream so mismatch=0 leaves the main stream identical to the vendored rule's
    gain_err = gain_mismatch * np.random.default_rng([seed, 7]).normal(size=topo.n_params)
    keep = (1.0 - leak) ** chunk
    curve = []
    for k in range(1, n_chunks + 1):
        Gf, Gn = _noisy_pairs(g, train_sigma, common, cfg, rng, chunk)
        V0 = net.free(g) if chunk > 1 else None               # Newton warm start only
        dS = np.zeros(topo.n_params)
        for i in range(0, chunk, _SUB):
            Sf, Sn = net.cocontents(Gf[i:i + _SUB], Gn[i:i + _SUB], beta=beta, target=target, V0=V0)
            j = np.arange(i, i + len(Sf))
            d = (1.0 + gain_err) * Sn - Sf
            if chop:
                d = np.where((j % 2 == 1)[:, None], Sn - (1.0 + gain_err) * Sf, d)
            if leak > 0:
                d = d * ((1.0 - leak) ** (chunk - 1 - j))[:, None]
            dS += np.sum(d, axis=0)
        acc = keep * acc + _SIGMA * dS / beta
        fire = np.abs(acc) >= theta
        pot, dep = fire & (acc > 0), fire & (acc < 0)
        g_new = g.copy()
        if np.any(pot):
            g_new[pot] = apply_pulse(g[pot], +1, cfg, rng)
        if np.any(dep):
            g_new[dep] = apply_pulse(g[dep], -1, cfg, rng)
        pulses += pot | dep
        acc[fire] = 0.0
        g = apply_drift(g_new, cfg)
        np.clip(g, cfg.g_min, cfg.g_max, out=g)
        if record_every and k % record_every == 0:
            V = net.free(g)[0]
            outp, outn = topo.readout
            curve.append((k * chunk, float(separation(V[:, outp] - V[:, outn], net.y))))
    return {"g_final": g, "g_init": g_init, "acc_final": acc, "n_cycles": int(chunk * n_chunks),
            "n_pulses": int(pulses.sum()), "max_pulses_per_cell": int(pulses.max()), "curve": curve,
            "gain_err": gain_err}


def snr_of(net, cfg, g, eval_seed=12345):
    """SNR of a conductance vector under 02's evaluation (64 noisy reads at cfg.sigma_read)."""
    topo, X, y, phi, dphi, _ = _build(8, A_READ)
    sep, floor = evaluate_separation(topo, g, X, y, phi, dphi, V_DRIVE, cfg, np.random.default_rng(eval_seed))
    return float(task_verdict(sep, floor)["snr"])
