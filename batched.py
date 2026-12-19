"""Batched two-phase relaxation of 02's differential crossbar: many conductance vectors at once.

08-authored for SPEED ONLY. The vendored solver takes one conductance vector per call; simulating a rule
that reads the array thousands of times per write needs thousands of noisy conductance draws per step.
Same equations as vendor_02 (solver.solve_batched, coupled.solve_inject, coupled.coupled_update): Newton
on the Kirchhoff residual with the dynamic-Laplacian Jacobian. tests/test_batched.py pins it to the
vendored results; nothing here is used by the frozen Phase-0/Phase-1 gates."""
import numpy as np

from coupled import _SIGMA

try:                                        # optional: compiled inner loops for FullDiffNet
    from numba import njit
    HAVE_NUMBA = True
except ImportError:                         # pragma: no cover - numpy fallback is tested via use_numba=False
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        return lambda f: f


@njit(cache=True)
def _arrow_newton(W1, b1, w2, gl, Vin, a, inject, Vh, Vo, linear_start, tol, max_iter):
    """FullDiffNet._relax for every (sample, pattern, subnet) system, each iterated to its own
    convergence. Vh (B,P,2,H) and Vo (B,P,2) are updated in place. Returns the worst final residual, or
    -1.0 if any system failed to converge."""
    B, P, H = Vh.shape[0], Vh.shape[1], Vh.shape[3]
    rh, D, g2 = np.empty(H), np.empty(H), np.empty(H)
    worst = 0.0
    for b in range(B):
        for p in range(P):
            for s in range(2):
                vo = Vo[b, p, s]
                lin = linear_start
                it = 0
                while True:
                    al = 0.0 if lin else a * vo * vo
                    ro = -gl[s] * (1.0 + al) * vo + inject[b, p, s]
                    den = gl[s] * (1.0 + 3.0 * al)
                    rmax = 0.0
                    for h in range(H):
                        vh = Vh[b, p, s, h]
                        r = 0.0
                        d = 0.0
                        for i in range(3):
                            u = Vin[p, i] - vh
                            au = 0.0 if lin else a * u * u
                            r += W1[b, s, h, i] * (1.0 + au) * u
                            d += W1[b, s, h, i] * (1.0 + 3.0 * au)
                        ab = 0.0 if lin else a * vh * vh
                        r -= b1[b, s, h] * (1.0 + ab) * vh
                        d += b1[b, s, h] * (1.0 + 3.0 * ab)
                        u2 = vh - vo
                        a2 = 0.0 if lin else a * u2 * u2
                        i2 = w2[b, s, h] * (1.0 + a2) * u2
                        gg = w2[b, s, h] * (1.0 + 3.0 * a2)
                        r -= i2
                        d += gg
                        ro += i2
                        rh[h], D[h], g2[h] = r, d, gg
                        if abs(r) > rmax:
                            rmax = abs(r)
                    if abs(ro) > rmax:
                        rmax = abs(ro)
                    if not lin:
                        if rmax < tol:
                            break
                        if it >= max_iter:
                            return -1.0
                    num = 0.0
                    for h in range(H):
                        num += g2[h] * rh[h] / D[h]
                        den += g2[h] - g2[h] * g2[h] / D[h]
                    dvo = (ro + num) / den
                    for h in range(H):
                        Vh[b, p, s, h] += (rh[h] + g2[h] * dvo) / D[h]
                    vo += dvo
                    if lin:
                        lin = False
                    else:
                        it += 1
                Vo[b, p, s] = vo
                if rmax > worst:
                    worst = rmax
    return worst


@njit(cache=True)
def _arrow_cocontent(Vin, Vh, Vo, a):
    """Per-edge co-content summed over patterns, (B, 10H), in build_full_diff's parameter order."""
    B, P, H = Vh.shape[0], Vh.shape[1], Vh.shape[3]
    S = np.zeros((B, 10 * H))
    for b in range(B):
        for p in range(P):
            for s in range(2):
                base = s * 5 * H
                vo = Vo[b, p, s]
                for h in range(H):
                    vh = Vh[b, p, s, h]
                    for i in range(3):
                        u = Vin[p, i] - vh
                        S[b, base + 3 * h + i] += 0.5 * u * u + 0.25 * a * u ** 4
                    S[b, base + 3 * H + h] += 0.5 * vh * vh + 0.25 * a * vh ** 4
                    u = vh - vo
                    S[b, base + 4 * H + h] += 0.5 * u * u + 0.25 * a * u ** 4
    return S


class BatchedNet:
    """A fixed topology + task + read nonlinearity phi(u) = 1 + a*u^2, relaxed for a batch of conductance
    vectors G of shape (B, n_params). Voltages come back as (B, P, n_nodes)."""

    def __init__(self, topo, X, y, *, a=0.4, V_drive=1.5):
        self.topo, self.a = topo, float(a)
        self.X, self.y = np.asarray(X, float), np.asarray(y, float)
        P, n = self.X.shape[0], topo.n_nodes
        edges = [(i, j, w, -1) for (i, j, w) in topo.const_edges]
        edges += [(i, j, 0.0, idx) for (i, j, idx) in topo.param_edges]
        self.ea = np.array([e[0] for e in edges])
        self.eb = np.array([e[1] for e in edges])
        self.w_const = np.array([e[2] for e in edges], float)
        pidx = np.array([e[3] for e in edges])
        self.is_param = pidx >= 0
        self.pidx = pidx[self.is_param]                       # param index of each param edge, in order
        self.fidx = np.array(sorted(int(i) for i in topo.floating))
        fpos = -np.ones(n, int)
        fpos[self.fidx] = np.arange(len(self.fidx))
        A = np.zeros((len(edges), n))                         # incidence: +1 at a, -1 at b
        A[np.arange(len(edges)), self.ea] = 1.0
        A[np.arange(len(edges)), self.eb] = -1.0
        self.Af = A[:, self.fidx]                             # (E, nf)
        self.absAf = np.abs(self.Af)
        ff = (fpos[self.ea] >= 0) & (fpos[self.eb] >= 0)      # edges joining two floating nodes
        self.ff_e = np.nonzero(ff)[0]
        self.ff_a, self.ff_b = fpos[self.ea[ff]], fpos[self.eb[ff]]
        self.V_fixed = np.zeros((P, n))                       # inputs driven, ground 0, floating 0
        self.V_fixed[:, 0:3] = self.X * float(V_drive)
        self.diag = np.arange(len(self.fidx))

    def _weights(self, G):
        G = np.atleast_2d(np.asarray(G, float))
        W = np.broadcast_to(self.w_const, (G.shape[0], len(self.w_const))).copy()
        W[:, self.is_param] = G[:, self.pidx]
        return W[:, None, :]                                  # (B, 1, E)

    def _jacobian(self, gd):
        J = np.zeros(gd.shape[:-1] + (len(self.fidx), len(self.fidx)))
        J[..., self.diag, self.diag] = gd @ self.absAf
        J[..., self.ff_a, self.ff_b] = -gd[..., self.ff_e]
        J[..., self.ff_b, self.ff_a] = -gd[..., self.ff_e]
        return J

    def _solve(self, W, inject=None, V0=None, max_iter=60, tol=1e-11):
        B = W.shape[0]
        V = np.broadcast_to(self.V_fixed, (B,) + self.V_fixed.shape).copy()
        rhs = 0.0 if inject is None else inject
        if V0 is None:                                        # warm start: one linear solve (phi == 1)
            Wb = np.broadcast_to(W, (B, V.shape[1], W.shape[-1]))
            R = ((V[..., self.ea] - V[..., self.eb]) * Wb) @ self.Af - rhs
            V[..., self.fidx] = np.linalg.solve(self._jacobian(Wb), (-R)[..., None])[..., 0]
        else:
            V[..., self.fidx] = V0[..., self.fidx]
        last = np.inf
        for _ in range(max_iter):
            u = V[..., self.ea] - V[..., self.eb]
            au2 = self.a * u * u
            R = (W * (1.0 + au2) * u) @ self.Af - rhs         # net current out of each floating node
            last = float(np.max(np.abs(R)))
            if last < tol:
                return V
            V[..., self.fidx] += np.linalg.solve(self._jacobian(W * (1.0 + 3.0 * au2)), (-R)[..., None])[..., 0]
        raise RuntimeError(f"batched solve did not converge in {max_iter} iters (max|residual|={last:.2e})")

    def free(self, G, V0=None):
        """Free-phase node voltages (inputs clamped, hidden + outputs floating)."""
        return self._solve(self._weights(G), V0=V0)

    def nudged(self, G, Vf, *, beta, target, V0=None):
        """Nudged phase: +beta*err at outp, -beta*err at outn, err = target*y - V_out_free."""
        outp, outn = self.topo.readout
        err = float(target) * self.y - (Vf[..., outp] - Vf[..., outn])          # (B, P)
        inject = np.zeros(Vf.shape[:-1] + (len(self.fidx),))
        inject[..., np.searchsorted(self.fidx, outp)] = beta * err
        inject[..., np.searchsorted(self.fidx, outn)] = -beta * err
        return self._solve(self._weights(G), inject=inject, V0=V0)

    def _cocontent(self, V):
        u = V[..., self.ea[self.is_param]] - V[..., self.eb[self.is_param]]
        return 0.5 * u * u + 0.25 * self.a * u ** 4

    def cocontents(self, G_free, G_nudge, *, beta, target, V0=None):
        """Per-edge co-content summed over patterns in each phase, (S_free, S_nudged), each (B, n_params).
        The free phase relaxes over G_free, the nudged phase over G_nudge (two reads), as in 02's
        coupled_step_noisy. `V0` (B-broadcast voltages) only warm-starts the Newton solves."""
        Vf = self.free(G_free, V0=V0)
        Vn = self.nudged(G_nudge, Vf, beta=beta, target=target, V0=Vf if V0 is not None else None)
        out = []
        for V in (Vf, Vn):
            S = np.sum(self._cocontent(V), axis=1)            # sum over patterns
            o = np.empty_like(S)
            o[:, self.pidx] = S
            out.append(o)
        return out[0], out[1]

    def contrast(self, G_free, G_nudge, *, beta, target, V0=None):
        """Per-edge coupled-learning update direction _SIGMA*(S_nudged - S_free)/beta, (B, n_params)."""
        Sf, Sn = self.cocontents(G_free, G_nudge, beta=beta, target=target, V0=V0)
        return _SIGMA * (Sn - Sf) / beta


class FullDiffNet:
    """Fast path for 02's `build_full_diff` topology, same interface and results as BatchedNet.

    That topology is two independent subnets; in each, a hidden node touches only the inputs, ground and
    its subnet's one output node. The Newton Jacobian is therefore an arrow matrix (diagonal + one dense
    row/column per subnet) and each step is solved in closed form by eliminating the hidden nodes.
    Arrays are shaped (B, P, 2 subnets, H hidden[, 3 inputs])."""

    def __init__(self, topo, X, y, *, a=0.4, V_drive=1.5, use_numba=None):
        self.use_numba = HAVE_NUMBA if use_numba is None else bool(use_numba)
        H = topo.n_params // 10
        outp, outn = 4 + H, 5 + 2 * H
        expect = []
        for s, (hid0, out, base) in enumerate(((4, outp, 0), (5 + H, outn, 5 * H))):
            for h in range(H):
                expect += [(i, hid0 + h, base + 3 * h + i) for i in range(3)]
                expect += [(3, hid0 + h, base + 3 * H + h), (hid0 + h, out, base + 4 * H + h)]
        if (topo.name != "full_diff" or list(topo.param_edges) != expect or tuple(topo.readout) != (outp, outn)
                or [e[:2] for e in topo.const_edges] != [(outp, 3), (outn, 3)]):
            raise ValueError("FullDiffNet needs crossbar.build_full_diff's exact layout; use BatchedNet")
        self.topo, self.a, self.H = topo, float(a), H
        self.X, self.y = np.asarray(X, float), np.asarray(y, float)
        self.Vin = (self.X * float(V_drive))[None, :, None, None, :]             # (1, P, 1, 1, 3)
        self.g_leak = np.array([e[2] for e in topo.const_edges], float)          # (2,)
        self.sign = np.array([1.0, -1.0])                                        # +beta*err at outp, - at outn
        self.Vin2 = np.ascontiguousarray(self.X * float(V_drive))                # (P, 3), for the compiled path

    def _split(self, G):
        G = np.atleast_2d(np.asarray(G, float))
        H = self.H
        Gs = G.reshape(G.shape[0], 1, 2, 5 * H)
        return Gs[..., :3 * H].reshape(G.shape[0], 1, 2, H, 3), Gs[..., 3 * H:4 * H], Gs[..., 4 * H:]

    def _relax(self, G, inject=0.0, start=None, max_iter=60, tol=1e-11):
        W1, b1, w2 = self._split(G)
        B, P, H, a, gl = W1.shape[0], self.X.shape[0], self.H, self.a, self.g_leak
        if start is None:
            Vh, Vo = np.zeros((B, P, 2, H)), np.zeros((B, P, 2))
        else:
            Vh, Vo = (np.broadcast_to(v, s).copy() for v, s in zip(start, ((B, P, 2, H), (B, P, 2))))
        if self.use_numba:
            inj = np.ascontiguousarray(np.broadcast_to(np.asarray(inject, float), (B, P, 2)))
            worst = _arrow_newton(np.ascontiguousarray(W1[:, 0]), np.ascontiguousarray(b1[:, 0]),
                                  np.ascontiguousarray(w2[:, 0]), gl, self.Vin2, a, inj, Vh, Vo,
                                  start is None, tol, max_iter)
            if worst < 0:
                raise RuntimeError(f"full-diff solve did not converge in {max_iter} iters")
            return Vh, Vo
        last = np.inf
        for it in range(max_iter + 1):
            u1, u2 = self.Vin - Vh[..., None], Vh - Vo[..., None]
            if start is None and it == 0:                     # warm start: one linear solve (phi == 1)
                f1 = fb = f2 = fl = d1 = db = d2 = dl = 1.0
            else:
                a1, ab, a2, al = a * u1 * u1, a * Vh * Vh, a * u2 * u2, a * Vo * Vo
                f1, fb, f2, fl = 1.0 + a1, 1.0 + ab, 1.0 + a2, 1.0 + al
                d1, db, d2, dl = 1.0 + 3.0 * a1, 1.0 + 3.0 * ab, 1.0 + 3.0 * a2, 1.0 + 3.0 * al
            I2 = w2 * f2 * u2
            rh = (W1 * f1 * u1).sum(-1) - b1 * fb * Vh - I2    # minus the net current out of each hidden node
            ro = I2.sum(-1) - gl * fl * Vo + inject            # ... and out of each output node
            if not (start is None and it == 0):
                last = float(max(np.max(np.abs(rh)), np.max(np.abs(ro))))
                if last < tol:
                    return Vh, Vo
            g2 = w2 * d2
            D = (W1 * d1).sum(-1) + b1 * db + g2
            dVo = (ro + (g2 * rh / D).sum(-1)) / (g2.sum(-1) + gl * dl - (g2 * g2 / D).sum(-1))
            Vh += (rh + g2 * dVo[..., None]) / D
            Vo += dVo
        raise RuntimeError(f"full-diff solve did not converge in {max_iter} iters (max|residual|={last:.2e})")

    def _nodes(self, Vh, Vo):
        H = self.H
        V = np.zeros(Vo.shape[:2] + (self.topo.n_nodes,))
        V[..., 0:3] = self.Vin[0, :, 0, 0, :]
        V[..., 4:4 + H], V[..., 4 + H] = Vh[:, :, 0], Vo[:, :, 0]
        V[..., 5 + H:5 + 2 * H], V[..., 5 + 2 * H] = Vh[:, :, 1], Vo[:, :, 1]
        return V

    def _state(self, V):
        if V is None:
            return None
        H = self.H
        V = np.asarray(V, float)
        V = V[None] if V.ndim == 2 else V
        return (np.stack([V[..., 4:4 + H], V[..., 5 + H:5 + 2 * H]], axis=2),
                np.stack([V[..., 4 + H], V[..., 5 + 2 * H]], axis=2))

    def _inject(self, Vo_free, beta, target):
        err = float(target) * self.y - (Vo_free[..., 0] - Vo_free[..., 1])       # (B, P)
        return beta * err[..., None] * self.sign

    def free(self, G, V0=None):
        return self._nodes(*self._relax(G, start=self._state(V0)))

    def nudged(self, G, Vf, *, beta, target, V0=None):
        inject = self._inject(self._state(Vf)[1], beta, target)
        return self._nodes(*self._relax(G, inject=inject, start=self._state(V0)))

    def _cocontent(self, Vh, Vo):
        if self.use_numba:
            return _arrow_cocontent(self.Vin2, Vh, Vo, self.a)
        s = lambda u: 0.5 * u * u + 0.25 * self.a * u ** 4
        S1 = s(self.Vin - Vh[..., None]).sum(1)                                  # (B, 2, H, 3), summed over P
        Sb, S2 = s(Vh).sum(1), s(Vh - Vo[..., None]).sum(1)                      # (B, 2, H)
        B = S1.shape[0]
        return np.concatenate([S1.reshape(B, 2, -1), Sb, S2], axis=2).reshape(B, -1)

    def cocontents(self, G_free, G_nudge, *, beta, target, V0=None):
        start = self._state(V0)
        Vh, Vo = self._relax(G_free, start=start)
        Vhn, Von = self._relax(G_nudge, inject=self._inject(Vo, beta, target),
                               start=(Vh, Vo) if start is not None else None)
        return self._cocontent(Vh, Vo), self._cocontent(Vhn, Von)

    def contrast(self, G_free, G_nudge, *, beta, target, V0=None):
        Sf, Sn = self.cocontents(G_free, G_nudge, beta=beta, target=target, V0=V0)
        return _SIGMA * (Sn - Sf) / beta
