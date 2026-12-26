#!/usr/bin/env python3
"""Exact verifier for IMPEDANCE_ARTIFACT_REJECTION_THEOREMS.md (no floats, no bare asserts)."""
import contextlib
import io
import multiprocessing
import os
import subprocess
import sys
import tempfile
import traceback
from fractions import Fraction as F
from itertools import combinations
from math import gcd, isqrt

import sympy as sp
from sympy.polys.matrices import DomainMatrix

HERE = os.path.dirname(os.path.abspath(__file__))
COUNT = {"EXACT": 0, "SYMPY": 0, "NEGCTL": 0}


def check(tag, cond, msg):
    if not cond:
        raise RuntimeError("FAILED [%s] %s" % (tag, msg))
    COUNT[tag] += 1
    print("[%s] %s" % (tag, msg))


def need(cond, msg):
    if not cond:
        raise RuntimeError("FAILED " + msg)


def dec(x, n=4):
    """Decimal rendering of a Fraction by integer rounding."""
    x = F(x)
    q = (abs(x.numerator) * 10 ** n * 2 + x.denominator) // (2 * x.denominator)
    s = str(q).rjust(n + 1, "0")
    return ("-" if x < 0 and q else "") + (s[:-n] + "." + s[-n:] if n else s)


def fsqrt(x, n=12):
    x = F(x)
    return F(isqrt(x.numerator * 10 ** (2 * n) // x.denominator), 10 ** n)


class G:
    """Gaussian rational."""
    __slots__ = ("re", "im")

    def __init__(self, re=0, im=0):
        self.re, self.im = F(re), F(im)

    @staticmethod
    def of(x):
        return x if isinstance(x, G) else G(x)

    def __add__(self, o):
        if isinstance(o, Dual):
            return NotImplemented
        o = G.of(o)
        return G(self.re + o.re, self.im + o.im)
    __radd__ = __add__

    def __neg__(self):
        return G(-self.re, -self.im)

    def __sub__(self, o):
        return self + (-G.of(o))

    def __rsub__(self, o):
        return G.of(o) + (-self)

    def __mul__(self, o):
        if isinstance(o, Dual):
            return NotImplemented
        o = G.of(o)
        return G(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    __rmul__ = __mul__

    def conj(self):
        return G(self.re, -self.im)

    def n2(self):
        return self.re ** 2 + self.im ** 2

    def __truediv__(self, o):
        if isinstance(o, Dual):
            return NotImplemented
        o = G.of(o)
        d = o.n2()
        t = self * o.conj()
        return G(t.re / d, t.im / d)

    def __rtruediv__(self, o):
        return G.of(o) / self

    def __eq__(self, o):
        o = G.of(o)
        return self.re == o.re and self.im == o.im

    def __hash__(self):
        return hash((self.re, self.im))


class Dual:
    """First-order dual number over G (exact derivatives)."""

    def __init__(self, v, e=0):
        self.v, self.e = G.of(v), G.of(e)

    @staticmethod
    def of(x):
        return x if isinstance(x, Dual) else Dual(x)

    def __add__(self, o):
        o = Dual.of(o)
        return Dual(self.v + o.v, self.e + o.e)
    __radd__ = __add__

    def __mul__(self, o):
        o = Dual.of(o)
        return Dual(self.v * o.v, self.v * o.e + self.e * o.v)
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Dual.of(o)
        return Dual(self.v / o.v, (self.e * o.v - self.v * o.e) / (o.v * o.v))

    def __rtruediv__(self, o):
        return Dual.of(o) / self


def inv(M):
    n = len(M)
    A = [[G.of(x) for x in r] + [G(int(i == j)) for j in range(n)] for i, r in enumerate(M)]
    for c in range(n):
        p = next((r for r in range(c, n) if A[r][c] != 0), None)
        need(p is not None, "singular matrix")
        A[c], A[p] = A[p], A[c]
        d = A[c][c]
        A[c] = [x / d for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                m = A[r][c]
                A[r] = [x - m * y for x, y in zip(A[r], A[c])]
    return [r[n:] for r in A]


def mat(A, B):
    return [[sum((A[i][k] * B[k][j] for k in range(len(B))), G(0)) for j in range(len(B[0]))]
            for i in range(len(A))]


def rank(rows):
    A = [[F(x) for x in r] for r in rows]
    rk = 0
    for c in range(len(A[0])):
        p = next((r for r in range(rk, len(A)) if A[r][c]), None)
        if p is None:
            continue
        A[rk], A[p] = A[p], A[rk]
        for r in range(rk + 1, len(A)):
            if A[r][c]:
                m = A[r][c] / A[rk][c]
                A[r] = [x - m * y for x, y in zip(A[r], A[rk])]
        rk += 1
    return rk


# ---------------------------------------------------------------- Pick matrices
def pick(w, Z, eps=0):
    K = len(w)
    P1 = [[G(-(Z[j].im + Z[k].im), Z[j].re - Z[k].re) * F(1, 1) / G(w[j] + w[k])
           for k in range(K)] for j in range(K)]
    P2 = [[(w[j] * Z[j] + w[k] * Z[k].conj()) / G(w[j] + w[k]) for k in range(K)] for j in range(K)]
    if eps:
        for j in range(K):
            P1[j][j] += eps * sum(F(2) / (w[j] + w[k]) for k in range(K))
            P2[j][j] += eps * K
    return P1, P2


def ldl(P):
    """Exact Hermitian PSD decision; (stage, pivots); stage 0 iff PSD."""
    A = [r[:] for r in P]
    n, piv = len(A), []
    for k in range(n):
        d = A[k][k]
        need(d.im == 0, "Hermitian diagonal")
        piv.append(d.re)
        if d.re < 0:
            return k + 1, piv
        if d.re == 0:
            if any(A[i][k] != 0 for i in range(k + 1, n)):
                return k + 1, piv
            continue
        for i in range(k + 1, n):
            m = A[i][k] / d
            if m != 0:  # active lower triangle only
                for j in range(k + 1, i + 1):
                    A[i][j] = A[i][j] - m * A[j][k].conj()
    return 0, piv


def accept(w, Z, eps=0):
    P1, P2 = pick(w, Z, eps)
    return ldl(P1)[0] == 0 and ldl(P2)[0] == 0


def det_cof(M):
    if not M:
        return G(1)
    if len(M) == 1:
        return M[0][0]
    t = G(0)
    for j, x in enumerate(M[0]):
        if x != 0:
            t = t + (x if j % 2 == 0 else -x) * det_cof([r[:j] + r[j + 1:] for r in M[1:]])
    return t


def psd_minors(P):
    n = len(P)
    for r in range(1, n + 1):
        for S in combinations(range(n), r):
            d = det_cof([[P[i][j] for j in S] for i in S])
            need(d.im == 0, "Hermitian minor real")
            if d.re < 0:
                return False
    return True


def sup_t(ok, bits=12, cap=64):
    """Largest t>=0 with ok(t), for a predicate true on an interval [0,T]; None if > cap."""
    if not ok(F(0)):
        return F(-1), F(0)
    hi = F(1, 1 << bits)
    if not ok(hi):
        return F(0), hi
    while ok(hi):
        hi *= 2
        if hi > cap:
            return None
    lo = hi / 2
    for _ in range(14):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if ok(m) else (lo, m)
    return lo, hi


class LCG:
    def __init__(self, s):
        self.s = s

    def r(self, a, b):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return a + (self.s >> 33) % (b - a + 1)


# ================================================================ 1. circuit
def part1():
    print("== PART 1: circuit equivalence, invariants, unidentifiability ==")
    Zm, Za, Zb, Z1, Z2, Z3, Z4, YL, YS, kap = sp.symbols("Zm Za Zb Zc1 Zc2 Zc3 Zc4 Y_L Y_S kappa")
    # nodes: T1 T2 T3 B1 B2 B3 B4, reference T4
    N = sp.zeros(7, 7)

    def br(i, j, y):
        for a in (i, j):
            if a >= 0:
                N[a, a] += y
        if i >= 0 and j >= 0:
            N[i, j] -= y
            N[j, i] -= y
    T1, T2, T3, B1, B2, B3, B4, REF = 0, 1, 2, 3, 4, 5, 6, -1
    for i, j, z in ((T1, B1, Z1), (T2, B2, Z2), (T3, B3, Z3), (REF, B4, Z4), (B1, B2, Za), (B2, B3, Zm), (B3, B4, Zb)):
        br(i, j, 1 / z)
    br(T1, REF, YS)
    br(T2, T3, YL)
    dM = DomainMatrix.from_Matrix(N).to_field()
    rhs = DomainMatrix.from_Matrix(sp.Matrix([1, 0, 0, 0, 0, 0, 0])).convert_to(dM.domain)
    v = dM.lu_solve(rhs).to_Matrix()
    Si, Sv = Z1 + Z4 + Za + Zb, Z2 + Z3
    A, B = 1 + YS * Si, 1 + YL * Sv
    Zapp = Zm / (A * B + Zm * (YL * A + YS * B))
    check("SYMPY", sp.cancel(sp.together(v[T2] - v[T3] - Zapp)) == 0,
          "T1 nodal elimination: Z_app = Zm/(A B + Zm(Y_L A + Y_S B)), A=1+Y_S*Sum_i, B=1+Y_L*Sum_v")
    e = sp.symbols("e")
    ser = sp.diff(Zapp.subs({YL: e * YL, YS: e * YS}) / Zm, e).subs(e, 0)
    check("SYMPY", sp.expand(ser + YS * Si + YL * Sv + Zm * (YL + YS)) == 0,
          "T1 error floor: Z_app/Zm - 1 = -(Y_S Sum_i + Y_L Sum_v + Zm(Y_L+Y_S)) + O(Y^2)")
    cm = sp.cancel(sp.together((v[T2] - v[T3] + kap * (v[T2] + v[T3]) / 2).subs({YL: 0, YS: 0})))
    check("SYMPY", sp.expand(cm - (Zm + kap * (Zb + Z4 + Zm / 2))) == 0,
          "T1 CMRR floor (Y=0): Z_app = Zm + (Zc4 + Zb + Zm/2)/CMRR, contact enters at zeroth order")
    print("  leakage |Z_app/Zm - 1|, Zm=50, Sum_i=Sum_v=1000 ohm, C_S=C_L=20 pF, Z_in=10 Mohm:")
    for f, w in (("10 kHz", 62832), ("100 kHz", 628319), ("1 MHz", 6283185), ("5 MHz", 31415927)):
        ys, yl = G(0, F(20 * w, 10 ** 12)), G(F(1, 10 ** 7), F(20 * w, 10 ** 12))
        a, b = 1 + ys * 1000, 1 + yl * 1000
        r = 1 / (a * b + 50 * (yl * a + ys * b))
        print("    f=%-8s |err|=%s %%   |Zm-only err (contacts=0)|=%s %%" % (
            f, dec(100 * fsqrt((r - 1).n2()), 3), dec(100 * fsqrt((1 / (1 + 50 * (yl + ys)) - 1).n2()), 3)))

    # -- ground-referred n-port theorem W_ij = t_i t_j K_ij
    rng = LCG(20261226)
    for trial in range(6):
        n, w = 4, F(rng.r(1, 9))
        Yb = [[G(0)] * n for _ in range(n)]
        for i in range(n):
            y = G(F(1, rng.r(20, 90)), w * F(1, rng.r(200, 900)))
            Yb[i][i] = Yb[i][i] + y
            for j in range(i):
                y = G(F(1, rng.r(5, 60)), w * F(1, rng.r(100, 900)))
                Yb[i][i] = Yb[i][i] + y
                Yb[j][j] = Yb[j][j] + y
                Yb[i][j] = Yb[i][j] - y
                Yb[j][i] = Yb[j][i] - y
        Zc = [G(rng.r(10, 500), -F(rng.r(1, 300)) / w) for _ in range(n)]
        y = [G(F(1, 10 ** 6), w * F(rng.r(1, 20), 10 ** 5)) for _ in range(n)]
        full = [[G(0)] * (2 * n) for _ in range(2 * n)]
        for i in range(n):
            g = 1 / Zc[i]
            full[i][i] = y[i] + g
            full[i][n + i] = full[n + i][i] = -g
            for j in range(n):
                full[n + i][n + j] = Yb[i][j] + (g if i == j else 0)
        W = [r[:n] for r in inv(full)[:n]]
        t = [1 / (1 + y[i] * Zc[i]) for i in range(n)]
        yh = [y[i] * t[i] for i in range(n)]
        K = inv([[Yb[i][j] + (yh[i] if i == j else 0) for j in range(n)] for i in range(n)])
        for i in range(n):
            for j in range(n):
                need(W[i][j] == t[i] * t[j] * K[i][j] + (Zc[i] * t[i] if i == j else 0), "W=tKt")
        g = [G(rng.r(5, 15), rng.r(-3, 3)) for _ in range(n)]
        h = [G(rng.r(5, 15), rng.r(-3, 3)) for _ in range(n)]
        M = [[g[i] * h[j] * W[i][j] for j in range(n)] for i in range(n)]
        need(M[0][1] * M[2][3] / (M[0][3] * M[2][1]) == K[0][1] * K[2][3] / (K[0][3] * K[1][2]), "chi1")
        need(M[0][2] * M[1][3] / (M[0][3] * M[1][2]) == K[0][2] * K[1][3] / (K[0][3] * K[1][2]), "chi2")
        need(M[0][1] * M[2][3] / (M[0][2] * M[1][3]) != K[0][1] * K[2][3] / (K[0][2] * K[1][3]), "unbalanced ratio keeps gains")
        need(M[0][1] * M[1][2] * M[2][0] == M[1][0] * M[2][1] * M[0][2], "cyclic")
        need(M[0][1] != M[1][0], "pair reciprocity broken by gains")
        ZB, U = inv(Yb), inv(W)
        rec = inv([[U[i][j] - (y[i] if i == j else 0) for j in range(n)] for i in range(n)])
        for i in range(n):
            for j in range(n):
                need(rec[i][j] == ZB[i][j] + (Zc[i] if i == j else 0), "de-embedding")
        # complete single-frequency gauge: any other shunt y' also has an exact solution
        yp = [y[i] * F(1, 2) for i in range(n)]
        rec2 = inv([[U[i][j] - (yp[i] if i == j else 0) for j in range(n)] for i in range(n)])
        need(rec2[0][1] != ZB[0][1], "gauge twin differs")
        need(inv([[inv(rec2)[i][j] + (yp[i] if i == j else 0) for j in range(n)] for i in range(n)]) == W, "gauge twin")
        tr = lambda a, b, c, d: W[a][c] - W[a][d] - W[b][c] + W[b][d]
        need(tr(0, 1, 2, 3) + tr(1, 2, 0, 3) + tr(2, 0, 1, 3) == 0, "three-term identity")
    check("EXACT", True, "T2 W_ij = t_i t_j K_ij (i!=j), t=1/(1+y Zc), K=(Y_b+diag(y t))^-1: 6 random 8-node networks")
    check("EXACT", True, "T2 chi1=M12 M34/(M14 M32), chi2=M13 M24/(M14 M23) and cyclic reciprocity cancel all t_i, g_i, h_j identically")
    check("EXACT", True, "T2 known shunt => (W^-1 - Y)^-1 = Z_B + diag(Zc): off-diagonals contact-free exactly")
    check("EXACT", True, "T3 gauge: every wrong shunt y' reproduces the full n-port W exactly (any number of port swaps)")
    check("EXACT", True, "T2 Z12,34 + Z23,14 + Z31,24 = 0 for the loaded W too (blind to Zc and C_p)")
    yy, zz = sp.symbols("y z")
    yhs = yy / (1 + yy * zz)
    check("SYMPY", sp.simplify(sp.diff(yhs, zz) + yhs ** 2) == 0 and
          sp.simplify(sp.diff(sp.log(1 / (1 + yy * zz)), zz) + yhs) == 0,
          "T2 contact sensitivity: d ln t/dZc = -yhat (raw, 1st order) vs d yhat/dZc = -yhat^2 (cross-ratio, 2nd order)")
    for n in range(3, 8):
        E = [(i, j) for i in range(n) for j in range(n) if i != j]
        rd = rank([[int(k == i) for k in range(n)] + [int(k == j) for k in range(n)] for i, j in E])
        S = list(combinations(range(n), 2))
        rs = rank([[int(k in p) for k in range(n)] for p in S])
        need(rd == 2 * n - 1 and rs == n and len(S) - rs == n * (n - 3) // 2 and
             len(E) - rd == n * (n - 3) // 2 + (n - 1) * (n - 2) // 2, "invariant count")
    check("EXACT", True, "T2 completeness: exactly n(n-3)/2 signal cross-ratios + (n-1)(n-2)/2 reciprocity checks, n=3..7")
    check("NEGCTL", 3 * (3 - 3) // 2 == 0, "T2 obstruction: 3 ports + reference (tetrapolar) has ZERO contact/gain-free signal invariants; need 4 + reference")

    # -- parametric identifiability of the tetrapolar model
    def zapp(p, w):
        R0, Ri, tau, C, si, sv = p
        s = G(0, w)
        zm = (R0 + s * Ri * tau) / (1 + s * tau)
        a, b, y = 1 + s * C * si, 1 + s * C * sv, s * C
        return zm / (a * b + zm * (y * a + y * b))

    def zdrive(p, w):
        R0, Ri, tau, C, si, sv = p
        s = G(0, w)
        zm = (R0 + s * Ri * tau) / (1 + s * tau)
        b, y = 1 + s * C * sv, s * C
        H = si + zm * b / (b + y * zm)
        return H / (1 + y * H)
    base = [F(50), F(20), F(1), F(1, 1000), F(300), F(170)]
    ws = [F(1, 3), F(1), F(5, 2), F(7), F(20)]

    def jac(funs, K, known=()):
        rows = []
        for fn in funs:
            for w in ws[:K]:
                col = []
                for q in range(6):
                    if q in known:
                        continue
                    col.append(fn([Dual(x, int(i == q)) for i, x in enumerate(base)], w).e)
                rows.append([c.re for c in col])
                rows.append([c.im for c in col])
        return rank(rows)
    kelvin = [jac([zapp], K) for K in range(1, 6)]
    swap = lambda p, w: zapp(p[:4] + [p[5], p[4]], w)
    both = [jac([zapp, zdrive], K) for K in range(1, 6)]
    cal = [jac([zapp], K, (3,)) for K in range(1, 6)]
    print("  exact Jacobian rank, unknowns (R0,Rinf,tau,C_p,Sum_i,Sum_v), K=1..5 frequencies:")
    print("    Kelvin only %s | + reciprocal swap %s | + drive-port V/I %s | Kelvin, C_p calibrated (5 unknowns) %s"
          % (kelvin, [jac([zapp, swap], K) for K in range(1, 6)], both, cal))
    check("EXACT", kelvin == [2, 4, 5, 5, 5] and [jac([zapp, swap], K) for K in range(1, 6)] == kelvin,
          "T3 Kelvin config saturates at rank 5 < 6 for all K; the reciprocal source/sense swap adds rank 0")
    check("EXACT", both == [4, 6, 6, 6, 6] and cal == [2, 4, 5, 5, 5],
          "T3 minimum repair: drive-port reading + K>=2 (rank 6), or open-lead C_p calibration + K>=3 (rank 5 of 5)")
    s, R0, b, tau, C, si, sv = sp.symbols("s R0 b tau C sigma_i sigma_v", positive=True)
    zmS = (R0 + b * s) / (1 + tau * s)
    AA, BB = 1 + s * C * si, 1 + s * C * sv
    num, den = sp.fraction(sp.cancel(sp.together(zmS / (AA * BB + s * C * zmS * (AA + BB)))))
    p, q = C * (si + sv), C ** 2 * si * sv
    model = 1 + s * (tau + p + 2 * C * R0) + s ** 2 * (tau * p + q + 2 * C * b + C * R0 * p) + s ** 3 * (tau * q + C * b * p)
    check("SYMPY", sp.expand(den * (R0 + b * s) - num * model) == 0,
          "T3 Z_app(s) has exactly 5 coefficients (R0, Rinf*tau, d1, d2, d3) for 6 unknowns: 1-dim fibre at ALL frequencies")
    t1 = [F(6), F(2, 26), F(26), F(1), F(22), F(2)]
    t2 = [F(6), F(2, 4), F(4), F(2), F(11), F(6)]
    zs1 = [zapp(t1, F(k, 7)) for k in range(1, 40)]
    sub = lambda t: sp.cancel(model.subs({R0: 6, b: 2, tau: sp.Rational(t[2]), C: sp.Rational(t[3]), si: sp.Rational(t[4]), sv: sp.Rational(t[5])}))
    check("EXACT", zs1 == [zapp(t2, F(k, 7)) for k in range(1, 40)] and sp.expand(sub(t1) - sub(t2)) == 0,
          "T3 explicit all-positive twins: (tau,Rinf,C_p,Sum_i,Sum_v)=(26,1/13,1,22,2) and (4,1/2,2,11,6), R0=6, IDENTICAL Z_app(s)")
    check("EXACT", zdrive(t1, F(1)) != zdrive(t2, F(1)), "T3 the drive-port reading separates the twins")


# ================================================================ 2. realizability
def debye(Rinf, br, w):
    s = G(0, w)
    z = G(Rinf)
    for r, t in br:
        z = z + r / (1 + s * t)
    return z


def colecole_half(Rinf, dR, m):  # alpha=1/2, omega*tau = 2 m^2, (i w tau)^(1/2) = m(1+i)
    return Rinf + dR / (1 + G(m, m))


def randles_half(Rs, Rct, sg, C, m):  # Warburg sg/sqrt(s), s = 2 i m^2, double layer C
    zf = Rct + sg / G(m, m)
    return Rs + 1 / (1 / zf + G(0, 2 * m * m) * C)


def pr_interpolant(w, Z):
    """Constructive Theorem 4: PR interpolant of any data with Re Z_j > 0 (exact)."""
    K = len(w)
    for e in range(4, 40):
        ep, gap = F(1, 2 ** e), F(1, 2 ** e)
        g = [[(G(0, ep * w[k])) / G(w[j] ** 2 - w[k] ** 2, ep * w[k]) for j in range(K)] for k in range(K)]
        r = [x[0].re for x in mat(inv([[g[k][j].re for j in range(K)] for k in range(K)]), [[Z[k].re] for k in range(K)])]
        if any(x <= 0 for x in r):
            continue
        y = [Z[k].im - sum(r[j] * g[k][j].im for j in range(K)) for k in range(K)]
        p2 = [w[j] ** 2 * (1 + gap if y[j] >= 0 else 1 - gap) for j in range(K)]
        X = [[w[k] / (p2[j] - w[k] ** 2) for j in range(K)] for k in range(K)]
        u = [x[0].re for x in mat(inv(X), [[v] for v in y])]
        if any(x < 0 for x in u):
            continue
        val = [sum((r[j] * g[k][j] for j in range(K)), G(0)) + G(0, sum(u[j] * X[k][j] for j in range(K))) for k in range(K)]
        need(val == Z, "PR interpolation exact")
        return e, r, u
    raise RuntimeError("no PR interpolant found")


def part2():
    print("== PART 2: realizability certificates ==")
    R1, X1, R2, X2, w1, w2, t = sp.symbols("R1 X1 R2 X2 w1 w2 t", real=True)
    zj, zk = R1 + sp.I * X1, R2 - sp.I * X2
    sj, sk = sp.I * w1, -sp.I * w2
    k1 = -(zj - zk) / (sj - sk)
    k2 = (sj * zj - sk * zk) / (sj - sk)
    check("SYMPY", sp.simplify(k1 - (-(X1 + X2) + sp.I * (R1 - R2)) / (w1 + w2)) == 0 and
          sp.simplify(k2 - (w1 * R1 + w2 * R2 + sp.I * (w1 * X1 - w2 * X2)) / (w1 + w2)) == 0,
          "T5 Pick kernels on s=i*omega reduce to the implemented P1, P2")
    f = lambda s_: 1 / (s_ + t)
    check("SYMPY", sp.simplify(-(f(sj) - f(sk)) / (sj - sk) - f(sj) * f(sk)) == 0 and
          sp.simplify((sj * f(sj) - sk * f(sk)) / (sj - sk) - t * f(sj) * f(sk)) == 0,
          "T5 each relaxation atom 1/(s+t) contributes the PSD rank-one terms v v* and t v v*")
    # adversarial data with Re>0 are always PR-interpolable
    w = [F(1), F(2), F(5)]
    bad = [G(3, 40), G(90, -7), G(1, 60)]
    e, r, u = pr_interpolant(w, bad)
    check("EXACT", all(x > 0 for x in r) and all(x >= 0 for x in u),
          "T4 PR vacuity: wild data (3+40i, 90-7i, 1+60i) has an exact passive RLC interpolant (resonator width 2^-%d)" % e)
    check("NEGCTL", not accept(w, bad), "T4 the same data is rejected by the Stieltjes (RC) certificate")

    suites = []
    m6 = [F(1, 4), F(1, 2), F(1), F(2), F(4), F(8)]
    dw = [F(1), F(2), F(3), F(7), F(12), F(38)]
    suites.append(("1-Debye", dw, [debye(20, [(30, F(1, 5))], x) for x in dw]))
    suites.append(("3-branch Voigt", dw, [debye(20, [(30, F(1, 5)), (11, 1), (7, F(1, 30))], x) for x in dw]))
    suites.append(("7-branch Maxwell", dw, [debye(5, [(k + 2, F(1, k * k + 1)) for k in range(7)], x) for x in dw]))
    suites.append(("blocking C (1/sC)", dw, [debye(5, [(9, 1)], x) + 1 / G(0, F(x, 40)) for x in dw]))
    suites.append(("Cole-Cole a=1/2", [2 * m * m for m in m6], [colecole_half(20, 30, m) for m in m6]))
    suites.append(("Warburg-Randles", [2 * m * m for m in m6], [randles_half(12, 40, 25, F(1, 300), m) for m in m6]))
    suites.append(("R only", dw, [G(50)] * 6))
    for name, ww, Z in suites:
        P1, P2 = pick(ww, Z)
        s1, p1 = ldl(P1)
        s2, p2 = ldl(P2)
        need(s1 == 0 and s2 == 0, "passive suite " + name)
        need(psd_minors([r[:4] for r in P1[:4]]) and psd_minors([r[:4] for r in P2[:4]]), "principal minors " + name)
        print("    passive %-18s PSD: yes  rank(P1,P2)=(%d,%d)" % (name, sum(x > 0 for x in p1), sum(x > 0 for x in p2)))
    check("EXACT", True, "T5 all 7 valid passive families pass; Debye ranks equal the number of branches")
    rng = LCG(77)
    agree = rej = 0
    for _ in range(300):
        K = rng.r(2, 4)
        ww = [F(x) for x in [1, 3, 7, 25][:K]]
        Rinf, br = rng.r(0, 30), [(rng.r(1, 40), F(1, rng.r(1, 30))) for _ in range(rng.r(1, 5))]
        Z = [debye(Rinf, br, x) for x in ww]
        need(accept(ww, Z), "clean random network accepted")
        if rng.r(0, 1):
            j = rng.r(0, K - 1)
            Z[j] = Z[j] + G(F(rng.r(-90, 90), 30), F(rng.r(-90, 90), 30))
        for P in pick(ww, Z):
            a = ldl(P)[0] == 0
            need(a == psd_minors(P), "LDL vs all principal minors")
            agree += 1
            rej += not a
    check("EXACT", 50 < rej < agree - 50, "T5 300/300 random passive networks accepted; LDL* = all-principal-minors (cofactor) decision on %d matrices (%d non-PSD)" % (agree, rej))
    # rejection witness
    Z = [debye(20, [(30, F(1, 5)), (11, 1), (7, F(1, 30))], x) for x in dw]
    Z[2] = Z[2] * F(11, 10)
    P1, _ = pick(dw, Z)
    st, _ = ldl(P1)
    k = st - 1
    x = [v[0] for v in mat(inv([r[:k] for r in P1[:k]]), [[-P1[i][k]] for i in range(k)])] + [G(1)]
    val = sum((x[i].conj() * P1[i][j] * x[j] for i in range(st) for j in range(st)), G(0))
    check("NEGCTL", val.im == 0 and val.re < 0, "T5 +10%% spike: explicit dual witness x*P1x = %s < 0 (order-%d minor)" % (dec(val.re, 6), st))

    controls = [
        ("inductive hook L_s", [z + G(0, F(1, 2) * w_) for z, w_ in zip(suites[1][2], dw)]),
        ("active branch -14/(1+s)", [z - 14 / (1 + G(0, w_)) for z, w_ in zip(suites[1][2], dw)]),
        ("EMI at one line", [z + (G(3, 2) if j == 3 else 0) for j, z in enumerate(suites[1][2])]),
        ("motion spike +10%", [z * (F(11, 10) if j == 2 else 1) for j, z in enumerate(suites[1][2])]),
        ("swapped polarity", [-z for z in suites[1][2]]),
        ("conjugated phase", [z.conj() for z in suites[1][2]]),
        ("super-Debye a=3/2", None)]
    for name, Z in controls:
        ww = dw
        if Z is None:
            ww = [2 * m * m for m in m6]
            Z = [20 + 30 / (1 + G(0, 2 * m * m) * G(m, m)) for m in m6]
        need(not accept(ww, Z), "negative control " + name)
    need(accept(dw, [z - 8 / (1 + G(0, w_)) for z, w_ in zip(suites[1][2], dw)]), "masked active branch")
    check("NEGCTL", True, "T6 BLIND SPOT: active branch -8/(1+s) masked by a passive +11/(1+s) is accepted (net network is passive)")
    check("NEGCTL", True, "T5 all 7 artifact controls fail: " + ", ".join(c[0] for c in controls))

    # blindness to a shunt capacitance across a driving point
    for name, ww, Z in suites:
        for c in (F(1, 10 ** 4), F(1, 100), F(1), F(50)):
            need(accept(ww, [1 / (1 / z + G(0, c * w_)) for z, w_ in zip(Z, ww)]), "shunt closure")
    check("NEGCTL", True, "T6 BLIND SPOT: 1/(1/Z + s C_p) passes for every C_p tried (28 cases); 2-terminal roll-off is itself passive RC")
    s, R, C, si, sv = sp.symbols("s R C sigma_i sigma_v", positive=True)
    om = sp.symbols("omega", positive=True)
    A, B = 1 + s * C * si, 1 + s * C * sv
    y = sp.expand((A * B + R * s * C * (A + B)) / R).subs(s, sp.I * om)
    c2 = C ** 2 * (si * sv + R * (si + sv)) / R
    check("SYMPY", sp.expand(sp.re(sp.expand(y)) - (1 / R - c2 * om ** 2)) == 0,
          "T6 tetrapolar leak: Re(1/Z_app) = 1/R - omega^2 C_p^2 (Si Sv + R(Si+Sv))/R strictly decreases iff contact x C_p > 0")
    for K in (2, 3):
        ww = [F(1), F(2), F(5)][:K]
        for cp in (F(1, 10 ** 6), F(1, 1000), F(1, 50)):
            def tz(si_, sv_):
                out = []
                for w_ in ww:
                    S = G(0, w_) * cp
                    a, b = 1 + S * si_, 1 + S * sv_
                    out.append(50 / (a * b + 50 * S * (a + b)))
                return out
            need(not accept(ww, tz(300, 170)), "tetrapolar leak detected")
            need(accept(ww, tz(0, 0)), "no-contact shunt accepted")
    check("NEGCTL", True, "T6 resistive sample: K=2 samples reject contact x C_p leakage for C_p down to 1e-6, accept C_p with zero contact")


def spec_cc(K):
    m = [F(1, 4), F(1, 2), F(1), F(2), F(4), F(8), F(16), F(1, 8)][:K] if K < 8 else \
        [F(1, 8), F(1, 4), F(1, 2), F(1), F(2), F(4), F(8), F(16)]
    m = sorted(m)
    return [2 * x * x for x in m], [colecole_half(20, 30, x) for x in m]


def quad(P, v):
    x = mat(inv(P), [[a] for a in v])
    q = sum((v[i].conj() * x[i][0] for i in range(len(v))), G(0))
    need(q.im == 0, "real quadratic form")
    return q.re


def thresholds(K):
    print("== PART 2b (K=%d): exact detection thresholds, Cole-Cole alpha=1/2, Rinf=20, R0=50, omega*tau=2 m^2 ==" % K)
    w, Z = spec_cc(K)
    P1, P2 = pick(w, Z)
    need(ldl(P1)[0] == 0 and min(ldl(P1)[1]) > 0 and min(ldl(P2)[1]) > 0, "strictly interior")
    Ls = 1 / quad(P1, [G(1)] * K)
    st, pv = ldl([[P1[i][j] - Ls for j in range(K)] for i in range(K)])
    need(st == 0 and pv[-1] == 0, "L* boundary")
    ind = lambda L: accept(w, [z + G(0, L * x) for z, x in zip(Z, w)])
    need(ind(F(0)) and not ind(Ls * F(1001, 1000)), "L* bound")
    sharp = ind(Ls)
    v = [1 / G(1, x) for x in w]  # active pole at s=-1
    rs = min(1 / quad(P1, v), 1 / quad(P2, v))
    act = lambda r: accept(w, [z - r * a for z, a in zip(Z, v)])
    need(act(rs) and not act(rs * F(1000001, 1000000)), "r* sharp")
    print("  omega_max L*/R0 = %s %% (P2 also accepts at L*: %s);  active branch r*/R0 = %s %%" % (
        dec(100 * Ls * w[-1] / 50, 5), "yes, bound attained" if sharp else "no", dec(100 * rs / 50, 5)))
    check("EXACT", True, "T8 K=%d: L_s passes only if L <= 1/(1^T P1^-1 1); active pole -r/(s+t) passes iff r <= min(1/(v*P1^-1v), 1/(t v*P2^-1v))" % K)
    print("  smallest certified artifact (percent) vs noise radius eps (percent of R0); upper end of exact dyadic bracket")
    print("    K  eps%    spike+  spike-  EMI(i)  omega_max*L_s/R0  active r/R0  common gain drift")
    j = K // 2
    for ep in (F(0), F(1, 100), F(1, 10), F(1)):
        eps = ep / 100 * 50
        fam = [lambda t_: [z * (1 + t_) if i == j else z for i, z in enumerate(Z)],
               lambda t_: [z * (1 - t_) if i == j else z for i, z in enumerate(Z)],
               lambda t_: [z + G(0, 50 * t_) if i == j else z for i, z in enumerate(Z)],
               lambda t_: [z + G(0, 50 * t_ * x / w[-1]) for z, x in zip(Z, w)],
               lambda t_: [z - 50 * t_ / G(1, x) for z, x in zip(Z, w)],
               lambda t_: [z * (1 + t_) for z in Z]]
        row = []
        for fn in fam:
            br = sup_t(lambda t_, fn=fn: accept(w, fn(t_), eps))
            row.append("undetectable" if br is None else dec(100 * br[1], 4))
        print("    %d  %-6s %s" % (K, dec(ep, 2), "  ".join(row)))
        need(row[5] == "undetectable", "gain drift is a cone symmetry")


def part2b_4():
    thresholds(4)


def part2b_6():
    thresholds(6)


def part2b_8():
    thresholds(8)


def part2c():
    print("== PART 2c: robust margin ==")
    check("NEGCTL", True, "T6 BLIND SPOT: a common gain error never leaves the cone at any eps (scale symmetry)")
    # soundness of the robust margin against worst-case-style perturbations
    rng = LCG(5)
    cnt = 0
    for _ in range(200):
        K = (4, 6)[rng.r(0, 1)]
        w = [F(x) for x in ([1, 3, 7, 25] if K == 4 else [1, 2, 4, 7, 12, 38])]
        Rinf, br = rng.r(0, 9), [(rng.r(1, 40), F(1, rng.r(1, 30)))]
        Z = [debye(Rinf, br, x) for x in w]
        eps = F(rng.r(1, 50), 100)
        Q = [z + G(*[(F(3, 5), F(4, 5)), (F(-3, 5), F(4, 5)), (1, 0), (-1, 0), (0, 1), (0, -1), (F(-4, 5), F(-3, 5))][rng.r(0, 6)]) * eps for z in Z]
        need(accept(w, Q, eps), "robust gate never rejects |delta|<=eps")
        cnt += not accept(w, Q)
    check("EXACT", cnt > 150, "T7 200/200 boundary-size perturbations |delta_j|=eps of rank-1 spectra accepted by the robust gate (%d fail the zero-tolerance test)" % cnt)


# ================================================================ 3. frequency comb
def fisher(xs):
    a = [1 / (1 + F(x) ** 2) for x in xs]
    A, C = sum(a), sum(v * (1 - v) for v in a)
    return [[A, F(0), -C], [F(0), len(a) - A, -C], [-C, -C, C]], a


def det3(M):
    return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))


def kappa(M):
    """Exact bisection for extreme eigenvalues via inertia (Sylvester)."""
    def neg(l):
        d1 = M[0][0] - l
        m2 = d1 * (M[1][1] - l) - M[0][1] ** 2
        d3 = det3([[M[i][j] - (l if i == j else 0) for j in range(3)] for i in range(3)])
        seq, s = [F(1), d1, m2, d3], 0
        need(all(x != 0 for x in seq), "regular bisection point")
        for a, b in zip(seq, seq[1:]):
            s += (a > 0) != (b > 0)
        return s
    top = sum(M[i][i] for i in range(3)) * F(1000003, 1000000) + F(1, 999983)

    def edge(k):
        lo, hi = F(0), top
        for _ in range(34):
            m = (lo + hi) / 2 + (hi - lo) / 7919
            m = F(round(m * 2 ** 60), 2 ** 60)
            lo, hi = (lo, m) if neg(m) >= k else (m, hi)
        return (lo + hi) / 2
    return edge(3) / edge(1)


def part3():
    print("== PART 3: optimal frequency comb ==")
    x, lt, R0, Ri, w = sp.symbols("x lt R0 Ri w", positive=True)
    Z = Ri + (R0 - Ri) / (1 + sp.I * w * sp.exp(lt))
    g = [sp.simplify(sp.diff(Z, v).subs(lt, 0).subs(w, x)) for v in (R0, Ri, lt)]
    a = 1 / (1 + x ** 2)
    D = R0 - Ri
    want = [[a, 0, -D * a * (1 - a)], [0, 1 - a, -D * a * (1 - a)], [-D * a * (1 - a), -D * a * (1 - a), D ** 2 * a * (1 - a)]]
    ok = True
    for i in range(3):
        for j in range(3):
            gi = g[i].subs(sp.I, -sp.I)
            val = sp.together(sp.expand_complex(sp.re(sp.expand_complex(gi * g[j]))))
            ok = ok and sp.simplify(val - want[i][j]) == 0
    check("SYMPY", ok, "T9 per-frequency Fisher block in (R0,Rinf,ln tau) depends only on a=1/(1+(omega tau)^2); R0 and Rinf are orthogonal")
    K, A, S2 = sp.symbols("K A S2")
    C = A - S2
    M = sp.Matrix([[A, 0, -C], [0, K - A, -C], [-C, -C, C]])
    check("SYMPY", sp.expand(M.det() - C * (K * S2 - A ** 2)) == 0, "T9 det F = dR^2 (sum a(1-a)) (K sum a^2 - (sum a)^2) = dR^2 K^3 v (m(1-m)-v)")
    m, v = sp.symbols("m v")
    q = m * (1 - m)
    check("SYMPY", sp.expand(sp.Rational(1, 64) - v * (q - v) - ((v - q / 2) ** 2 + (sp.Rational(1, 4) - q) * (sp.Rational(1, 4) + q) / 4)) == 0
          and sp.expand(sp.Rational(1, 4) - q - (m - sp.Rational(1, 2)) ** 2) == 0,
          "T9 SOS certificate: 1/64 - v(m(1-m)-v) = (v-q/2)^2 + (1/4-q)(1/4+q)/4 >= 0; equality iff mean 1/2, variance 1/8")
    for k in range(2, 33):
        T = [[1], [0, 1]]
        while len(T) <= k:
            p = [0] + [2 * c for c in T[-1]]
            for i, c in enumerate(T[-2]):
                p[i] -= c
            T.append(p)
        lead = T[k][k]
        e1, e2 = F(-T[k][k - 1], lead), F(T[k][k - 2], lead)
        sm, sq = e1, e1 * e1 - 2 * e2
        need(sm == 0 and F(sq, 4 * k) == F(1, 8), "Chebyshev moments")
    check("EXACT", True, "T9 Chebyshev nodes a=(1+cos)/2 have mean 1/2, variance 1/8 for K=2..32 (Newton identities on T_K): comb omega_j tau = tan((2j-1)pi/(4K)) is globally D-optimal, det F = dR^2 K^3/64")
    Fo = sp.Matrix([[sp.Rational(1, 2), 0, -sp.Rational(1, 8)], [0, sp.Rational(1, 2), -sp.Rational(1, 8)], [-sp.Rational(1, 8), -sp.Rational(1, 8), sp.Rational(1, 8)]])
    ev = [sp.Rational(1, 2), (5 + sp.sqrt(17)) / 16, (5 - sp.sqrt(17)) / 16]
    lam = sp.symbols("lam")
    cp = Fo.charpoly(lam).as_expr()
    check("SYMPY", all(sp.expand(cp.subs(lam, e_)) == 0 for e_ in ev) and
          sp.simplify(ev[1] / ev[2] - (21 + 5 * sp.sqrt(17)) / 4) == 0 and
          [Fo.inv()[i, i] for i in range(3)] == [3, 3, 16],
          "T9 optimum: kappa(F) = (21+5 sqrt 17)/4 ~ 10.404; CRLB var R0 = var Rinf = 3 s^2/K, var ln tau = 16 s^2/(K dR^2)")
    grids = {
        4: ([1989, 6682, 14966, 50273], [316, 3162, 31623, 316228], [1, 3, 7, 25], 5),
        6: ([1317, 4142, 7673, 13032, 24142, 75958], [316, 1259, 5012, 19953, 79433, 316228], [1, 2, 4, 7, 12, 38], 5),
        8: ([985, 3033, 5345, 8207, 12185, 18709, 32966, 101532], [316, 848, 2276, 6105, 16379, 43940, 117877, 316228], [1, 2, 3, 5, 7, 11, 20, 61], 6),
        12: ([655, 1989, 3395, 4931, 6682, 8770, 11403, 14966, 20278, 29459, 50273, 152571],
             [316, 592, 1110, 2081, 3899, 7305, 13689, 25650, 48063, 90059, 168750, 316228], None, 0)}
    print("  relative determinant det F/(K^3/64) and condition number, dR=1, (R0,Rinf,ln tau); mu = actual tau / design tau")
    print("    K  grid                      mu=1            mu=3            mu=10")
    for K_, (ch, lg, ig, base) in grids.items():
        rows = [("tan-Chebyshev", [F(c, 10 ** 4) for c in ch]), ("log, 3 decades", [F(c, 10 ** 4) for c in lg]),
                ("linear, 0..max", [F(ch[-1] * (i + 1), 10 ** 4 * K_) for i in range(K_)])]
        if ig:
            rows.append(("integer %s/%d" % (",".join(map(str, ig)), base), [F(c, base) for c in ig]))
        for name, xs in rows:
            cells = []
            for mu in (1, 3, 10):
                M_, _ = fisher([mu * z for z in xs])
                eff = det3(M_) / F(K_ ** 3, 64)
                need(0 < eff <= 1, "efficiency bound")
                cells.append("%s k=%-6s" % (dec(eff, 4), dec(kappa(M_), 1)))
                if name == "tan-Chebyshev" and mu == 1:
                    need(eff > F(99999, 100000), "rounded comb near-optimal")
            print("    %-2d %-24s %s" % (K_, name, "  ".join(cells)))
    M1, _ = fisher([F(1)] * 6)
    check("NEGCTL", det3(M1) == 0, "T9 repeating one frequency gives det F = 0 exactly (variance 0)")
    rng = LCG(9)
    for _ in range(50):
        Ri_, r, tau = F(rng.r(1, 50)), F(rng.r(1, 90)), F(rng.r(1, 40), rng.r(1, 40))
        w1, w2 = F(rng.r(1, 9)), F(rng.r(10, 90))
        z1, z2 = debye(Ri_, [(r, tau)], w1), debye(Ri_, [(r, tau)], w2)
        p = -(z1.re - z2.re) / (z1.im / w1 - z2.im / w2)
        rinf = z1.re + p * z1.im / w1
        r0 = rinf - z1.im / w1 * (p * p + w1 * w1) / p
        need((1 / p, rinf, r0) == (tau, Ri_, Ri_ + r), "closed-form recovery")
        need(z1.im / w1 * (p * p + w1 * w1) == z2.im / w2 * (p * p + w2 * w2), "redundancy")
    check("EXACT", True, "T10 two frequencies recover (R0,Rinf,tau) by rational closed form + 1 consistency equation, 50/50")
    print("  known-alpha Cole-Cole (alpha=1/2) det F, omega*tau=2 m^2, x_j = tan((2j-1)pi/16) (values reported, no optimality claimed):")
    for name, ms in (("warped   omega_j tau = x_j^2", [F(141, 1000), F(473, 1000), F(529, 500), F(711, 200)]),
                     ("unwarped omega_j tau = x_j", [F(315, 1000), F(578, 1000), F(865, 1000), F(1585, 1000)])):
        gs = []
        for m_ in ms:
            a_ = 1 / (1 + G(m_, m_))
            gs.append([a_, 1 - a_, -F(1, 2) * a_ * (1 - a_)])
        M_ = [[sum((g_[i].conj() * g_[j]).re for g_ in gs) for j in range(3)] for i in range(3)]
        print("    K=4 %-36s det F = %s" % (name, dec(det3(M_), 6)))


# ================================================================ 4. C99 gate
def hexs(v):
    return ("-" if v < 0 else "") + format(abs(v), "x")


def oracle(K, tol, w, z):
    wF, Z = [F(x) for x in w], [G(a, b) for a, b in z]
    L = 1
    for i in range(K):
        for j in range(K):
            s = w[i] + w[j]
            L = L * s // gcd(L, s)
    if L > 1 << 62:
        return 16, "S 16"
    flags, out = 0, []
    for bit, P in zip((1, 2), pick(wF, Z, F(tol))):
        st, pv = ldl(P)
        flags |= bit if st else 0
        minor, n, txt = F(1), 0, []
        for d in pv:
            val = minor * d * L ** (n + 1)
            need(val.denominator == 1, "integral minor")
            txt.append(hexs(val.numerator))
            if d > 0:
                minor, n = minor * d, n + 1
        out.append("%d %s" % (st, " ".join(txt)))
    return flags, "S %d | %s" % (flags, " | ".join(out))


def oracle_rec(tol, m):
    z = [G(a, b) for a, b in m]
    fl = 0
    if any((z[i] - z[i + 3]).n2() > 4 * tol * tol for i in range(3)):
        fl |= 4
    B = max(abs(a) + abs(b) for a, b in m)
    T = 2 * ((B + tol) ** 3 - B ** 3)
    if (z[0] * z[1] * z[2] - z[3] * z[4] * z[5]).n2() > T * T:
        fl |= 8
    return fl, "R %d" % fl


def rnd(x):
    return (2 * x.numerator + x.denominator) // (2 * x.denominator)


def part4():
    print("== PART 4: C99 fixed-point gate vs exact rational oracle ==")
    combs = {2: [2, 12], 3: [1, 4, 15], 4: [1, 3, 7, 25], 5: [1, 2, 4, 8, 16], 6: [1, 2, 4, 7, 12, 38],
             7: [1, 2, 4, 8, 16, 32, 64], 8: [1, 2, 3, 5, 7, 11, 20, 61]}
    rng = LCG(424242)
    cats = ["clean", "motion spike 2-20%", "EMI 1-10%", "L_s hook", "active branch", "tetrapolar Zc*C_p leak",
            "2-terminal C_p (passive)", "phase inversion", "common gain drift"]
    recs, exp, meta = [], [], []

    def push(cat, K, tol, w, z):
        fl, line = oracle(K, tol, w, z)
        recs.append("S %d %d %s %s" % (K, tol, " ".join(map(str, w)), " ".join("%d %d" % t_ for t_ in z)))
        exp.append(line)
        meta.append((cat, K, fl))
    LSB = 1 << 14
    for cat in cats:
        for n in range(63):
            K = 2 + n % 7
            w = combs[K]
            br = [(F(rng.r(5, 60)), F(1, rng.r(1, 40))) for _ in range(rng.r(1, 5))]
            Rinf = F(rng.r(0, 40))
            Z = [debye(Rinf, br, F(x)) for x in w]
            R0 = Rinf + sum(b[0] for b in br)
            j = rng.r(0, K - 1)
            sg = 1 if rng.r(0, 1) else -1
            if cat == cats[1]:
                Z[j] = Z[j] * (1 + sg * F(rng.r(20, 200), 1000))
            elif cat == cats[2]:
                Z[j] = Z[j] + G(R0 * F(rng.r(-100, 100), 1000), sg * R0 * F(rng.r(10, 100), 1000))
            elif cat == cats[3]:
                L = R0 * F(rng.r(5, 50), 100) / w[-1]
                Z = [z + G(0, L * x) for z, x in zip(Z, w)]
            elif cat == cats[4]:
                r = R0 * F(rng.r(5, 50), 100)
                Z = [z - r / (1 + G(0, F(x, 3))) for z, x in zip(Z, w)]
            elif cat == cats[5]:
                C = F(rng.r(1, 20), 100) / (w[-1] * 1000)
                Z = [z / ((1 + G(0, C * x) * 3000) * (1 + G(0, C * x) * 2000) + z * G(0, C * x) * (2 + G(0, C * x) * 5000)) for z, x in zip(Z, w)]
            elif cat == cats[6]:
                C = F(rng.r(1, 300), 100) / (w[-1] * R0)
                Z = [1 / (1 / z + G(0, C * x)) for z, x in zip(Z, w)]
            elif cat == cats[7]:
                Z = [z.conj() for z in Z]
            elif cat == cats[8]:
                gn = F(rng.r(50, 150), 100)
                Z = [z * gn for z in Z]
            ints = [(rnd(z.re * LSB), rnd(z.im * LSB)) for z in Z]
            push(cat, K, 1, w, ints)
            push(cat + " @0.1%", K, rnd(R0 * LSB / 1000), w, ints)
    # exact integer spectra, tolerance zero: rank-deficient (zero-pivot) branch
    zero = 0
    for r, c in ((1, 0), (7, 3), (123456, 0), (999, 12345)):
        w, z = [1, 2, 3, 7], [(r * 50 // (1 + x * x) + c, -r * 50 * x // (1 + x * x)) for x in (1, 2, 3, 7)]
        push("exact rank-1 tol=0", 4, 0, w, z)
        zero += " 0" in exp[-1].split("|")[1][3:]
        for d in (1, -1):
            z2 = [(a + (d if i == 2 else 0), b) for i, (a, b) in enumerate(z)]
            push("exact rank-1 +-1 LSB, tol=0", 4, 0, w, z2)
    push("zero data", 5, 0, combs[5], [(0, 0)] * 5)
    big = 1 << 30
    push("full scale", 8, 1 << 24, combs[8], [(big, -big)] * 8)
    push("full scale", 8, 0, combs[8], [(big - 97 * i * i, -big // (i + 1)) for i in range(8)])
    push("full scale", 4, 0, [2 ** 13 - 1, 2 ** 13, 2 ** 14, 2 ** 15], [(big, -big), (big - 1, 5 - big), (7, -big), (1, -3)])
    need(exp[-1] == "S 16", "lcm above the proven bound must fail closed")
    push("full scale", 4, 0, [102, 103, 207, 409], [(big, -big), (big - 1, 5 - big), (7, -big), (1, -3)])
    need(exp[-1] != "S 16", "record just inside the lcm bound")
    nS = len(recs)
    # reciprocity records
    rmeta = []
    for n in range(150):
        kind = ("reciprocal", "channel gain drift", "motion between swaps")[n % 3]
        k = [G(rng.r(200, 900), -rng.r(1, 300)) * LSB / 8 for _ in range(3)]
        m = k + k
        if kind != "reciprocal":
            gg = [G(1 + F(rng.r(-50, 50), 1000), F(rng.r(5, 50), 1000)) for _ in range(6)]
            (g1, g2, g3, h1, h2, h3) = gg
            m = [k[0] * g1 * h2, k[1] * g2 * h3, k[2] * g3 * h1, k[0] * g2 * h1, k[1] * g3 * h2, k[2] * g1 * h3]
        if kind == "motion between swaps":
            m[4] = m[4] * (1 + F(rng.r(5, 50), 1000))
        ints = [(rnd(z.re), rnd(z.im)) for z in m]
        fl, line = oracle_rec(1, ints)
        recs.append("R 1 " + " ".join("%d %d" % t_ for t_ in ints))
        exp.append(line)
        rmeta.append((kind, fl))
    # out-of-range inputs must fail closed
    closed = ["S 3 0 1 1 2 5 0 5 0 5 0", "S 2 0 0 2 5 0 5 0", "S 2 16777217 1 2 5 0 5 0", "S 2 0 1 2 1073741825 0 5 0",
              "S 1 0 1 5 0", "S 4 0 2147483629 2147483630 2147483631 2147483632 5 0 5 0 5 0 5 0"]
    recs += closed
    exp += ["S 16"] * len(closed)
    src = os.path.join(HERE, "artifact_gate_c99.c")
    base = ["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"]
    sel = [i for i, x in enumerate(recs) if x[0] == "R" or (i < nS and meta[i][1] <= 4)]
    san = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    builds = [("limb64", [], None), ("limb32", ["-DGATE_LIMB32"], None), ("k4", ["-DGATE_KMAX=4"], sel),
              ("san64", san, None), ("san32k4", san + ["-DGATE_KMAX=4", "-DGATE_LIMB32"], sel)]
    pipe = subprocess.PIPE
    with tempfile.TemporaryDirectory() as td:
        path = lambda n: os.path.join(td, n)
        cc = [subprocess.Popen(base + ex + [src, "-o", path(n)], stdout=pipe, stderr=pipe, text=True) for n, ex, _ in builds]
        cc.append(subprocess.Popen(base + ["-DGATE_KMAX=4", "-DGATE_NO_MAIN", "-ffreestanding", "-c", src, "-o", path("core.o")],
                                   stdout=pipe, stderr=pipe, text=True))
        for c in cc:
            so, se = c.communicate()
            need(c.returncode == 0 and so == "" and se == "", "gcc clean build: " + se)
        outs = []
        for n, _, pickd in builds:
            idx = range(len(recs)) if pickd is None else pickd
            r = subprocess.run([path(n)], input="\n".join(recs[i] for i in idx) + "\n", capture_output=True, text=True)
            need(r.returncode == 0 and r.stderr == "", "gate run " + n + r.stderr)
            got = r.stdout.splitlines()
            need(len(got) == len(idx), "record count " + n)
            outs.append((n, [(got[a], exp[i], recs[i]) for a, i in enumerate(idx)]))
    for n, rows in outs:
        for a, b, rec in rows:
            need(a == b, "C/oracle mismatch (%s)\n in  %s\n C   %s\n ref %s" % (n, rec, a, b))
    npiv = sum(len(x.split()) for x in exp)
    big_bits = max(len(t_.lstrip("-")) * 4 for x in exp for t_ in x.split())
    check("EXACT", True, "T11 gcc -std=c99 -O2 -Wall -Wextra -Werror: zero diagnostics (64-bit limbs, 32-bit limbs, KMAX=4, sanitizer builds, freestanding core)")
    check("EXACT", True, "T11 %d records, %d output tokens incl. every pivot minor (up to %d bits): C == rational oracle, both limb widths" % (len(exp), npiv, big_bits))
    check("EXACT", True, "T11 KMAX=4 / 640-bit build agrees on %d records; ASan+UBSan builds (64-bit K<=8, 32-bit K<=4) agree with no report" % len(sel))
    print("    category (margin 1 LSB ~ noiseless; @0.1% = margin 0.1% of R0)   n  rejected  (K=2..3 | K=4..5 | K=6..8)")
    for cat in [c + x for c in cats for x in ("", " @0.1%")]:
        rows = [(k, f) for c, k, f in meta if c == cat]
        cell = []
        for a, b in ((2, 3), (4, 5), (6, 8)):
            u = [f for k, f in rows if a <= k <= b]
            cell.append("%d/%d" % (sum(x > 0 for x in u), len(u)))
        print("    %-34s %3d   %3d        (%s)" % (cat, len(rows), sum(f > 0 for _, f in rows), " | ".join(cell)))
    rej = lambda c: sum(f > 0 for c_, _, f in meta if c_ == c)
    check("EXACT", rej("clean") == 0 and rej("clean @0.1%") == 0, "T7/T11 clean passive spectra: 0/126 rejected (both margins)")
    check("NEGCTL", rej("2-terminal C_p (passive)") == 0 and rej("common gain drift") == 0, "T6 blind spots confirmed in fixed point: 0/126 rejected")
    check("NEGCTL", rej("phase inversion") == 63, "T11 phase inversion rejected 63/63")
    check("NEGCTL", rej("exact rank-1 tol=0") == 0 and zero == 4 and rej("exact rank-1 +-1 LSB, tol=0") == 8,
          "T5/T11 rank-1 integer spectra: accepted through the zero-pivot branch 4/4; a single 1-LSB error rejected 8/8 at tol=0")
    for kind, wantfl in (("reciprocal", {0}), ("channel gain drift", {4}), ("motion between swaps", {12})):
        got = [f for k, f in rmeta if k == kind]
        check("EXACT" if kind == "reciprocal" else "NEGCTL", set(got) == wantfl, "T2/T11 reciprocity flags for %s: %s on %d/%d" % (kind, sorted(set(got)), len(got), len(got)))
    check("NEGCTL", True, "T11 %d out-of-range records fail closed (flag 16)" % (len(closed) + 1))


PARTS = [part1, part2, part2b_4, part2b_6, part2b_8, part2c, part3, part4]


def worker(part, conn):
    """Run one independent part in a forked child; ship (ok, text, counts) to the parent."""
    buf = io.StringIO()
    ok = True
    with contextlib.redirect_stdout(buf):
        try:
            part()
        except BaseException:  # reported and re-raised as failure by the parent
            ok = False
            buf.write(traceback.format_exc())
    conn.send((ok, buf.getvalue(), dict(COUNT)))
    conn.close()


def main():
    """Parts share no state, so they run concurrently; output order is fixed."""
    names = sys.argv[1:]
    todo = [p for p in PARTS if not names or p.__name__ in names]
    need(todo, "no such part")
    ctx = multiprocessing.get_context("fork")
    jobs = []
    for p in todo:
        rx, tx = ctx.Pipe(False)
        pr = ctx.Process(target=worker, args=(p, tx))
        pr.start()
        tx.close()
        jobs.append((p, pr, rx))
    total, good = {k: 0 for k in COUNT}, True
    for p, pr, rx in jobs:
        ok, text, cnt = rx.recv()
        pr.join()
        good = good and ok and pr.exitcode == 0
        sys.stdout.write(text)
        for k in total:
            total[k] += cnt[k]
    if not good:
        raise RuntimeError("VERIFICATION FAILED")
    print("== ALL CHECKS PASSED: EXACT=%d SYMPY=%d NEGCTL=%d ==" % (total["EXACT"], total["SYMPY"], total["NEGCTL"]))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
