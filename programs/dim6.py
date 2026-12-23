"""D = 6, G = SO(5,5): the embedding tensor theta (144) on an isotropic 5-plane U, exact integers.

Spinors are forms on U, stored by bit masks. Vector indices 0..4 are e_i in U, 5..9 the dual vectors e^i; the norm pairs i and i+5.
For every normal form of the proof: linear constraint, both quadratic constraints as printed in arXiv:0712.4277 (3.2), (3.7),
invariance of theta under its own gauge generators, and X.theta = theta for the generator X written in the paper."""
from fractions import Fraction as F
from math import lcm
import itertools
import numpy as np
from exact import *

rng = np.random.default_rng(11)
DIM = 32


def wedge(i):
    M = np.zeros((DIM, DIM), dtype=np.int64)
    for s in range(DIM):
        if not s >> i & 1:
            M[s | 1 << i, s] = (-1)**bin(s & ((1 << i) - 1)).count('1')
    return M


G = [wedge(i) for i in range(5)]
G += [w.T for w in G]                                  # G[M] = gamma(e_M), {G[M], G[N]} = eta(M, N)
dual = lambda M: (M + 5) % 10
C = np.zeros((DIM, DIM), dtype=np.int64)               # <a, b> = top part of reverse(a) ^ b
for s in range(DIM):
    A, B = [i for i in range(5) if s >> i & 1], [i for i in range(5) if not s >> i & 1]
    C[s, 31 ^ s] = sign(A[::-1] + B)
assert all((C @ g == g.T @ C).all() for g in G)        # the pairing is invariant
SP = np.array([[G[M] @ G[N] - G[N] @ G[M] for N in range(10)] for M in range(10)])   # twice the spin generators


def act(M, N, th):
    """Twice the generator e_M ^ e_N of so(5,5) on theta[vector, spinor]."""
    r = th @ SP[M, N].T
    r[M] += 2 * th[dual(N)]
    r[N] -= 2 * th[dual(M)]
    return r


def gl(X, th):
    """Twice the action of the matrix X (X[i, j]: e_j -> X[i, j] e_i) in gl(5)."""
    return sum(int(X[i][j]) * act(i, 5 + j, th) for i in range(5) for j in range(5) if X[i][j])


def linear(th):
    return not sum(G[dual(M)] @ th[dual(M)] for M in range(10)).any()


def quadratic(th):
    eta = np.array([th[dual(M)] for M in range(10)])
    q1 = th.T @ eta
    t = np.array([th @ C @ G[dual(p)] @ th.T for p in range(10)])       # t[P, M, N]
    return not q1.any() and not (t - t.transpose(2, 1, 0)).any()


def invariant(th):
    w = np.array([(th @ C @ G[dual(N)]) for N in range(10)])            # w[N, M, A]
    a = np.array([[act(M, N, th) for N in range(10)] for M in range(10)])
    return not np.einsum('nma,mnvs->avs', w, a).any()


def mask(t):
    return sum(1 << i for i in t)


def even(Z, m):
    """Z[a, b, k] = Z^{ab,k} (weight 1/2), m[k, i] = coefficient of e_k in m(e_i) (weight 5/2)."""
    th = np.zeros((10, DIM), dtype=np.int64)
    for a, b in itertools.combinations(range(5), 2):
        th[:5, mask((a, b))] += Z[a, b]
    for i in range(5):
        t = [x for x in range(5) if x != i]
        th[:5, mask(t)] += sign([i] + t) * m[:, i]
    return th


def odd(Y, f, g):
    """Y (weight -1/2), f[a, b, c] = f_ab^c without trace (weight 3/2), g (weight 7/2)."""
    th = np.zeros((10, DIM), dtype=np.int64)
    for i in range(5):
        th[:5, 1 << i] += Y[:, i]
    for a, b in itertools.combinations(range(5), 2):
        t = [x for x in range(5) if x not in (a, b)]
        th[:5, mask(t)] += sign([a, b] + t) * f[a, b]
    th[:5, 31] += g
    return th


def shift(th):
    """exp of a random nilpotent element of Lambda^2 U and exp of random root vectors of the whole group."""
    for _ in range(4):
        M, N = rng.choice(10, 2, replace=False)
        if N == dual(M):
            continue
        k = int(rng.choice([-1, 1]))
        S = SP[M, N] // 2                                  # square zero on spinors
        r = th + k * th @ S.T
        out = r.copy()
        out[M] += k * r[dual(N)]
        out[N] -= k * r[dual(M)]
        th = out
    return th


ALL = [(M, N) for M in range(10) for N in range(M + 1, 10)]


def test(name, th, X=None, extra=None):
    ok = linear(th) and quadratic(th) and invariant(th)
    t = shift(th)
    ok = ok and linear(t) and quadratic(t) and invariant(t)
    check(name + ': constraints', ok)
    if X is not None:
        X = [[F(X[i][j]) if isinstance(X, (list, np.ndarray)) else 0 for j in range(5)] for i in range(5)]
        q = lcm(*[x.denominator for r in X for x in r])
        check(name + ': X theta = theta', (gl([[int(q * x) for x in r] for r in X], th) == 2 * q * th).all())


def diag(*d):
    return [[d[i] if i == j else F(0) for j in range(5)] for i in range(5)]


def Z_common(w, u):
    """Type (A): v = e_5, Z = v ^ w + (v ^ u) v, w symmetric on e_1..e_4."""
    Z = np.zeros((5, 5, 5), dtype=np.int64)
    for i in range(4):
        Z[4, i, 4] += u[i]
        Z[i, 4, 4] -= u[i]
        for j in range(4):
            Z[4, i, j] += w[i][j]
            Z[i, 4, j] -= w[i][j]
    return Z


def so_w(w):
    """A random element of so(w) on the span of the first r axes (w diagonal)."""
    r = np.count_nonzero(np.diag(w))
    b = np.zeros((4, 4), dtype=np.int64)
    k = rng.integers(-2, 3, (r, r))
    b[:r, :r] = k - k.T
    return w @ b


if __name__ == '__main__':
    print('D = 6, even family, type (A)')
    zero4 = np.zeros((4, 4), dtype=np.int64)
    W = {r: np.diag([1, -1, 2, 3][:r] + [0] * (4 - r)) for r in range(5)}
    for r in (2, 3, 4):                                    # u = 0: a on W, p on C + v
        lam = 0 if r == 4 else 2
        m = np.zeros((5, 5), dtype=np.int64)
        m[:4, :4] = so_w(W[r])
        m[:r, :r] -= lam // 2 * np.eye(r, dtype=np.int64)
        m[4, 4] = lam
        if r < 4:
            m[3, 3] += lam // 2 * r - lam
            m[4, r:4] = rng.integers(1, 4, 4 - r)
        if r == 2:
            m[2, 3], m[3, 2] = 3, -1
        a = F(2 * r - 8, 3 * r - 10)
        p = 2 - 2 * a
        test('rank w = %d, u = 0' % r, even(Z_common(W[r], [0] * 4), m), diag(*[a] * r, *[p] * (5 - r)))
    for r in (0, 1, 2, 3):                                 # u != 0, the map u -> v removed: scalars on W, v and C
        lam = 0 if r == 2 else 2                           # u = last axis of C, eigenvalue -2 lam
        if r == 3:
            lam = 0
        m = np.zeros((5, 5), dtype=np.int64)
        m[:r, :r] = so_w(W[r])[:r, :r] - lam // 2 * np.eye(r, dtype=np.int64)
        m[4, 4], m[3, 3] = lam, -2 * lam
        d = 4 - r
        if d >= 2:
            m[3, 2] = 3                                    # n(e_3) contains u
            m[2, 2] = -(lam - 2 * lam - lam // 2 * r)
            if d >= 3:
                m[1, 2], m[2, 1] = 2, 5
        z = F(r - 6) / (F(3 * r, 2) - 7)
        g, a = 2 - 2 * z, 1 - z / 2
        ok = np.trace(m) == 0
        assert ok
        test('rank w = %d, u, no map u -> v' % r, even(Z_common(W[r], [0, 0, 0, 1]), m), diag(*[a] * r, *[g] * d, z))
    # map u -> v present, lam = 0, C = C0 + C1 invariant, u in C0
    for r, blocks in ((1, 'n invertible on C1'), (0, 'n invertible on C1'), (0, 'two chains')):
        m = np.zeros((5, 5), dtype=np.int64)
        m[:r, :r] = so_w(W[r])[:r, :r]
        m[4, 3] = 7                                        # u -> v
        if blocks[0] == 'n':
            i, j = (1, 2) if r else (0, 1)
            m[i, i], m[j, j], m[i, j], m[j, i] = 1, -1, 1, 2
            if r == 0:
                m[3, 2] = 1                                # C0 = chain of length 2
            c1 = [i, j]
        else:
            m[1, 0], m[3, 2] = 1, 1
            c1 = [0, 1]
        x = [F(2, 3)] * 5
        for i in c1:
            x[i] = (2 - F(2, 3) * 3) / 2
        test('rank w = %d, u -> v, %s' % (r, blocks), even(Z_common(W[r], [0, 0, 0, 1]), m), diag(*x))
    # map u -> v present, n on C one chain of length d that ends in u; the so(w) part of m is first removed by Lambda^2 U
    for d in (1, 2, 3, 4):
        r = 4 - d
        m = np.zeros((5, 5), dtype=np.int64)
        for j in range(r, 3):
            m[j + 1, j] = 1
        m[4, 3] = 2
        mu = F(8, 3 * d * d)
        x = [F(2, 3) - mu / 2] * r + [F(2, 3) - mu - (3 - j) * mu for j in range(r, 4)] + [F(2, 3)]
        test('rank w = %d, u -> v, one chain of length %d' % (r, d), even(Z_common(W[r], [0, 0, 0, 1]), m), diag(*x))
        if r > 1:
            m[:r, :r] = [[0, 1, 0], [1, 0, 0], [0, 0, 0]] if r == 3 else [[0, 1], [1, 0]]
            th = even(Z_common(W[r], [0, 0, 0, 1]), m)
            check('  the same with an so(w) part in m: constraints, and theta in g.theta', quadratic(th) and in_span([act(M, K, th) for M, K in ALL], th))
    # generic solutions without any normal form: random w, u, and a random m with m.Z = 0
    hits = []
    for r in range(5):
        for _ in range(2):
            h = rng.integers(-2, 3, (4, 4))
            Z = Z_common(h @ W[r] @ h.T, rng.integers(-2, 3, 4))
            rows = []
            for i in range(5):
                for j in range(5):
                    e = np.zeros((5, 5), dtype=np.int64)
                    e[i, j] = 1
                    t = np.einsum('ax,xbc->abc', e, Z) + np.einsum('bx,axc->abc', e, Z) + np.einsum('cx,abx->abc', e, Z)
                    rows.append(np.append(t.ravel(), i == j))
            N = nullspace(np.array(rows).T)
            m = sum((int(rng.integers(-3, 4)) * np.array(x) for x in N), np.zeros(25, dtype=np.int64))
            th = even(Z, m.reshape(5, 5))
            hits.append(linear(th) and quadratic(th) and in_span([act(M, K, th) for M, K in ALL], th))
    check('ten random solutions of type (A), no normal form: theta in g.theta', all(hits))

    print('D = 6, odd family')
    o3 = np.zeros((5, 5, 5), dtype=np.int64)
    for r in (2, 3, 4, 5):
        f = o3.copy()
        if r == 2:
            f[2:, 2:, 2:] = lie(3, SL2)
        a, d = F(2 * (4 - r), 6 - r) if r < 6 else 0, F(4 - 2 * r, 6 - r)
        test('rank Y = %d' % r, odd(np.diag([1, -1, 2, 3, -1][:r] + [0] * (5 - r)), f, 0), diag(*[a] * r, *[d] * (5 - r)))
    for name, b, D in LIE4:
        f = o3.copy()
        f[1:, 1:, 1:] = lie(4, b)
        k = F(8, 3) / sum(D)
        test('rank Y = 1, g along Y, ' + name, odd(np.diag([1, 0, 0, 0, 0]), f, np.array([3, 0, 0, 0, 0])), diag(F(2, 3), *[k * x - F(2, 3) for x in D]))
    for s, b in (('so(3)', SO3), ('sl(2)', SL2)):
        f = o3.copy()
        f[:3, :3, :3] = lie(3, b)
        test('Y = 0, L = %s + R^2, any g' % s, odd(0 * np.eye(5, dtype=np.int64), f, np.array([1, 2, -1, 3, 0])), diag(0, 0, 0, 0, 2))

    print('Controls')
    f = o3.copy()
    f[2:, 2:, 2:] = lie(3, SO3)
    check('CONTROL rank Y = 2 with g: quadratic constraint', quadratic(odd(np.diag([1, 1, 0, 0, 0]), f, np.array([1, 0, 0, 0, 0]))), False)
    check('CONTROL rank Y = 1, g not along Y: quadratic constraint', quadratic(odd(np.diag([1, 0, 0, 0, 0]), o3, np.array([0, 1, 0, 0, 0]))), False)
    m = np.diag([1, -1, 0, 0, 0])
    check('CONTROL even family with m.Z not 0: quadratic constraint', quadratic(even(Z_common(W[4], [0] * 4), m)), False)
    check('CONTROL the same: invariance', invariant(even(Z_common(W[4], [0] * 4), m)), False)
    th = np.zeros((10, DIM), dtype=np.int64)
    odd_masks = [s for s in range(DIM) if bin(s).count('1') % 2]
    th[:, odd_masks] = rng.integers(-3, 4, (10, 16))
    check('CONTROL random tensor: theta in g.theta', in_span([act(M, K, th) for M, K in ALL], th), False)
    check('CONTROL wrong generator (identity) on rank Y = 3', (gl(np.eye(5, dtype=int), odd(np.diag([1, 1, 1, 0, 0]), o3, 0)) == 2 * odd(np.diag([1, 1, 1, 0, 0]), o3, 0)).all(), False)
    check_lie4()
    finish()
