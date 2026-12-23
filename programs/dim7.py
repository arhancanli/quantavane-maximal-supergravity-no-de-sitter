"""D = 7, G = SL(5): embedding tensor Y_MN (15), Z^{MN,P} (40), exact integers.

For every normal form of the proof: the quadratic constraint (2.10) of hep-th/0506237, invariance of (Y, Z) under the gauge
generators (2.5) of the same paper, and X.(Y, Z) = (Y, Z) for the generator X written in the paper."""
from fractions import Fraction as F
from math import lcm
import itertools
import numpy as np
from exact import *

rng = np.random.default_rng(5)
r5 = range(5)
EPS = np.zeros((5,) * 5, dtype=np.int64)
for p in itertools.permutations(r5):
    EPS[p] = sign(p)
O = np.zeros((5, 5, 5), dtype=np.int64)


def act(X, Y, Z):
    return np.concatenate([-(X.T @ Y + Y @ X).ravel(), (np.einsum('ax,xbc->abc', X, Z) + np.einsum('bx,axc->abc', X, Z) + np.einsum('cx,abx->abc', X, Z)).ravel()])


def quadratic(Y, Z):
    return not (np.einsum('mq,qnp->mnp', Y, Z) + 2 * np.einsum('mrstu,rsn,tup->mnp', EPS, Z, Z)).any()


def invariant(Y, Z):
    d = np.eye(5, dtype=np.int64)                      # twice X_{MN,P}^Q
    X = np.einsum('mq,np->mnpq', d, Y) - np.einsum('nq,mp->mnpq', d, Y) - 4 * np.einsum('mnprs,rsq->mnpq', EPS, Z)
    return not any(act(X[m, n].T, Y, Z).any() for m in r5 for n in range(m))


def moved(Y, Z):
    g, h = np.eye(5, dtype=np.int64), np.eye(5, dtype=np.int64)
    for _ in range(5):
        i, j = rng.choice(5, 2, replace=False)
        e = np.zeros((5, 5), dtype=np.int64)
        e[i, j] = rng.choice([-1, 1, 2])
        g, h = g + e @ g, h - h @ e
    return h.T @ Y @ h, np.einsum('ma,nb,pc,abc->mnp', g, g, g, Z)


def basis():
    for i in r5:
        for j in r5:
            if (i, j) != (4, 4):
                e = np.zeros((5, 5), dtype=np.int64)
                e[i, j] = 1
                if i == j:
                    e[4, 4] = -1
                yield e


def flat(Y, Z):
    return np.concatenate([Y.ravel(), Z.ravel()])


def reachable(Y, Z):
    return in_span([act(e, Y, Z) for e in basis()], flat(Y, Z))


def test(name, Y, Z, X):
    cyc = not (Z + Z.transpose(1, 2, 0) + Z.transpose(2, 0, 1)).any() and not (Z + Z.transpose(1, 0, 2)).any()
    ok = cyc
    for y, z in ((Y, Z), moved(Y, Z)):
        ok = ok and quadratic(y, z) and invariant(y, z)
    check(name + ': constraints', ok)
    X = np.array([[F(x) for x in r] for r in X])
    q = lcm(*[x.denominator for x in X.ravel()])
    X = np.array([[int(q * x) for x in r] for r in X])
    check(name + ': X theta = theta', np.trace(X) == 0 and (act(X, Y, Z) == q * flat(Y, Z)).all())


def diag(*d):
    return [[F(d[i]) if i == j else F(0) for j in r5] for i in r5]


def D(*d):
    return np.diag(np.array(d, dtype=np.int64))


def Z_from_S(S):
    """S[x] = symmetric matrix on N (the last axes), Z^{xa,b} = S_x^{ab}."""
    Z, t = O.copy(), len(S)
    for x in range(t):
        Z[x, t:, t:] += S[x]
        Z[t:, x, t:] -= S[x]
    return Z


def Z_from_M(M):
    """Z^{ab,c} = eps^{abd} M_d^c on the last three axes."""
    Z = O.copy()
    for p in itertools.permutations(range(3)):
        Z[2 + p[0], 2 + p[1], 2:] += sign(p) * np.array(M)[p[2]]
    return Z


def Z_from_f(f):
    """Z^{ab,c} = eps^{abde} f_de^c / 2 on the last four axes."""
    Z = O.copy()
    for p in itertools.permutations(range(4)):
        if p[2] < p[3]:
            Z[1 + p[0], 1 + p[1], 1:] += sign(p) * f[p[2], p[3]]
    return Z


def Z_common(w, u):
    Z = O.copy()
    Z[4, :4, :4] += w
    Z[:4, 4, :4] -= w
    Z[4, :4, 4] += u
    Z[:4, 4, 4] -= u
    return Z


print('D = 7')
h = F(1, 2)
test('rank Y = 4', D(1, 1, -1, 2, 0), O, diag(-h, -h, -h, -h, 2))
q = O.copy()
q[3, 4, 3], q[4, 3, 3] = 2, -2
S = [D(1, 1), D(1, -1), np.array([[0, 1], [1, 0]])]
Y = 16 * D(1, -1, -1, 0, 0)
good = [s for s in (1, -1) if quadratic(s * Y, Z_from_S(S))]
check('rank Y = 3: S an isomorphism solves the constraint for exactly one sign of Y', len(good) == 1)
Y = good[0] * Y
test('rank Y = 3, S an isomorphism', Y, Z_from_S(S), diag(-h, -h, -h, 3 * h / 2, 3 * h / 2))
q2 = q.copy()
q2[3, 4, 4], q2[4, 3, 4] = 5, -5
check('  the same with q: constraints, and theta in g.theta', quadratic(Y, Z_from_S(S) + q2) and reachable(Y, Z_from_S(S) + q2))
test('rank Y = 3, S = 0', D(1, 1, 3, 0, 0), q, diag(-h, -h, -h, -h, 2))
b = F(5, 6)
for name, s, M in (('S of rank 1', D(1, 0, 0), [[1, 0, 0], [3, 1, 2], [1, 4, -2]]), ('S of rank 2', D(1, -1, 0), [[1, 3, 0], [3, 1, 0], [2, 5, -2]])):
    Z = Z_from_S([s, s]) + Z_from_M(M)
    good = [e for e in (1, -1) if quadratic(16 * e * D(1, -1, 0, 0, 0), Z)]
    check('rank Y = 2, %s: exactly one sign of Y' % name, len(good) == 1)
    X = diag(-h, -h, F(1, 3), F(1, 3), F(1, 3))
    X[0][1] = X[1][0] = b
    test('rank Y = 2, ' + name, 16 * good[0] * D(1, -1, 0, 0, 0), Z, X)
test('rank Y = 2, S = 0', D(1, 2, 0, 0, 0), Z_from_M([[1, 2, 3], [4, -3, 1], [0, 1, 2]]), diag(-h, -h, F(1, 3), F(1, 3), F(1, 3)))
for name, br, d in LIE4:
    k = F(5, 2) / sum(d)
    test('rank Y = 1, ' + name, D(3, 0, 0, 0, 0), Z_from_f(lie(4, br)), diag(-h, *[k * x - h for x in d]))
test('Y = 0, (A), rank w = 4', 0 * D(1, 1, 1, 1, 1), Z_common(D(1, 1, -1, 2), 0), diag(-h, -h, -h, -h, 2))
test('Y = 0, (A), rank w = 3, u', 0 * D(1, 1, 1, 1, 1), Z_common(D(1, 1, -1, 0), [0, 0, 0, 1]), diag(0, 0, 0, -1, 1))
test('Y = 0, (A), rank w = 2, u', 0 * D(1, 1, 1, 1, 1), Z_common(D(1, -1, 0, 0), [0, 0, 0, 1]), diag(0, 0, 0, -1, 1))
test('Y = 0, (A), rank w = 1, u', 0 * D(1, 1, 1, 1, 1), Z_common(D(1, 0, 0, 0), [0, 0, 0, 1]), diag(0, 0, 0, -1, 1))
test('Y = 0, (A), w = 0, u', 0 * D(1, 1, 1, 1, 1), Z_common(D(0, 0, 0, 0), [0, 0, 0, 1]), diag(0, 0, 0, -1, 1))
test('Y = 0, (B)', 0 * D(1, 1, 1, 1, 1), Z_from_M([[1, 2, 3], [4, -3, 1], [0, 1, 2]]), diag(-h, -h, *[F(1, 3)] * 3))
print('  the two points with V < 0')
for y in ((1, 1, 1, 1, 1), (1, 1, 1, 1, 2)):
    Y = D(*y)
    E = 2 * Y @ Y - np.trace(Y) * Y
    check('Y = %s: critical, 64 V = %d' % (y, np.trace(E)), len(set(np.diag(E))) == 1 and np.trace(E) in (-15, -20))
print('Controls')
check('CONTROL Y = (1,1,1,1,1): theta in g.theta', reachable(D(1, 1, 1, 1, 1), O), False)
check('CONTROL Y = (1,1,2,-1,-3): theta in g.theta', reachable(D(1, 1, 2, -1, -3), O), False)
check('CONTROL Y = (1,1,1,2,2) is critical', len(set(np.diag(2 * D(1, 1, 1, 2, 2) @ D(1, 1, 1, 2, 2) - 7 * D(1, 1, 1, 2, 2)))) == 1, False)
check('CONTROL rank Y = 2 definite with S: constraint', quadratic(D(1, 1, 0, 0, 0), Z_from_S([D(1, 0, 0), D(1, 0, 0)])), False)
f = lie(4, {(0, 1): {2: 1}, (0, 2): {1: 1}, (0, 3): {1: 1}, (2, 3): {0: 1}})
assert unimodular(f) and not jacobi(f)
check('CONTROL rank Y = 1, f without the Jacobi identity: constraint', quadratic(D(3, 0, 0, 0, 0), Z_from_f(f)), False)
check('CONTROL the same: invariance', invariant(D(3, 0, 0, 0, 0), Z_from_f(f)), False)
check('CONTROL Z generic, Y = 0: constraint', quadratic(0 * D(1, 1, 1, 1, 1), Z_from_M([[1, 2, 3], [4, -3, 1], [0, 1, 2]]) + Z_common(D(1, 1, -1, 2), 0)), False)
check_lie4()
finish()
