"""D = 8, G = SL(2) x SL(3): xi_{Im}, f_I^{mn}; the quadratic constraints (2.8) of arXiv:1110.2886 and the generators of the paper.
D = 9 needs no program: one of the two parts of the embedding tensor vanishes and the other has a non-zero weight."""
import itertools
import numpy as np
from exact import *

rng = np.random.default_rng(2)
E3 = np.zeros((3, 3, 3), dtype=np.int64)
for p in itertools.permutations(range(3)):
    E3[p] = sign(p)
E2 = np.array([[0, 1], [-1, 0]])


def quadratic(xi, f):
    a = np.einsum('ij,ip,jq->pq', E2, xi, xi)
    b = np.einsum('inp,jp->ijn', f, xi)
    c = np.einsum('ij,mqr,iqn,jrp->mnp', E2, E3, f, f) + np.einsum('ij,inp,jm->mnp', E2, f, xi)
    return not a.any() and not (b + b.transpose(1, 0, 2)).any() and not c.any()


def act(s, t, xi, f):
    """s in sl(2), t in sl(3); lower indices transform with minus the transposed matrix."""
    return -s.T @ xi - xi @ t, -np.einsum('ji,jmn->imn', s, f) + np.einsum('mk,ikn->imn', t, f) + np.einsum('nk,imk->imn', t, f)


def moved(xi, f):
    k = int(rng.integers(-2, 3))
    s, si = np.array([[1, k], [0, 1]]), np.array([[1, -k], [0, 1]])
    s, si = np.array([[1, 0], [1, 1]]) @ s, si @ np.array([[1, 0], [-1, 1]])
    g, h = np.eye(3, dtype=np.int64), np.eye(3, dtype=np.int64)
    for _ in range(4):
        i, j = rng.choice(3, 2, replace=False)
        e = np.zeros((3, 3), dtype=np.int64)
        e[i, j] = rng.choice([-1, 1, 2])
        g, h = g + e @ g, h - h @ e
    return si.T @ xi @ h, np.einsum('ji,mk,nl,jkl->imn', si, g, g, f)


def test(name, xi, f, s, t):
    check(name + ': constraints', quadratic(xi, f) and quadratic(*moved(xi, f)))
    a, b = act(np.diag(s), np.diag(t), xi, f)
    check(name + ': X theta = theta', (a == xi).all() and (b == f).all())


z, zf = np.zeros((2, 3), dtype=np.int64), np.zeros((2, 3, 3), dtype=np.int64)
print('D = 8')
f = zf.copy()
f[0] = [[1, 2, 0], [2, -1, 3], [0, 3, 5]]
test('xi = 0, f_I = v_I f', z, f, (-1, 1), (0, 0, 0))
xi = z.copy()
xi[0, 2] = 2
f = zf.copy()
f[0, :2, :2] = [[1, 2], [2, -1]]
test('xi not 0, f_2 = 0', xi, f, (-1, 1), (0, 0, 0))
good = []
for c in (1, -1):
    f = zf.copy()
    f[1, 0, 0] = 1
    f[0, 0, 1] = f[0, 1, 0] = c
    if quadratic(xi, f):
        good.append(f)
check('xi not 0, f_2 = n n: exactly one sign of f_1', len(good) == 1)
test('xi not 0, f_2 = n n', xi, good[0], (-1, 1), (1, -1, 0))
f = good[0].copy()
f[0, 0, 0] = 3
check('  the same with the extra term n n in f_1: constraints', quadratic(xi, f))
print('Controls')
f = zf.copy()
f[0], f[1] = np.diag([1, 1, 0]), np.diag([1, -1, 0])
check('CONTROL xi = 0, f_1 and f_2 not proportional: constraints', quadratic(z, f), False)
xi2 = xi.copy()
xi2[1, 0] = 1
check('CONTROL xi of rank 2: constraints', quadratic(xi2, zf), False)
f = zf.copy()
f[0], f[1] = np.diag([1, 0, 0]), np.diag([0, 1, 0])
gens = []
for i, j in itertools.product(range(2), repeat=2):
    s = np.zeros((2, 2), dtype=np.int64)
    s[i, j] = 1
    if i == j:
        s[i, i], s[1 - i, 1 - i] = 1, -1
    gens.append((s, np.zeros((3, 3), dtype=np.int64)))
for i, j in itertools.product(range(3), repeat=2):
    t = np.zeros((3, 3), dtype=np.int64)
    t[i, j] = 1
    if i == j:
        t[(i + 1) % 3, (i + 1) % 3] = -1
    gens.append((np.zeros((2, 2), dtype=np.int64), t))
f[0], f[1] = [[1, 2, 0], [2, -1, 3], [0, 3, 5]], [[2, 1, 1], [1, 3, 0], [1, 0, -4]]
xi3 = np.array([[1, 2, -1], [0, 3, 1]])
flat = lambda p: np.concatenate([p[0].ravel(), p[1].ravel()])
check('CONTROL random tensor: theta in g.theta', in_span([flat(act(s, t, xi3, f)) for s, t in gens], flat((xi3, f))), False)
finish()
