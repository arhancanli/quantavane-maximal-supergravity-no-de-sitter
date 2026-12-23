"""D = 6: the quadratic constraints in components, and the scalar potential of arXiv:0712.4277, eq. (3.43), on the isotropic 5-plane U.

Notation as in the paper; V2 is twice the potential in the units of the paper. Everything is evaluated at random integer points, exactly. Ranks of spaces of polynomials are ranks modulo 2^31 - 1 of their values."""
import itertools
import numpy as np
from exact import *
from dim6 import G, SP, C, act, dual, even, odd, linear, Z_common

rng = np.random.default_rng(3)
r5 = range(5)
E5 = np.eye(5, dtype=np.int64)
EPS = np.zeros((5,) * 5, dtype=np.int64)
for p in itertools.permutations(r5):
    EPS[p] = sign(p)


def rand(*s, k=4):
    return rng.integers(-k, k + 1, s)


def random_Z():
    Z = rand(5, 5, 5)
    Z = Z - Z.transpose(1, 0, 2)
    return 3 * Z - (Z + Z.transpose(1, 2, 0) + Z.transpose(2, 0, 1))


def random_m():
    m = rand(5, 5)
    return 5 * m - np.trace(m) * E5


def random_f():
    f = rand(5, 5, 5, k=2)
    f = f - f.transpose(1, 0, 2)
    t = np.einsum('abb->a', f)
    return 4 * f - np.einsum('a,bc->abc', t, E5) + np.einsum('b,ac->abc', t, E5)


def random_Y():
    Y = rand(5, 5)
    return Y + Y.T


def V2(th):
    """Twice the potential for any theta: sum over the first SO(5) of <T^a, gamma_b gamma_a T^b>, T^a = theta(e_a) + theta(e^a)."""
    T = th[:5] + th[5:]
    g = [G[a] + G[a + 5] for a in r5]
    s = sum(g[a] @ T[a] for a in r5)
    return 2 * int((T**2).sum()) - int((s**2).sum())


def dV(M, N, th):
    """Derivative of V2 along twice the generator e_M ^ e_N (polarization of the quadratic form)."""
    d = act(M, N, th)
    return V2(th + d) - V2(th) - V2(d)


def constraint_values(th):
    t = np.array([th @ C @ G[dual(p)] @ th.T for p in range(10)])
    return np.concatenate([(t - t.transpose(2, 1, 0)).ravel(), (th.T @ np.array([th[dual(M)] for M in range(10)])).ravel()])


def ricci_type(f):
    """Four times (|f|^2 / 4 + f_ab^c f_ac^b / 2)."""
    return int((f**2).sum() + 2 * np.einsum('abc,acb->', f, f))


def same_space(A, B, name, expected):
    pr = lambda M: np.array(M) if np.array(M).shape[1] < 170 else np.array(M) @ rng.integers(-3, 4, (np.array(M).shape[1], 170))
    a, b, c = rank(pr(A)), rank(pr(B)), rank(np.concatenate([pr(A), pr(B)], 1))
    check('%s: ranks %d, %d, together %d' % (name, a, b, c), a == b == c == expected)


print('Constraints in components')
N, A, B, J, Jc = 150, [], [], [], []
for _ in range(N):
    Z, m = random_Z(), random_m()
    A.append(constraint_values(even(Z, m)))
    mZ = np.einsum('ax,xbc->abc', m, Z) + np.einsum('bx,axc->abc', m, Z) + np.einsum('cx,abx->abc', m, Z)
    B.append(np.concatenate([mZ.ravel(), np.einsum('eabcd,abm,cdk->emk', EPS, Z, Z).ravel()]))
same_space(A, B, 'even family = (m.Z = 0 and eps Z Z = 0)', 110)
for kappa in (1, -1):
    A, B, J, Jc = [], [], [], []
    for _ in range(N):
        Y, f, g = random_Y(), random_f(), rand(5)
        A.append(constraint_values(odd(Y, f, g)))
        c1 = np.einsum('im,ipn->mpn', Y, f)
        w = np.einsum('abcdp,abm,cdn->mnp', EPS, f, f) // 4               # f^m ^ f^n ^ e^p
        yg = np.einsum('mp,n->mnp', Y, g)
        w, yg = w - w.transpose(0, 2, 1), yg - yg.transpose(0, 2, 1)
        B.append(np.concatenate([(c1 + c1.transpose(2, 1, 0)).ravel(), (w - kappa * yg).ravel()]))
        t = np.einsum('abe,ecd->abcd', f, f)
        J.append(w.ravel())
        Jc.append((t + t.transpose(1, 2, 0, 3) + t.transpose(2, 0, 1, 3)).ravel())
    if kappa == 1:
        same_space(A, B, 'odd family = (C1) and (C2), kappa = 1', 110)
    else:
        pr = lambda M: np.array(M) @ rng.integers(-3, 4, (np.array(M).shape[1], 170))
        check('CONTROL wrong sign in (C2)', rank(np.concatenate([pr(A), pr(B)], 1)) == 110, False)
same_space(J, Jc, 'f^m ^ f^[n ^ e^p] = 0 is the Jacobi identity for f without trace', 40)

print('The potential')
th = rng.integers(-3, 4, (10, 32))
comp = [(a, b, s) for a in r5 for b in range(a) for s in (1, -1)]
bad = 0
for a, b, s in comp:                                     # e_a + s e^a and e_b + s e^b generate SO(5) x SO(5)
    d = act(a, b, th) + s * act(a, b + 5, th) + s * act(a + 5, b, th) + act(a + 5, b + 5, th)
    bad += abs(V2(th + d) - V2(th) - V2(d))
check('V_0 is invariant under SO(5) x SO(5)', bad == 0)
Z, m, Y, f, g, z = random_Z(), random_m(), random_Y(), random_f(), rand(5), 0 * E5
O3 = 0 * random_f()
s = m + m.T
v40 = int((Z**2).sum() - (np.einsum('abb->a', Z)**2).sum())
v24 = int((s**2).sum())
check('V_24 = |m + m^T|^2 / 4', 2 * V2(even(O3, m)) == v24)
check('V_40 = (|Z|^2 - |Z^{ab,b}|^2) / 2', V2(even(Z, z)) == v40)
check('no cross term in the even family', 2 * V2(even(Z, m)) == 2 * v40 + v24)
v15 = int(2 * np.trace(Y @ Y) - np.trace(Y)**2)
check('V_15 = (2 tr Y^2 - (tr Y)^2) / 2', V2(odd(Y, O3, 0)) == v15)
check('V_45 = |f|^2 / 4 + f_ab^c f_ac^b / 2', 2 * V2(odd(z, f, 0)) == ricci_type(f))
check('V_5 = |g|^2 / 2', V2(odd(z, O3, g)) == int((g**2).sum()))
check('no cross terms in the odd family', 2 * V2(odd(Y, f, g)) == 2 * v15 + ricci_type(f) + 2 * int((g**2).sum()))
check('CONTROL V_45 without the second term', 2 * V2(odd(z, f, 0)) == int((f**2).sum()), False)
M = np.zeros((3, 3), dtype=np.int64) + rand(3, 3)
M[2, 2] = -M[0, 0] - M[1, 1]
Z = O3.copy()
for p in itertools.permutations(range(3)):
    Z[p[0], p[1], :3] += sign(p) * M[p[2]]
check('type (B): V_40 = |M + M^T|^2 / 4', 2 * V2(even(Z, z)) == int(((M + M.T)**2).sum()))
w = np.diag([1, 2, -1, 0])
Z = Z_common(w, [1, 0, 2, 3])
check('type (A): V_40 = (2 tr w^2 - (tr w)^2 + |u|^2) / 2', V2(even(Z, z)) == int(2 * (w**2).sum() - np.trace(w)**2 + 14))

print('Field equations used in the proof')
scale = lambda t: sum(dV(i, i + 5, t) for i in r5)       # twice the identity of gl(5); V2 is twice V
th = even(random_Z(), 0 * m) + even(O3, m)
ve, vm = V2(th) - V2(even(O3, m)), V2(even(O3, m))
check('identity of gl(5), even family: derivative of V is V_40 + 5 V_24', scale(th) == 2 * (ve + 5 * vm))
th = odd(z, f, g)
check('identity of gl(5), Y = 0: derivative of V is 3 V_45 + 7 V_5', scale(th) == 2 * (3 * V2(odd(z, f, 0)) + 7 * V2(odd(z, O3, g))))
ok = True
for a in r5:
    for b in range(a):
        ok &= dV(a, b, th) == 4 * int(f[a, b] @ g)
check('Lambda^2 U, Y = 0: derivative of V along e_a ^ e_b is a multiple of f_ab^c g_c', ok)
f = O3.copy()                                            # L = R e_5 + M, M an ideal, tr A = 0, g along e_5
f[:4, :4, :4] = lie(4, LIE4[8][1])
A = rand(4, 4)
A -= np.diag([0, 0, 0, np.trace(A)])
f[4, :4, :4], f[:4, 4, :4] = A.T, -A.T
fM = f.copy()
fM[4], fM[:, 4] = 0, 0
vM, vA = ricci_type(fM), int(((A + A.T)**2).sum())
check('V_45 = V(M) + |A + A^T|^2 / 4 for an ideal M of codimension one', ricci_type(f) == vM + vA)
th = odd(z, f, np.array([0, 0, 0, 0, 3]))
check('generator 1 on e_5, 0 on M: derivative of V is V(M) - V_A + 3 V_5', 2 * dV(4, 9, th) == 2 * (vM - vA + 3 * 2 * 9))
ok = all(ricci_type(np.pad(lie(4, b), ((0, 1),) * 3)) >= 0 for _, b, _ in LIE4[2:])
check('V(M) >= 0 for the solvable examples', ok)
check('CONTROL V(M) >= 0 for so(3) + R', ricci_type(lie(4, LIE4[0][1])) >= 0, False)
k = rand(5, 5)
th = even(O3, k - k.T)
ALL = [(a, b) for a in range(10) for b in range(a + 1, 10)]
check('a critical point: m antisymmetric, V = 0 and all 45 derivatives vanish', V2(th) == 0 and not any(dV(a, b, th) for a, b in ALL))
check('CONTROL m symmetric: V = 0', V2(even(O3, m + m.T)) == 0, False)
finish()
