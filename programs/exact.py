"""Exact tools: ranks modulo a prime, permutation signs, and the unimodular Lie algebras of dimension 4 with a derivation."""
from fractions import Fraction
from math import lcm
import numpy as np

P = 2**31 - 1
BAD = []


def rank(rows):
    M = np.array(rows, dtype=np.int64) % P
    r = 0
    for c in range(M.shape[1]):
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0:
            continue
        q = r + nz[0]
        M[[r, q]] = M[[q, r]]
        M[r] = M[r] * pow(int(M[r, c]), P - 2, P) % P
        k = M[r + 1:, c].copy()
        M[r + 1:] = (M[r + 1:] - k[:, None] * M[r][None, :] % P) % P
        r += 1
        if r == M.shape[0]:
            break
    return r


def in_span(vectors, v):
    """Is v in the span of the vectors? Decided by ranks modulo P (used for controls and random samples only)."""
    A = [np.ravel(x) for x in vectors]
    return rank(A) == rank(A + [np.ravel(v)])


def nullspace(rows):
    """Integer basis of the rational solutions x of rows . x = 0."""
    M = [[Fraction(int(v)) for v in r] for r in sorted(set(tuple(map(int, r)) for r in rows)) if any(r)]
    n, piv = len(rows[0]), []
    for c in range(n):
        k = len(piv)
        q = next((i for i in range(k, len(M)) if M[i][c]), None)
        if q is None:
            continue
        M[k], M[q] = M[q], M[k]
        M[k] = [v / M[k][c] for v in M[k]]
        for i in range(len(M)):
            if i != k and M[i][c]:
                t = M[i][c]
                M[i] = [a - t * b for a, b in zip(M[i], M[k])]
        piv.append(c)
    out = []
    for c in (c for c in range(n) if c not in piv):
        x = [Fraction(0)] * n
        x[c] = Fraction(1)
        for i, p in enumerate(piv):
            x[p] = -M[i][c]
        q = lcm(*[v.denominator for v in x])
        out.append([int(q * v) for v in x])
    return out


def sign(p):
    s = 1
    for i in range(len(p)):
        for j in range(i):
            if p[j] > p[i]:
                s = -s
    return s


def check(name, value, expected=True):
    ok = bool(value) == expected
    print('  %-86s %-5s %s' % (name, bool(value), 'ok' if ok else 'FAILED'))
    if not ok:
        BAD.append(name)


def finish():
    print('RESULT ALL CHECKS PASSED' if not BAD else 'RESULT %d CHECKS FAILED' % len(BAD))
    raise SystemExit(1 if BAD else 0)


def lie(n, brackets):
    """f[a, b, c] = coefficient of e_c in [e_a, e_b]."""
    f = np.zeros((n, n, n), dtype=np.int64)
    for (a, b), v in brackets.items():
        for c, k in v.items():
            f[a, b, c] += k
            f[b, a, c] -= k
    return f


def jacobi(f):
    t = np.einsum('abe,ecd->abcd', f, f)
    return not (t + t.transpose(1, 2, 0, 3) + t.transpose(2, 0, 1, 3)).any()


def unimodular(f):
    return not np.einsum('abb->a', f).any()


def derivation(f, d):
    """d[c, a] = coefficient of e_c in d(e_a)."""
    d = np.array(d, dtype=np.int64)
    return not (np.einsum('abe,ce->abc', f, d) - np.einsum('ea,ebc->abc', d, f) - np.einsum('eb,aec->abc', d, f)).any()


SO3 = {(0, 1): {2: 1}, (1, 2): {0: 1}, (2, 0): {1: 1}}
SL2 = {(0, 1): {2: 1}, (1, 2): {0: -1}, (2, 0): {1: 1}}
# name, brackets, diagonal derivation of non-zero trace (Lemma 3 of the paper)
LIE4 = [
    ('so(3) + R', SO3, (0, 0, 0, 1)),
    ('sl(2) + R', SL2, (0, 0, 0, 1)),
    ('R^4', {}, (1, 1, 1, 1)),
    ('nil3 + R', {(0, 1): {2: 1}}, (1, 1, 2, 0)),
    ('nil4', {(3, 0): {1: 1}, (3, 1): {2: 1}}, (1, 2, 3, 1)),
    ('R^3 with diag(1,2,-3)', {(3, 0): {0: 1}, (3, 1): {1: 2}, (3, 2): {2: -3}}, (1, 1, 1, 0)),
    ('R^3 with a rotation', {(3, 0): {1: 1}, (3, 1): {0: -1}}, (1, 1, 1, 0)),
    ('R^3 with a Jordan block', {(3, 0): {0: 1, 1: 1}, (3, 1): {1: 1}, (3, 2): {2: -2}}, (1, 1, 1, 0)),
    ('nil3 with diag(1,-1)', {(0, 1): {2: 1}, (3, 0): {0: 1}, (3, 1): {1: -1}}, (1, 1, 2, 0)),
    ('nil3 with a rotation', {(0, 1): {2: 1}, (3, 0): {1: 1}, (3, 1): {0: -1}}, (1, 1, 2, 0)),
]


def check_lie4():
    ok = True
    for _, b, d in LIE4:
        f = lie(4, b)
        ok &= jacobi(f) and unimodular(f) and derivation(f, np.diag(d)) and sum(d) != 0
    check('Lemma 3: ten unimodular Lie algebras, each with a derivation of non-zero trace', ok)
    f = lie(4, LIE4[8][1])
    check('CONTROL the identity is not a derivation of nil3 with diag(1,-1)', derivation(f, np.eye(4, dtype=np.int64)), False)
