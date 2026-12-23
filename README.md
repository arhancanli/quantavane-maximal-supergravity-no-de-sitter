# Maximal supergravity has no de Sitter critical points in six or more dimensions

**Arhan Canli** (Quantavane). Preprint, version 1.0, 23 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

Supergravity with the largest possible amount of supersymmetry (32 supercharges) can be deformed by gaugings and mass terms. The deformation creates a potential V for the scalar fields. A critical point with V > 0 would be a de Sitter universe. In three, four and five dimensions such points are known.

**Theorem.** Let 6 ≤ D ≤ 9. Consider two-derivative maximal supergravity in D dimensions with any gauging that is described by an embedding tensor and has an action (so without a gauging of the trombone symmetry). Then the potential has no critical point with V > 0, stable or unstable. More precisely:
- for D = 9, 8 and 6, V = 0 at every critical point;
- for D = 7, V = 0 at every critical point, except at the two known anti-de Sitter points of the theory with gauge group SO(5).

In D = 10 the only deformation of this type is the massive theory of Romans, which has no critical point. In D = 11 there is no potential.

## In plain words
If one asks for the full 32 supercharges and for at least six space-time dimensions, then no choice of the gauge group and of the masses gives an equilibrium with positive vacuum energy, not even an unstable one.

## The idea
The potential is a quadratic form in the embedding tensor θ, and the scalar fields act on θ through the duality group. If some generator of the duality group maps θ to a multiple c θ with c ≠ 0, then along this direction the derivative of V is 2c V. At a critical point it is zero, so V = 0. This argument is due to Dall'Agata and Inverso for D = 4. The work is to bring θ to normal forms with the quadratic constraints and to write down such a generator in every case. In D = 6 two cases use the sign of parts of the potential instead.

## What was known, and what is new
- The key argument: Dall'Agata and Inverso, [arXiv:1112.3345](https://arxiv.org/abs/1112.3345), eqs. (4.15) and (4.16), for D = 4.
- D = 9 follows at once from the known list of gaugings ([arXiv:1106.1760](https://arxiv.org/abs/1106.1760), [arXiv:1203.6562](https://arxiv.org/abs/1203.6562)).
- D = 8 is due to de Roo, Dibitetto and Yin ([arXiv:1110.2886](https://arxiv.org/abs/1110.2886)), with a computer algebra system. We add a short proof by hand.
- D = 7: Samtleben and Weidner ([hep-th/0506237](https://arxiv.org/abs/hep-th/0506237)) found all critical points for Z = 0 (one of the two parts of the embedding tensor) and treated examples with Z ≠ 0. For the general case there was a numerical search by Partipilo ([arXiv:2205.06245](https://arxiv.org/abs/2205.06245)).
- D = 6: the general theory and its potential are due to Bergshoeff, Samtleben and Sezgin ([arXiv:0712.4277](https://arxiv.org/abs/0712.4277)).
- For D = 7 in general and for D = 6 we have not found the statement in the literature. The search was by keywords, titles and lists of citations.

## What is not proved
- Anything for D = 5, 4 or 3. There de Sitter critical points exist, and a complete list is not known.
- Anything for theories without an action. With a gauging of the trombone symmetry the statement is false: de Sitter space is the vacuum of a massive type IIA theory without an action ([hep-th/0102159](https://arxiv.org/abs/hep-th/0102159)).
- Anything for less supersymmetry. With 16 supercharges in D = 7 there are gaugings with stable de Sitter points ([arXiv:1506.01294](https://arxiv.org/abs/1506.01294)).
- Anything about string theory in general, about quantum or higher-derivative corrections, or about solutions in which the scalar fields run.

## Programs
Details are in `programs/README.txt`. The proof is by hand and does not depend on the programs. They test examples of every normal form with exact integers.

| Program | What it does |
|---|---|
| `dim8.py` | D = 8: quadratic constraints and generators |
| `dim7.py` | D = 7: quadratic constraint, gauge invariance, generators, the two anti-de Sitter points |
| `dim6.py` | D = 6: the same with the gamma matrices of SO(5,5) |
| `dim6_potential.py` | D = 6: the constraints in components, the potential and the field equations used in the proof |
| `exact.py` | ranks, signs, Lie algebras of dimension four; used by the others |

## Status
Not peer reviewed. The proofs have not been formalized in a proof assistant. Artificial intelligence was used for assistance. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
