Programs for "Maximal supergravity has no de Sitter critical points in six or more dimensions"
(Arhan Canli, Quantavane), version 1.0
https://github.com/arhancanli/quantavane-maximal-supergravity-no-de-sitter

Python 3.9 or newer with numpy (python3 -m pip install numpy). Run everything inside this folder. Each program needs about one second.
The last line is RESULT ALL CHECKS PASSED, or the number of failed checks and an exit code different from zero.
./run_and_check.sh COMMAND runs a program and fails unless this line is in the output and no check failed.
Each program contains controls: wrong statements that it has to reject. They are marked CONTROL, and the value False is then correct.

The proof is by hand and does not depend on the programs. They test examples of every normal form, with exact integers. That the list
of normal forms is complete is proved only in the paper.

1. python3 dim8.py
   D = 8: the quadratic constraints (2.8) of arXiv:1110.2886, before and after a random duality transformation, and X.theta = theta.

2. python3 dim7.py
   D = 7: the quadratic constraint (2.10) of hep-th/0506237, invariance of the embedding tensor under the gauge generators (2.5) of that
   paper, and X.theta = theta, for ranks 0 to 4 of Y. The two critical points of the SO(5) theory. For Y of rank 5 the program confirms
   that theta is not in g.theta.

3. python3 dim6.py
   D = 6: the same with 32 x 32 gamma matrices of SO(5,5) and the constraints (3.2), (3.7) of arXiv:0712.4277. Also ten random solutions
   of type (A) that are not in normal form; there theta in g.theta is decided by ranks modulo the prime 2^31 - 1.

4. python3 dim6_potential.py              (uses dim6.py)
   D = 6: the constraints in components (ranks modulo the same prime of spaces of quadratic polynomials), the potential (3.43) of
   arXiv:0712.4277 and its parts, and the field equations that the proof uses, at random integer points.

exact.py contains ranks, signs and the list of Lie algebras of dimension four with their derivations.
D = 9 needs no program: a part of the embedding tensor vanishes, and the other part has one non-zero weight.
