# Square Kelvin calibration over a conducting substrate

[Issue #2](https://github.com/aska-physical/impedence-analyzers/issues/2) asks how
a finite epoxy bondline changes a square probe reading. The result depends on
both thickness and resistivity contrast. Use this DC model when that contrast
is supplied independently. A single reading cannot determine both materials
and thickness.

## Use

From the repository root, with lengths in metres and resistivities in Ω m,

```python
from fractions import Fraction as Q
from kelvin import square_tetrapolar_two_layer_cell_constant as solve

point = solve(Q(1, 40), Q(3, 2000), 300, 100)
print(point.k_m, point.resistance_ohm, point.half_space_bias)
band = solve(Q(1, 40), Q(14, 10000), 300, 100,
             max_thickness_m=Q(16, 10000), subdivisions=128)
print(band.classify(Q(797, 1000), Q(800, 1000)))  # INSIDE
```

Only positive integers and Fractions are accepted for physical inputs.
`INSIDE` certifies inclusion in the closed specification. `OUTSIDE` certifies
disjointness. Any other overlap returns `UNRESOLVED`. A nonpositive lower
bound blocks inversion with `ArithmeticError`. Increase the image count for
strong reflections, the bit count for rounding, or subdivisions for a wide
thickness range. The work limits are 1–1024 bits and 1,000,001 total rows
including each subinterval's direct term.

Illustrative results for a 25 mm square, computed with 160 image pairs and
128 fractional bits. Decimal endpoints below are rounded outwards.

| Top / base (Ω m) | Thickness (mm) | Top cell constant (m) | Homogeneous estimate / true top |
|---|---|---|---|
| 300 / 100 | 1.5 | [0.798678935535, 0.798678935536] | [0.335744, 0.335745] |
| 100 / 300 | 1.5 | [0.094101032576, 0.094101032577] | [2.849614, 2.849615] |
| 100 / 100 | 1.5 | [0.268151706133, 0.268151706134] | 1 by symmetry |
| 300 / 100 | [1.4, 1.6], 128 subintervals | [0.797561895011, 0.799727011207] | — |

For the first row the transfer resistance lies in [375.620273244, 375.620273245] Ω.
Multiply a positive measured resistance by the two endpoints of `k_m` to
enclose the inferred top resistivity at the assumed contrast. The full
rational result is in [the certificate](../../results/certificate.json)
under `square_patch_two_layer_dc_model`. Large integers and fractions are strings so a
JSON reader need not round them to binary64.

## Model and derivation

Use point current contacts at $(0,0),(a,0)$ and voltage contacts at
$(0,a),(a,a)$ in corresponding order. Take a flat, isotropic, homogeneous
top layer of thickness $h$ over a half-space with a perfect interface.
The free surface is insulating away from the drive pair. Let
$q=(\rho_b-\rho_t)/(\rho_b+\rho_t)$ for finite positive resistivities.

The [point potential](https://github.com/Foundation-0/point-charges/blob/main/NOTE.md#summary)
is proportional to reciprocal distance. For the two-layer surface response
use [Van Nostrand and Cook, USGS PP 499, eq. 157](https://pubs.usgs.gov/pp/0499/report.pdf#page=102).
Continuity of potential and normal current gives reflection $q$ at the lower
interface. Reflection at the top has unit coefficient. A source of current
$I$ therefore gives the surface potential at radius $r>0$

$$
V(r)=\frac{I\rho_t}{2\pi}\left(\frac1r+
 2\sum_{n=1}^\infty\frac{q^n}{\sqrt{r^2+(2nh)^2}}\right).
$$

The sink reverses the sign. The voltage difference is twice
$V(a)-V(\sqrt{2}a)$. Write $u_n=2nh/a$ and

$$
d_n=\frac1{\sqrt{1+u_n^2}}-\frac1{\sqrt{2+u_n^2}},\quad
D=d_0+2\sum_{n=1}^\infty q^n d_n,\quad
R=\frac{\rho_t D}{\pi a},\quad K_t=\frac{\pi a}{D}.
$$

The homogeneous bias is $K_{hom}R/\rho_t=D/d_0$. At zero contrast or in
the thick limit, $D=d_0=1-1/\sqrt2$. As $h$ tends to zero with fixed
contrast, $D$ tends to $d_0(1+q)/(1-q)=d_0\rho_b/\rho_t$. Both limits follow
by domination by the geometric series in $|q|<1$. An insulated back face
corresponds to the excluded endpoint $q=1$ and has its own legacy kernel.

## Why the integer enclosure works

* Set $s=2^b$. For depth $u=x/y$, each reciprocal floor is
  $r_j=\lfloor\sqrt{\lfloor(sy)^2/(x^2+j y^2)\rfloor}\rfloor$, $j=1,2$.
  Each floor loses less than one unit, so $s d_n$ lies between
  $\max(0,r_1-r_2-1)$ and $r_1-r_2+1$.
* With $A=1+u^2$ and $B=A+1$, the difference equals
  $1/(\sqrt A\sqrt B(\sqrt A+\sqrt B))$. Thus $d_n$ is positive and
  decreases with depth. Take each lower bound at the thick end and each
  upper bound at the thin end. No monotonicity of the **sum** is required.
* Put $F_j=d_j+qF_{j+1}$. If $U$ bounds $s d_{N+1}$ from above, all
  continuations have $0\le s F_{N+1}\le\lceil U/(1-q)\rceil$ for $q\ge0$.
  For $q<0$, decreasing alternating magnitudes give $0\le F_j\le d_j$,
  hence the cap is just $U$. These bounds hold for every finite continuation
  and pass to the absolutely convergent limit.
* Work backwards from that interval. Multiply both endpoints by $q$, swap
  their roles for negative $q$, round down and up, and add the term interval.
  At index zero use $2q$ because images occur in pairs. Subdivision takes
  the enclosing hull over adjacent closed intervals covering the entire range.
* For π use $16\arctan(1/5)-4\arctan(1/239)$ with the alternating 64- and
  65-term partial sums and outward rounding onto a $2^{-256}$ grid.
  For $0<L\le sD\le H$, $K_t$ lies in
  $[a\pi_{lo}s/H,a\pi_{hi}s/L]$. Invert endpoints again for $R$.

## Evidence and limits (Law 4)

The image law, superposition, alternating-series bound and Machin identity
are established inputs. The contribution here is the signed, thickness-aware
calibration certificate and its receiving-side checks.

* [Kelvin.lean](lean/Kelvin.lean) proves the rational interval steps for an
  arbitrary common refinement and finite continuations of any length.
  `signed_enclosure` checks the final difference without assuming its sign.
  `kelvin_enclosure` and `calibration_gate` propagate compatible rational
  witnesses into the output and the cross-multiplied specification.
  The Lean replay uses nonnegative intermediate bands and checks each rounded
  step by inequalities. A truncated negative lower endpoint cannot pass that
  check merely by being clamped to zero.
* [Patch.lean](lean/Patch.lean) checks both signs at $|q|=1/2$, all 324
  squared root brackets (indices 0 through 161) and the 798–799 mm
  calibration implication given the numerator bracket. The kernel computes
  these checks without native evaluation. The separate audit uses Lean's
  metaprogramming library. It checks transitive axiom dependencies and
  syntactic occurrence of proof parameters after beta and zeta reduction.
* The mathematical argument above supplies the continuum law, real limits,
  monotonicity and π bracket. The Lean proofs concern the finite rational
  contract. They do not verify the Python or C implementation. The C11
  interface in [kelvin.h](kelvin.h) returns only the scaled $D$ enclosure for
  its bounded integer domain. Callers must check positivity before inversion.
* MODEL / CHECKER only. The resistivities are examples. Spatially varying or
  anisotropic layers, finite contacts, electrode impedance, complex AC
  response, temperature, moisture and interface damage require separate
  evidence. No measurement, clinical inference, firmware timing, material
  qualification or hardware sign-off follows.

## Reproduce

Run from the repository root with Python 3.12, NumPy for the existing verifier,
a C11 compiler with UBSan and the pinned Lean toolchain. Set
`LEAN_POOL_LOCK` to your shared Lean lock file before running the proof checks.

```bash
set -eu
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 LEAN_NUM_THREADS=1
for flags in "" "-O" "-W error"; do
  python3 -I -B $flags verify.py
  python3 -I -B $flags -m unittest discover -s tests
  python3 -I -B $flags tests/kelvin_mutations.py
done
cd studies/kelvin/lean
flock -w 900 "$LEAN_POOL_LOCK" sh -ec '
  lake build
  lake env lean -j1 Audit.lean
  lake env leanchecker --fresh -v Patch
'
```

The independent oracle uses a binary search on squared physical distances.
It replays the integer contract and separately sums signed powers with a
tighter grid and an absolute geometric remainder. The tests include opposite
$2^{-180}$ Ω m substrate perturbations around a fixed rational specification.
The low-precision run must leave both unresolved. The refined run separates
them. Each mutation must cause a test assertion failure in a temporary copy.
A compile error or a surviving mutation fails the campaign.
