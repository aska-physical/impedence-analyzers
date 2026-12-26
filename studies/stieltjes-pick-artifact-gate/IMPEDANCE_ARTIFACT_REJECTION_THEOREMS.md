# Impedance artifact rejection: exact theorems, obstructions and a C99 gate

Verifier: `verify_impedance_artifact_gate.py` (tags T1–T11 match its output). All numbers below are printed in `r4_normal.out`.
Scope: mathematics, simulated circuits and host-compiled C. **No human, concrete, CFRP or microcontroller measurement was made.**
T4–T5 are classical (Nevanlinna, Pick, Stieltjes, Krein–Nudelman, Foster); the proofs here are self-contained. No novelty search was done for any result.

## 1. Circuit equivalence (T1)

Drive terminals 1,4 and sense terminals 2,3, each in series with contact `Zc_i` (lead inductance is absorbed: `Zc_i + sL_i`).
Body ladder `Za, Zm, Zb`. Shunt `Y_S` across the drive port, `Y_L = 1/Z_in + sC_p` across the sense port. Put
`Σi = Zc1+Zc4+Za+Zb`, `Σv = Zc2+Zc3`, `A = 1+Y_S Σi`, `B = 1+Y_L Σv`.

**T1.** `Z_app = Zm / (A B + Zm (Y_L A + Y_S B))`, equivalently `1/Z_app = AB/Zm + Y_L A + Y_S B`.

*Proof.* With body current `J`, `Zm` is in parallel with `Σv + 1/Y_L`, so the sensed voltage is `J Zm/D`, `D = B + Y_L Zm`. The drive port sees
`H = Σi + Zm B/D`, and `I = J(1 + Y_S H)`. Divide and clear `D`. SymPy confirms it by eliminating the 7-node admittance matrix. ∎

**Error floor.** `Z_app/Zm − 1 = −(Y_S Σi + Y_L Σv + Zm(Y_S+Y_L)) + O(Y²)`. The contact term does not shrink with `Zm`: Kelvin sensing cancels contacts only at `Y=0`.
For `Zm=50 Ω, Σi=Σv=1 kΩ, C=20 pF, Z_in=10 MΩ`:

| f | error | error with zero contact impedance |
|---|---|---|
| 10 kHz | 0.264 % | 0.013 % |
| 100 kHz | 2.638 % | 0.126 % |
| 1 MHz | 25.991 % | 1.257 % |
| 5 MHz | 96.753 % | 6.271 % |

**CMRR floor (Y=0, terminal 4 at the amplifier reference).** `Z_app = Zm + (Zc4 + Zb + Zm/2)/CMRR`: finite CMRR leaks the return contact even at DC.

## 2. Contact- and gain-free invariants (T2)

`n` ports against a reference electrode; body admittance `Y_b`; shunt `y_i` to reference at terminal `i`; `W` = terminal impedance matrix.

**T2a.** For `i≠j`, `W_ij = t_i t_j K_ij`, with `t_i = 1/(1+y_i Zc_i)`, `K = (Y_b + diag ŷ)^{-1}`, `ŷ_i = y_i t_i`. Also `W_ii = t_i² K_ii + Zc_i t_i`.
*Proof.* Schur-eliminate terminal `i`: it loads body node `i` by `y_i/(1+y_i Zc_i)`, a current injected at terminal `j` reaches body node `j` scaled by `t_j`, and `v_i = t_i u_i`. ∎

**T2b (invariants).** With unknown sense gains `g_i` and drive gains `h_j`, `M_ij = g_i h_j W_ij`. Then
`χ1 = M12 M34/(M14 M32)`, `χ2 = M13 M24/(M14 M23)` and the reciprocity cycle `M12 M23 M31 = M21 M32 M13`
are free of every `g, h, t`. Rows and columns must balance: `M12M34/(M13M24)` keeps the gains (verified counterexample).

**T2c (what is left).** The invariants still see contacts through `ŷ_i`. Raw data: `∂ln t/∂Zc = −ŷ` (first order in `C_p`). Invariants: `∂ŷ/∂Zc = −ŷ²` (second order). Cancellation is identical for the multiplicative factor, and one order better, not exact, for loading.

**T2d (exact removal).** If `Y` is known (open-lead calibration gives `W = Y^{-1}`), then `(W^{-1} − Y)^{-1} = Z_B + diag(Zc)`: off-diagonals are contact-free exactly.

**T2e (completeness and count).** Multiplicative invariants are integer kernels of an incidence matrix. The directed off-diagonal graph has rank `2n−1`, the symmetric one rank `n`, so there are exactly
`n(n−3)/2` signal invariants and `(n−1)(n−2)/2` reciprocity checks. **For `n=3` (four electrodes, one as reference) there are zero signal invariants.** At least 4 ports + reference are needed.
Absolute scale is never recoverable from them (`K→λK`); one reference resistor is required. The reference electrode's own contact is part of `K` and is not cancelled.

**T2f.** `Z12,34 = Z34,12` and `Z12,34 + Z23,14 + Z31,24 = 0` hold for the loaded `W` as well, since only symmetry is used. They detect gain mismatch and time variance, and are blind to `Zc` and `C_p`.

## 3. Unidentifiability (T3)

**T3a (gauge).** For any shunt `y'`, `(W^{-1} − diag y')^{-1}` is a body-plus-contact matrix reproducing the full `W`. So at one frequency no number of port swaps separates body, contact and `C_p`, and without a parametric model no number of frequencies does. For `0 ≤ C' ≤ C` the twin is itself passive.

**T3b (parametric).** Debye `Zm=(R0+R∞τs)/(1+τs)`, resistive `Σi, Σv`, one `C_p` on both ports: 6 unknowns, but `Z_app(s)` has 5 coefficients
`R0, R∞τ, d1=τ+p+2C R0, d2=τp+q+2C R∞τ+C R0 p, d3=τq+C R∞τ p`, where `p=C(Σi+Σv), q=C²ΣiΣv`. Only `R0` and the product `R∞τ` are read off directly.
Exact all-positive twins with **identical spectra at all frequencies** (`R0=6`): `(τ,R∞,C,Σi,Σv) = (26, 1/13, 1, 22, 2)` and `(4, 1/2, 2, 11, 6)`. `τ` differs 6.5-fold.

| Measurement (exact Jacobian rank) | K=1 | 2 | 3 | 4 | 5 | unknowns |
|---|---|---|---|---|---|---|
| Kelvin | 2 | 4 | 5 | 5 | 5 | 6 |
| Kelvin + reciprocal swap | 2 | 4 | 5 | 5 | 5 | 6 |
| Kelvin + drive-port V/I | 4 | 6 | 6 | 6 | 6 | 6 |
| Kelvin, `C_p` calibrated | 2 | 4 | 5 | 5 | 5 | 5 |

**Minimum repair:** a drive-port reading with `K≥2`, or `C_p` calibration with `K≥3`. Swapping source and sense adds nothing, because T1 is symmetric under `(Y_S,Σi)↔(Y_L,Σv)`. Rank is evaluated at one rational point, so full rank means local (finite-to-one) identifiability at generic parameters.

## 4. Realizability certificates

**T4 (positive-real test is vacuous on a sweep).** Any data with `Re Z_j > 0` at distinct `ω_j > 0` is matched exactly by a passive RLC network.
*Proof.* `g_j(s)=εs/(s²+εs+ω_j²)` is positive-real, equals 1 at `iω_j` and tends to 0 at the other nodes, so for small `ε` positive weights match the real parts. Lossless tanks tuned just above or below `ω_j` give arbitrarily weighted positive or negative reactance concentrated at `ω_j`, so nonnegative weights match the imaginary parts. ∎
The verifier builds one exactly for `(3+40i, 90−7i, 1+60i)`. Hence only `Re Z ≥ 0` is testable for general RLC; a useful certificate must assume RC.

**T5 (Stieltjes certificate, necessary and sufficient).** Let
`P1_jk = [−(X_j+X_k) + i(R_j−R_k)]/(ω_j+ω_k)`, `P2_jk = [ω_jR_j+ω_kR_k + i(ω_jX_j−ω_kX_k)]/(ω_j+ω_k)`.
Data equal samples of some `Z(s)=c+∫dμ(t)/(s+t)`, `c≥0, μ≥0`, **iff** `P1 ⪰ 0` and `P2 ⪰ 0`; then a Foster RC network with at most `2K` elements of the form `c` or `r/(s+t)` matches them.

*Necessity.* An atom `1/(s+t)` contributes `v v*` to `P1` and `t v v*` to `P2`, `v_j=1/(iω_j+t)`; the constant contributes `0` and `c·11ᵀ`.
*Sufficiency.* The data cone is generated by the compact curve `(1+t)/(iω_j+t)`, `t∈[0,∞]`, on which `Re−Im>0`; it is therefore closed. By Farkas, data outside it are separated by a real functional nonnegative on the curve. On an atom such a functional is `q(t)/∏(t²+ω_j²)` with `deg q ≤ 2K−1` and `q ≥ 0` on `[0,∞)`. Markov–Lukács gives `q = Σa² + tΣb²`, `deg a,b ≤ K−1`. Partial fractions write `a/∏(t+iω_j) = Σ x_j/(t+iω_j)`, so the functional is a sum of terms `x*P1x` and `y*P2y`, nonnegative on the data. Contradiction. Carathéodory in `R^{2K}` gives the count. ∎

Decision: exact Hermitian `LDL*`; a zero pivot is allowed only with a zero residual column. It agrees with the all-principal-minors test on 600 matrices (196 non-PSD), and 300/300 random passive networks pass. A rejection yields an explicit witness `x*Px<0`.

Pass: Debye, Voigt, Maxwell, blocking capacitor, Cole–Cole `α=1/2`, Warburg–Randles, resistor. `α=1/2` spectra are exactly rational on `ωτ=2m²`, as `(iωτ)^{1/2}=m(1+i)`.
Fail: inductive hook, unmasked active branch, single-line EMI, +10 % motion spike, reversed polarity, conjugated phase, super-Debye `α=3/2`.

**T6 (blind spots: provable false negatives).** The test accepts exactly the RC cone, so it cannot see an artifact that stays inside it:
- Two-terminal shunt `C_p`: `1/(1/Z+sC_p)` is again Stieltjes (`1/Z` is complete Bernstein, and adding `sC_p` preserves that).
- Common gain error: the cone is scale-invariant.
- An active branch masked by a larger passive one at the same pole.
- Drift from one passive spectrum to another.

*Tetrapolar exception.* For resistive `Zm=R` and equal shunts, `Re(1/Z_app) = 1/R − ω²C_p²(ΣiΣv + R(Σi+Σv))/R`. RC networks have `Re(1/Z)` nondecreasing in `ω`, so any contact×`C_p` leak is rejected from `K=2` noiseless samples. The signature is second order in `ωC_pΣ` while the bias (T1) is first order, so with noise a leak can bias results before the gate sees it. Tissue dispersion can mask it further.

**T7 (robust gate).** If `|δ_j| ≤ ε`, add `ε·diag(Σ_k 2/(ω_j+ω_k))` to `P1` and `εK·I` to `P2`. Passive data are then never rejected.
*Proof.* `|ΔP1_jk| ≤ 2ε/(ω_j+ω_k)` and `|ΔP2_jk| ≤ ε`; the added diagonal makes `ΔP + D` diagonally dominant, hence PSD. ∎
So a rejection is a proof that no passive RC spectrum lies within `ε`. Without the margin, all 200 perturbed one-pole spectra were rejected: the raw exact test is unusable on real data.

**T8 (closed-form thresholds).** Series `L_s` changes `P1` by exactly `−L_s 11ᵀ`, so it passes only if `L_s ≤ 1/(1ᵀP1⁻¹1)`. An active pole `−r/(s+t)` passes iff `r ≤ min(1/(v*P1⁻¹v), 1/(t v*P2⁻¹v))` (rank-one determinant lemma, `P1,P2 ≻ 0`).

Smallest certified artifact, % (Cole–Cole `α=1/2`, `R0=50, R∞=20`; spike and EMI at sample `K/2`, zero-based):

| K | noise ε, % R0 | spike + | spike − | EMI | ω_max L_s/R0 | active r/R0 |
|---|---|---|---|---|---|---|
| 4 | 0 | 2.78 | 2.14 | 0.97 | 2.22 | 13.9 |
| 4 | 0.1 | 7.42 | 6.51 | 3.16 | 4.65 | 20.9 |
| 4 | 1 | 27.5 | 23.8 | 11.9 | 12.7 | 31.6 |
| 6 | 0 | 1.57 | 1.44 | 0.34 | 0.63 | 13.2 |
| 6 | 0.1 | 8.97 | 8.08 | 3.11 | 2.85 | 20.8 |
| 8 | 0 | 0.94 | 1.03 | 0.24 | 0.32 | 11.8 |
| 8 | 0.1 | 9.89 | 9.22 | 3.52 | 2.56 | 21.8 |
| 8 | 1 | 38.6 | 34.3 | 14.6 | 13.6 | 33.9 |

Noise, not `K`, sets the floor. More samples help the noiseless test; with this diagonal margin they can slightly hurt spike detection.

## 5. Optimal frequency comb (T9, T10)

Debye, white complex noise, parameters `(R0, R∞, ln τ)`, `a_j = 1/(1+ω_j²τ²)`, `ΔR=R0−R∞`, mean `m` and variance `v` of the `a_j`.

**T9.** `det F = ΔR² Σa(1−a) · (KΣa² − (Σa)²) = ΔR² K³ v (m(1−m) − v) ≤ ΔR² K³/64`, with equality iff `m=1/2, v=1/8`.
*Proof.* With `q=m(1−m) ≤ 1/4`: `1/64 − v(q−v) = (v−q/2)² + (1/4−q)(1/4+q)/4 ≥ 0`. ∎
**Chebyshev nodes attain it for every `K ≥ 2`:** `ω_j τ = tan((2j−1)π/(4K))`, i.e. `a_j=(1+cos θ_j)/2` at the zeros of `T_K`, whose first two power sums are `0` and `K/2` (checked `K=2..32`, and true for all `K≥2` from the top coefficients of `T_K`).
At the optimum `κ(F) = (21+5√17)/4 ≈ 10.40`; variance bounds `3σ²/K` for `R0` and `R∞`, `16σ²/(KΔR²)` for `ln τ` (`σ²` per quadrature).

`det F/(K³/64)` and `κ(F)`; `μ` = true τ / design τ:

| K | comb | μ=1 | μ=3 | μ=10 |
|---|---|---|---|---|
| 4 | tan-Chebyshev | 1.0000 (10.4) | 0.5500 (20.2) | 0.0211 (265.6) |
| 4 | log, 3 decades | 0.5572 (14.8) | 0.7269 (13.6) | 0.3885 (24.1) |
| 4 | integer {1,3,7,25}/5 | 0.9971 (10.4) | 0.5751 (19.9) | 0.0209 (273.3) |
| 6 | tan-Chebyshev | 1.0000 (10.4) | 0.5619 (19.3) | 0.0570 (110.6) |
| 6 | log, 3 decades | 0.7207 (11.8) | 0.6605 (15.0) | 0.4342 (21.8) |
| 8 | tan-Chebyshev | 1.0000 (10.4) | 0.5625 (19.3) | 0.0845 (75.3) |
| 8 | log, 3 decades | 0.7554 (11.3) | 0.6765 (14.7) | 0.4116 (22.8) |
| 12 | tan-Chebyshev | 1.0000 (10.4) | 0.5625 (19.3) | 0.1050 (58.9) |
| 12 | log, 3 decades | 0.7794 (11.1) | 0.6881 (14.6) | 0.3859 (24.0) |

**Use the tan-Chebyshev comb only when τ is known to well within a factor of 3; otherwise the 3-decade log grid is better** (it already wins at μ=3 for every `K` tested).

**T10.** Two frequencies recover a Debye spectrum in closed form: `1/τ = p = −(R1−R2)/(X1/ω1 − X2/ω2)`, `R∞ = R1 + pX1/ω1`, `R0 = R∞ − (X1/ω1)(p²+ω1²)/p`, plus the check `(X1/ω1)(p²+ω1²) = (X2/ω2)(p²+ω2²)`.
For Cole–Cole with known `α=1/2, K=4`, warping the comb to `ω_jτ=x_j²` gives `det F` 0.0147 against 0.0039 unwarped. No optimality is claimed, and joint estimation of an unknown `α` was not analysed.

## 6. C99 gate (T11)

`gate_passive_rc(K, w, z, tol, ws)` and `gate_reciprocity(m, tol)` in `artifact_gate_c99.c`. No floats, heap or libc in the core.

- **Method.** Scale by `L = lcm(ω_j+ω_k)`, then Hermitian Bareiss: each pivot is a principal minor. Exact division is a shift times a 2-adic Newton inverse.
- **No overflow.** `|Re|,|Im| ≤ 2^30`, `tol ≤ 2^24`, `L ≤ 2^62` give entries `< 2^93`. By Hadamard every intermediate is `≤ 2(√(K−1)·2^93)^{2(K−1)}`, below `2^1323` for `K≤8` (1536-bit words) and `2^564` for `K≤4` (640-bit).
- **Fail closed.** Anything outside those ranges returns flag 16. Coprime frequencies can exceed the `L` limit; use combs such as `{1,3,7,25}`, `{1,2,4,7,12,38}`, `{1,2,3,5,7,11,20,61}`.
- **Flags.** 1 = `P1`, 2 = `P2`, 4 = pair reciprocity, 8 = cyclic reciprocity. Flag 4 alone means channel gain mismatch; 4 with 8 means the sample changed between swaps.
- **Portability.** GCC provides `__int128` only on 64-bit targets, so Cortex-M cannot use it; the same source falls back to 32-bit limbs (`-DGATE_LIMB32` forces this). `-DGATE_NO_MAIN` removes the test harness; `-DGATE_KMAX=4` shrinks the workspace. Cycle counts and stack use on a real MCU are unmeasured.
- **Setting `tol`.** One LSB covers rounding only. Use the instrument's guaranteed complex error in LSB; that choice decides both the false-alarm guarantee and the detection floor in section 4.

Verification: both limb widths match the rational oracle on every record, including all pivot minors in hexadecimal. ASan/UBSan builds report nothing.
Rejections on random networks (63 per row; artifact sizes are those of the generator, not field data):

| Spectrum | margin 1 LSB | of which K=6–8 | margin 0.1 % R0 | of which K=6–8 |
|---|---|---|---|---|
| clean | 0/63 | 0/27 | 0/63 | 0/27 |
| motion spike 2-20% | 58/63 | 27/27 | 55/63 | 25/27 |
| EMI 1-10% | 57/63 | 27/27 | 54/63 | 27/27 |
| L_s hook | 62/63 | 27/27 | 62/63 | 27/27 |
| active branch | 61/63 | 27/27 | 54/63 | 23/27 |
| tetrapolar Zc*C_p leak | 57/63 | 25/27 | 47/63 | 18/27 |
| 2-terminal C_p (passive) | 0/63 | 0/27 | 0/63 | 0/27 |
| phase inversion | 63/63 | 27/27 | 63/63 | 27/27 |
| common gain drift | 0/63 | 0/27 | 0/63 | 0/27 |

## 7. Recursive "Why?" peel

1. *Why do false alarms survive Kelvin sensing?* `Z_app` contains `Y·Zc` at first order (T1).
2. *Why not cancel it with swaps?* Swaps act on `W`, which is complete, and `(Z_B, Zc, Y)→W` has a gauge (T3). Reciprocity only restates `W=Wᵀ`.
3. *Why do cross-ratios help?* The parasitic factor is a diagonal torus action; cross-ratios are its invariants. The loading `ŷ` is not in that torus, hence the second-order remainder (T2c).
4. *Why does a passivity test add information?* It uses a convex-cone prior, not another equation. For RLC the cone fills the open half-space `Re Z>0` on the imaginary axis (T4). RC samples lie in the interior of the analyticity domain, the plane cut along `(−∞,0]`, so there the cone is proper (T5).
5. *Why can it miss real artifacts?* It decides membership in the cone; artifacts that are passive RC networks are members (T6). No sharper test on the same sweep can fix this without extra data or priors.
6. *Bedrock.* Positivity of `|a(t)|²` and `t|b(t)|²` on `[0,∞)` (Markov–Lukács), plus Farkas separation. The physical assumptions are linearity, time invariance and RC-only dissipation. **If a sample is truly inductive or the electrode is nonlinear, a rejection means "assumption violated", not "patient or structure abnormal".**

False-bedrock check: claims dropped or weakened during the work were (a) exact contact cancellation by cross-ratios, false once loading is counted; (b) detection of two-terminal `C_p` roll-off, impossible; (c) a positive-real test on a sweep, vacuous; (d) universal superiority of the optimal comb, false under τ mismatch.
