# FINDINGS: impedance artifact gate (BIA / NDT)
Status: 51/51 checks pass (24 EXACT, 12 SYMPY, 15 NEGCTL). Simulation and host-compiled C only; no human, concrete or MCU data. Novelty not searched.
- **T1 circuit:** `Z_app = Zm/(AB + Zm(Y_L A + Y_S B))`, `A=1+Y_S Σi`, `B=1+Y_L Σv`. Contact leak is first order in `Y·Zc`: 26 % at 1 MHz for 50 Ω sample, 1 kΩ contact sums, 20 pF.
- **T2 invariants:** `M12M34/(M14M32)`, `M13M24/(M14M23)` cancel every gain and contact divider; loading remains at second order. Count is `n(n-3)/2`: **zero for a four-electrode setup**. Known shunt (open-lead calibration) gives exact removal.
- **T3 obstruction:** no number of port swaps at one frequency separates `Zm, Zc, C_p`. Kelvin sweeps stay at rank 5 of 6 at all frequencies; explicit twins have identical spectra with τ = 26 vs 4. Reciprocal swap adds 0.
  Minimum repair: drive-port reading + 2 frequencies, or `C_p` calibration + 3 frequencies (local identifiability).
- **T4 obstruction:** the positive-real test on a sweep is vacuous beyond `Re Z ≥ 0` (constructive proof).
- **T5 certificate:** two K×K Hermitian matrices PSD **iff** a passive RC network matches the samples. 300/300 random networks pass; all 7 unmasked artifact controls fail.
- **T6 blind spots (proved):** two-terminal `C_p` roll-off, common gain drift, masked active branches. Tetrapolar contact×`C_p` leak is visible, but only at second order.
- **T7 robust margin:** guaranteed zero false rejection for error ≤ ε. **T8:** closed-form `L_s` and active-branch thresholds.
  At K=8 a single-frequency spike must exceed about 1 % (noiseless), 10 % (ε=0.1 % R0) or 39 % (ε=1 % R0).
- **T9 comb:** `det F ≤ ΔR²K³/64`, attained for every K≥2 by `ω_jτ = tan((2j-1)π/(4K))`, κ = (21+5√17)/4 ≈ 10.4. If τ is off by 3× the 3-decade log grid is already better.
- **T10:** two frequencies recover `(R0,R∞,τ)` in closed form. Unknown Cole-Cole α was not analysed.
- **T11 C99 gate:** `gcc -std=c99 -O2 -Wall -Wextra -Werror` clean; 1307/1307 records match the rational oracle including every pivot, with 64-bit and 32-bit limbs; ASan/UBSan clean.
  `__int128` is unavailable on 32-bit MCUs, so those use the 32-bit fallback. MCU timing is unmeasured.
- **R4:** normal, -O and -W error stdout byte-identical, SHA-256 `ab91f297ad8cd9c73d49bf140b040e2230bae4a9e9a9b7ef9e166569ff21c13f`
- Run with a Python that has SymPy (used 3.14.8 / SymPy 1.14.0): `python -I -B verify_impedance_artifact_gate.py [part ...]`
- Files: `verify_impedance_artifact_gate.py`, `artifact_gate_c99.c`, `IMPEDANCE_ARTIFACT_REJECTION_THEOREMS.md`, `FINDINGS.md`, `r4_{normal,optimized,warnings}.out`, `SHA256SUMS`
