# Stieltjes/Pick Impedance Artifact Rejection Gate

This study proves when multi-frequency impedance measurements can and cannot detect measurement artifacts. It covers bioimpedance (BIA) and structural NDT. The work is mathematical and simulation-based. Every result is verified by a Python script and a C99 reference implementation.

## Scope and Limitations

All results are from simulated circuits and host-compiled C99 code. No human, concrete, CFRP, or microcontroller measurement was made. No novelty search was performed. The theorems are self-contained proofs; some build on classical results (Nevanlinna, Pick, Stieltjes, Krein-Nudelman, Foster).

## What the Study Proves

Eleven tagged results (T1 through T11), each checked by the verifier script:

- **T1: Circuit equivalence.** The apparent impedance `Z_app` seen at the terminals differs from the true sample impedance `Zm` by a closed-form expression involving contact impedances and shunt admittances. Contact leak is first order in the product of shunt admittance and contact impedance. At 1 MHz with a 50 ohm sample and 1 kohm contact sums, the error reaches 26 percent.
- **T2: Contact- and gain-free invariants.** Cross-ratio combinations of transfer impedances cancel every gain and contact divider. For a four-electrode setup the count of independent signal invariants is zero. Known shunt calibration gives exact removal.
- **T3: Unidentifiability.** At one frequency, no number of port swaps separates body impedance, contact impedance, and shunt capacitance. Exact parameter twins produce identical spectra at all frequencies. Minimum repair: a drive-port reading at two or more frequencies, or shunt capacitance calibration at three or more frequencies.
- **T4: The positive-real test is vacuous on a sweep.** Any data with positive real part at distinct frequencies is matched exactly by a passive RLC network. Only `Re Z >= 0` is testable for general RLC.
- **T5: Stieltjes certificate.** Two Hermitian matrices being positive semidefinite is necessary and sufficient for the data to be samples of a passive RC network. 300 of 300 random passive networks pass; all 7 unmasked artifact controls fail.
- **T6: Provable blind spots.** Two-terminal shunt capacitance roll-off, common gain drift, and masked active branches cannot be detected by any test on the same sweep. Tetrapolar contact-capacitance leak is visible but only at second order.
- **T7: Robust margin.** Adding a diagonal margin guarantees zero false rejection for measurement error up to a bound. Without the margin, all 200 perturbed passive spectra were rejected.
- **T8: Closed-form thresholds.** Exact formulas give the smallest detectable series inductance and active-branch strength.
- **T9: Optimal frequency comb.** The Fisher information determinant is bounded by `delta_R^2 * K^3 / 64`, attained by tan-Chebyshev nodes for every `K >= 2`. If the time constant is off by a factor of 3, a 3-decade log grid is already better.
- **T10: Two-frequency recovery.** Two frequencies recover the Debye parameters `(R0, R_inf, tau)` in closed form.
- **T11: C99 gate.** The reference C implementation compiles clean under `gcc -std=c99 -O2 -Wall -Wextra -Werror`. All 1307 test records match the rational oracle including every pivot, with both 64-bit and 32-bit limbs. Sanitizer builds report nothing.

## Verification

All 51 checks pass (24 exact, 12 symbolic, 15 negative control). The verifier output is byte-identical across three interpreter modes (normal, optimized, warnings-as-errors), SHA-256 `ab91f297ad8cd9c73d49bf140b040e2230bae4a9e9a9b7ef9e166569ff21c13f`.

```bash
python3 -I -B verify_impedance_artifact_gate.py
```

Requires a Python with SymPy. See `FINDINGS.md` for the full results summary and `IMPEDANCE_ARTIFACT_REJECTION_THEOREMS.md` for the complete proofs.

## Files

| File | Role |
| :--- | :--- |
| `verify_impedance_artifact_gate.py` | Main verifier, prints all 51 check results |
| `artifact_gate_c99.c` | C99 reference implementation of the passive-RC gate |
| `IMPEDANCE_ARTIFACT_REJECTION_THEOREMS.md` | Full theorem statements and proofs |
| `FINDINGS.md` | Compact results summary |
| `r4_normal.out` | Verifier output, normal mode |
| `r4_optimized.out` | Verifier output, optimized mode |
| `r4_warnings.out` | Verifier output, warnings-as-errors mode |
| `SHA256SUMS` | SHA-256 checksums for all files |
