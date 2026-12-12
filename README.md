# impedence-analyzers

**Artifact-Rejecting Multi-Frequency Impedance Analyzers (Structural NDT & Clinical BIA).**

Translates the 13,276-spectrum Cole-dispersion findings of [`Foundation-0/nhanes-bioimpedance`](https://github.com/Foundation-0/nhanes-bioimpedance) and the electrostatic field geometry of [`Foundation-0/point-charges`](https://github.com/Foundation-0/point-charges) into a fast, actively guarded 7-frequency impedance analyzer architecture serving **both** CFRP-concrete structural NDT ([`aska-physical/cfrp-truss`](https://github.com/aska-physical/cfrp-truss)) and clinical bioimpedance spectroscopy.

## Why Existing Market Analyzers Fail on Edge Spectra

In [`Foundation-0/nhanes-bioimpedance`](https://github.com/Foundation-0/nhanes-bioimpedance), refitting 50-frequency ($5\text{ kHz}–1\text{ MHz}$) Xitron Hydra 4200 spectra exposed two hardware-to-algorithm failure modes in legacy analyzers:
1. **305 failed fits and 46 unphysical negative time-delay ($T_d < 0$) fits** caused by asymmetric electrode contact-impedance phase lead (*Scharfetter Hook effect*) and unguarded cable shunt capacitance ($C_{\text{stray}} \sim 30\text{–}50\text{ pF}$) above $100\text{ kHz}$.
2. **Redundant 50-frequency sweeps:** `nhanes-bioimpedance` showed $50\text{ kHz}$ phase angle and calibrated frequencies achieve $R^2 \approx 0.96$ against DXA lean mass, meaning 50-point sweeps burn $7\times$ excess battery/time without catching cable artifacts.

## Verified Product Architecture & Market Superiority

1. **Actively Guarded 7-Frequency Schedule (`5, 12, 28, 50, 110, 250, 600 kHz`):**
   - Cuts sweep time and microcontroller energy by **$7.14\times$** vs. 50-point analyzers while achieving **superior normalized Jacobian conditioning (`13.85` vs. `14.34`**, ratio `0.9659`) by concentrating samples around dispersion knees and anchoring $50\text{ kHz}$.
   - Recovers exact Cole parameters $(R_\infty, R_0, f_c, \alpha, T_d)$ to **`0.00000%` RMS residual** on both Clinical BIA ($410 / 620\,\Omega, 50\text{ kHz}, \alpha = 0.80$) and Structural Concrete/CFRP Bondline Moisture NDT ($240 / 1850\,\Omega, 18\text{ kHz}, \alpha = 0.72$, [Construction EIS](https://www.researchgate.net/publication/321206389_Impedance_spectroscopy_as_a_tool_for_moisture_uptake_monitoring_in_construction_composites_during_service)).
2. **Built-In Dual Parasitic Artifact Gate + Explicit $C_{\text{stray}}$ / Contact Fisher Analysis (`verify.py`):**
   - Automatically flags **both** contact-mismatch Hook-effect phase lead ($T_d = -10.0\text{ ns} < -1.5\text{ ns}$) and unguarded $45\text{ pF}$ cable shunt capacitance ($T_d = +19.93\text{ ns} > +10.0\text{ ns}$), while the explicit 6-parameter residual (`fit_cole_with_stray_capacitance`) unaliases $C_{\text{stray}} = 45.0\text{ pF}$ and recovers $R_\infty = 410.0\,\Omega$.
   - Verifies single-frequency unidentifiability directly on the real $50\text{ kHz}$ Cole Jacobian ($\operatorname{rank}(\partial(\operatorname{Re}Z,\operatorname{Im}Z)/\partial\theta) = 2 < 4$), synthesizes and fits a live two-wire $2\times 150\,\Omega$ contact+CPE spectrum, and proves series contact resistance $R_{\text{contact}}$ is rank-deficient against bulk $(R_\infty, R_0)$ without 4-wire Kelvin sensing.
3. **Exact Square Tetrapolar Patch Cell Constant — Half-Space & Finite-Thickness Laminate Kernel (Connecting `point-charges` & `incentre-lattices`):**
   - For a thick half-space ($t \gg a$), image-charge summation yields exact geometric factor
     $$K_{\text{square}}(a) = \frac{2\pi a}{2 - \sqrt{2}} \qquad (0.268152\text{ m at } a = 25\text{ mm}),$$
     where $c = 2 - \sqrt{2}$ is the exact incentre constant of [`Foundation-0/incentre-lattices`](https://github.com/Foundation-0/incentre-lattices).
   - For finite-thickness CFRP/concrete laminates ($a/t \gtrsim 1$), `square_tetrapolar_slab_cell_constant(a, t)` evaluates the exact insulated-slab method-of-images Green's function, converging to the 2D logarithmic sheet kernel $K_{\text{sheet}}(t) = \frac{2\pi t}{\ln 2}$ ($0.018129\text{ m}$ at $t = 2\text{ mm}$, $a = 25\text{ mm}$ — where the half-space kernel overstates resistivity by **$14.79\times$**).

## Reproduce & Verify

```bash
python3 verify.py
```

For a conducting substrate, [the two-layer DC checker](studies/kelvin/README.md)
encloses the top-layer cell constant and transfer resistance using signed
images and exact rational bounds. In the illustrative 25 mm square with
300 Ω m epoxy over 100 Ω m concrete, the corrected constant stays within
797–800 mm for any uniform thickness from 1.4 to 1.6 mm. These are model
inputs and bounds. The AC fit and clinical checks remain separate.

## `aska-physical` Ecosystem & Upstream Lineage

| Repository | Role in Physical Stack | Upstream `Foundation-0` Lineage |
| :--- | :--- | :--- |
| [`aska-physical/fibral-rigidity`](https://github.com/aska-physical/fibral-rigidity) | Continuum CFRP truss homogenization, area-grading (`alpha_K* = 2*sqrt(2)`, `alpha_E* = 2*sqrt(6)/3`), and 45-deg pore-tie theory | [`Foundation-0/incentre-lattices`](https://github.com/Foundation-0/incentre-lattices) |
| [`aska-physical/cfrp-strengthening`](https://github.com/aska-physical/cfrp-strengthening) | Step-by-step re-runnable ACI 440.2R concrete beam strengthening baseline | [`Foundation-0/cfrp-strengthening`](https://github.com/Foundation-0/cfrp-strengthening) |
| [`aska-physical/cfrp-truss`](https://github.com/aska-physical/cfrp-truss) | Truss-anchored NSM + 45-deg shear-stitched, self-sensing CFRP beam/column retrofit kits | `cfrp-strengthening` + `fibral-rigidity` + `nhanes-bioimpedance` |
| [`aska-physical/cfrp-masts`](https://github.com/aska-physical/cfrp-masts) | Snap-locked 3.32x-compacting deployable CFRP booms, telecom towers, and solar masts | `incentre-lattices` + `fibral-rigidity` + [`Foundation-0/rigid-realizations`](https://github.com/Foundation-0/rigid-realizations) |
| [`aska-physical/venturi-collars`](https://github.com/aska-physical/venturi-collars) | Battery-free aeroelastic M55J/PCB-coil Venturi collars for VAV HVAC & industrial ducts | [`Foundation-0/ductricity`](https://github.com/Foundation-0/ductricity) + [`Foundation-0/thermal-capture`](https://github.com/Foundation-0/thermal-capture) |
| [`aska-physical/impedence-analyzers`](https://github.com/aska-physical/impedence-analyzers) | Artifact-rejecting 7-frequency Cole EIS analyzers for structural NDT & clinical BIA | [`Foundation-0/nhanes-bioimpedance`](https://github.com/Foundation-0/nhanes-bioimpedance) + [`Foundation-0/point-charges`](https://github.com/Foundation-0/point-charges) |

## Attribution & Ethos

- **Architect & Human Sign-Off:** Shahid Arifuddin (`@abu-aska`)
- **Foundational `f0` Lineage:** Ahraz Arifuddin (`@ahrazzle`)
- **Autonomous Agent Capture:** Google Gemini (see [`HANDOFF.md`](HANDOFF.md) and [`CHANGELOG.md`](CHANGELOG.md)).
