# Changelog

## Unreleased
### Fixed
- `README.md` and `HANDOFF.md` now say that every spectrum is synthetic and noise-free, and that moisture and debond detection have not been demonstrated. No number in the certificate changes.
- `7.14x` is a count of sweep points, not a measured saving in time or energy.
- The 7-point sweep was called superior on a 3% lower condition number. With equal noise per point, 50 points give parameter errors 2.4 to 3.0 times smaller.
- `README.md` stated the cause of the failed and negative-delay `nhanes-bioimpedance` fits as fact. It is a proposed cause.
- The `cfrp-masts` cross-link gave `3.32x` without saying that it is a volume ratio. Length shortens by `1.39x`.
### Added
- `tests/test_claim_scope.py` checks those statements and computes the 2.4 to 3.0 range.

## [0.1.0] - 2026-11-14
### Added
- Initialized `aska-physical/impedence-analyzers` baseline (`README.md`, `HANDOFF.md`, `CHANGELOG.md`, `verify.py`, `results/certificate.json`).
- Implemented scale-invariant Marquardt 7-frequency Cole+$T_d$ estimator (`7.14x` faster than 50-frequency sweeps with `0.9659` conditioning ratio), dual Hook-effect / stray-capacitance artifact gate, exact square-patch cell constant $2\pi a/(2-\sqrt{2})$, and 5 must-fail controls.
