"""README and HANDOFF must not present simulated spectra as measurements."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import verify


class TestClaimScope(unittest.TestCase):
    def setUp(self) -> None:
        self.readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.handoff = (ROOT / "HANDOFF.md").read_text(encoding="utf-8")

    def _lines_with(self, text: str, needle: str) -> list[str]:
        found = [line for line in text.splitlines() if needle in line]
        self.assertTrue(found, f"no line contains {needle!r}")
        return found

    def test_readme_and_handoff_say_simulation_only(self) -> None:
        self.assertIn("**Simulation only. No specimen, electrode or person has been measured", self.readme)
        self.assertIn("No bench or patient measurement is attached.", self.handoff)

    def test_zero_residual_is_labeled_synthetic(self) -> None:
        for line in self._lines_with(self.readme, "`0.00000%` RMS residual"):
            self.assertIn("noise-free synthetic", line)

    def test_sweep_ratio_is_a_point_count(self) -> None:
        for line in self._lines_with(self.readme, "$7.14\\times$"):
            self.assertIn("fewer sweep points", line)

    def test_fifty_points_are_more_precise_at_equal_noise(self) -> None:
        def errors(freqs: np.ndarray, params: tuple[float, float, float, float]) -> np.ndarray:
            jac = verify.cole_jacobian(freqs, params)
            return np.sqrt(np.diag(np.linalg.inv(jac.T @ jac)))

        seven = np.array([5.0, 12.0, 28.0, 50.0, 110.0, 250.0, 600.0]) * 1e3
        fifty = np.geomspace(5e3, 1e6, 50)
        ratios = np.concatenate(
            [errors(seven, p) / errors(fifty, p) for p in ((410.0, 620.0, 5e4, 0.80), (240.0, 1850.0, 1.8e4, 0.72))]
        )
        self.assertAlmostEqual(float(ratios.min()), 2.4, delta=0.05)
        self.assertAlmostEqual(float(ratios.max()), 3.0, delta=0.05)
        self.assertIn("parameter errors 2.4 to 3.0 times smaller", self.readme)
        self.assertNotIn("superior normalized", self.readme)

    def test_upstream_fault_cause_is_a_proposal(self) -> None:
        for text in (self.readme, self.handoff):
            for line in self._lines_with(text, "46 "):
                self.assertRegex(line, "(?i)the proposed (cause|explanation), not tested here")

    def test_mast_compaction_names_volume_and_length(self) -> None:
        for line in self._lines_with(self.readme, "3.32x"):
            self.assertIn("3.32x by volume, 1.39x by length", line)


if __name__ == "__main__":
    unittest.main()
