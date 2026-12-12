"""Issue #2. Exact calibration, grouping, conditioning and decision boundaries."""
import ast
import sys
import unittest
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kelvin

solve = kelvin.square_tetrapolar_two_layer_cell_constant
A, H = Q(1, 40), Q(3, 2000)


class TestPatch(unittest.TestCase):
    def test_signed_handoff(self):
        # Independent 35-place direct sums, keyed by top/base resistivity.
        pins = {
            (300, 100): 9833715758025971748236937860951143,
            (100, 300): 83463288541781076242672397197072005,
            (200, 100): 14733470068456059526907512892487530,
            (100, 200): 57332360327440189269957930955435467,
        }
        for pair, digits in pins.items():
            e = solve(A, H, *pair)
            self.assertEqual(e.scale, 2**128)
            self.assertEqual([v * 10**35 // e.scale for v in e.scaled_d], [digits, digits])
            self.assertEqual(e.resistance_ohm, tuple(pair[0] / x for x in reversed(e.k_m)))
        down = solve(A, H, 300, 100)
        self.assertEqual(down.scaled_d, (33462400737688082362712340587930603006,
                                         33462400737688082362712340587930603013))
        self.assertEqual(down.classify(Q(798678935535, 10**12), Q(798678935536, 10**12)), "INSIDE")
        self.assertEqual([v * 10**12 // 1 for v in down.half_space_bias], [335744057095]*2)
        self.assertLess(down.resistance_ohm[0], down.resistance_ohm[1])
        self.assertLess(down.k_m[0], down.k_m[1])

    def test_pi_and_homogeneous(self):
        # floor(2^256 pi) in hex.
        p = int("3243f6a8885a308d313198a2e03707344a4093822299f31d0082efa98ec4e6c89", 16)
        self.assertEqual(kelvin.PI, (Q(p, 2**256), Q(p + 1, 2**256)))
        point = solve(A, H, 17, 17)
        self.assertEqual(point, solve(A, 3*H, 17, 17, images=0))
        self.assertLess(point.half_space_bias[0], 1)
        self.assertGreater(point.half_space_bias[1], 1)
        self.assertEqual([x * 10**12 // 1 for x in point.k_m], [268151706133]*2)

    def test_first_omission_and_rounding(self):
        for top, base, n, expected in (
            (3, 1, 0, (3, 301)), (1, 3, 0, (299, 893)), (3, 1, 3, (77, 114)),
            (5, 4, 2, (239, 243)), (4, 5, 2, (371, 375)), (4, 5, 0, (299, 375)),
        ):
            self.assertEqual(solve(A, H, top, base, images=n, bits=10).scaled_d, expected)

    def test_thickness_uncertainty(self):
        e = solve(A, Q(14, 10000), 300, 100, max_thickness_m=Q(16, 10000))
        self.assertEqual(e.scaled_d, (31824738798055341652650281870640394387,
                                      35102471144903407755641215988874630242))
        self.assertEqual(e.classify(Q(76, 100), Q(84, 100)), "INSIDE")
        self.assertEqual(e.classify(Q(79, 100), Q(81, 100)), "UNRESOLVED")

        # Cover every intermediate thickness, including all subdivision seams.
        try:
            tight = solve(A, Q(14, 10000), 300, 100, max_thickness_m=Q(16, 10000), subdivisions=128)
        except ArithmeticError as exc:
            self.fail(f"lost a positive interval when subdividing a certified range: {exc}")
        self.assertEqual([v * 10**12 // 1 for v in tight.k_m], [797561895011, 799727011206])
        self.assertEqual(tight.classify(Q(797, 1000), Q(800, 1000)), "INSIDE")

    def test_strong_reflection(self):
        with self.assertRaises(ArithmeticError):
            solve(A, H, 10**6, 1)
        fine = solve(A, H, 10**6, 1, images=8192)
        self.assertGreater(fine.half_space_bias[0], Q(1, 10**6))
        self.assertLess(fine.half_space_bias[1], Q(102, 10**8))

    def test_gate(self):
        e = solve(A, H, 300, 100)
        a, b = e.k_m
        eps = Q(1, 2**180)
        self.assertEqual(e.classify(a, b), "INSIDE")
        self.assertEqual(e.classify(a + eps, b), "UNRESOLVED")
        self.assertEqual(e.classify(a, b - eps), "UNRESOLVED")
        self.assertEqual(e.classify(a/2, a), "UNRESOLVED")
        self.assertEqual(e.classify(a/2, a - eps), "OUTSIDE")
        self.assertEqual(e.classify(b, b*2), "UNRESOLVED")
        self.assertEqual(e.classify(b + eps, b*2), "OUTSIDE")
        for spec in ((b, a), (0, b), (True, b), (1, 2.0)):
            with self.assertRaises(ValueError):
                e.classify(*spec)

    def test_resistivity_perturbation(self):
        # A rational spec within 2^-210 m of the nominal K.
        cut = Q(1314229828259383320079374534942721932509706220475338320206345713, 2**210)
        for sign, verdict in ((1, "INSIDE"), (-1, "OUTSIDE")):
            e = solve(A, H, 300, 100 + Q(sign, 2**180), images=300, bits=240)
            self.assertEqual(e.classify(Q(1, 2), cut), verdict)
            coarse = solve(A, H, 300, 100 + Q(sign, 2**180))
            self.assertEqual(coarse.classify(Q(1, 2), cut), "UNRESOLVED")

    def test_invalid_and_unresolved(self):
        for x in (0, -1, True, 1.5, float("inf"), float("nan"), "1", 1j):
            for i in range(4):
                params = [A, H, 300, 100]
                params[i] = x
                with self.assertRaises(ValueError):
                    solve(*params)
        for opts in (dict(bits=0), dict(bits=1025), dict(bits=True), dict(images=Q(1)),
                     dict(images=-1), dict(images=1000001), dict(max_thickness_m=H/2),
                     dict(subdivisions=0), dict(subdivisions=True), dict(subdivisions=10000)):
            with self.assertRaises(ValueError):
                solve(A, H, 300, 100, **opts)
        with self.assertRaises(ArithmeticError):
            solve(A, H, 10000, 1, images=0)
        with self.assertRaises(ArithmeticError):
            solve(A, H, 100, 100, bits=1)

    def test_no_strippable_guards(self):
        for src in [ROOT / "kelvin.py", *Path(__file__).parent.glob("*kelvin*.py")]:
            tree = ast.parse(src.read_text(encoding="utf-8"))
            self.assertFalse(any(isinstance(n, ast.Assert) for n in ast.walk(tree)))


if __name__ == "__main__":
    unittest.main()
