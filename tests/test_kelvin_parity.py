"""Deterministic cross-checks for the two-layer square patch."""

import sys
import unittest
from fractions import Fraction as Q
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import kelvin_oracle
from kelvin import _bounds, square_tetrapolar_two_layer_cell_constant as solve


class KelvinParity(unittest.TestCase):
    def test_integer_endpoints(self):
        """Exercise the raw recurrence even when its lower bound is nonpositive."""
        rng = Random(0xD1A60A1)
        for i in range(512):
            a = Q(rng.randint(1, 1000), 10000)
            h = Q(rng.randint(1, 5000), 100000)
            high = h if i % 3 == 0 else h * Q(rng.randint(101, 300), 100)
            ratio = rng.choice((1, 10**9, Q(1, 10**9), Q(rng.randint(1, 800), rng.randint(1, 800))))
            top = Q(rng.randint(1, 1000), rng.randint(1, 100))
            base = top * ratio
            images = rng.choice((0, 1, 2, rng.randint(3, 64)))
            bits = rng.choice((1, 2, 3, 8, 32, 64, 128, 181))
            with self.subTest(case=i):
                expected = kelvin_oracle.bounds(a, h, high, top, base, images, bits)
                q = (base - top) / (base + top)
                self.assertEqual(_bounds(2*h/a, 2*high/a, q, images, 2**bits), expected)

    def test_direct_sum_and_units(self):
        """Check point layers and both endpoints plus an interior of each band."""
        rng = Random(0xB0AD)
        for i in range(128):
            a = Q(rng.randint(5, 80), 1000)
            h = Q(rng.randint(1, 100), 10000)
            high = h * Q(1001, 1000) if i % 2 else h
            top, base = rng.randint(1, 9), rng.randint(1, 9)
            images, bits = rng.randint(32, 64), rng.randint(20, 60)
            with self.subTest(case=i):
                result = solve(a, h, top, base, max_thickness_m=high, images=images, bits=bits)
                self.assertEqual(result.scale, 2**bits)
                self.assertEqual(result.scaled_d, kelvin_oracle.bounds(a, h, high, top, base, images, bits))
                lo, hi = (Q(v, result.scale) for v in result.scaled_d)
                for sample in ((h,) if high == h else (h, (h + high) / 2, high)):
                    x, y = kelvin_oracle.reference(a, sample, top, base, images, bits)
                    self.assertLessEqual(lo, x)
                    self.assertLessEqual(x, y)
                    self.assertLessEqual(y, hi)

                # Scaling every length by L and resistivity by P leaves D invariant.
                length, resistivity = Q(1000, 7), Q(3, 100)
                scaled = solve(a*length, h*length, top*resistivity, base*resistivity,
                               max_thickness_m=high*length, images=images, bits=bits)
                self.assertEqual(scaled.scaled_d, result.scaled_d)
                self.assertEqual(scaled.half_space_bias, result.half_space_bias)
                self.assertEqual(scaled.k_m, tuple(v * length for v in result.k_m))
                self.assertEqual(scaled.resistance_ohm, tuple(v * resistivity / length for v in result.resistance_ohm))


if __name__ == "__main__":
    unittest.main()
