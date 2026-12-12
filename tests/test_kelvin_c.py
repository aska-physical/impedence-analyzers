"""Compare the UBSan C11 kernel and Python endpoints to the independent oracle."""

import ctypes as c
import random
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
sys.path[:0] = [str(TESTS), str(ROOT)]

import kelvin
import kelvin_oracle


class TestKelvinC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name) / "kelvin.so"
        subprocess.run([
            "cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wconversion",
            "-pedantic", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
            "-fPIC", "-shared", str(ROOT / "studies/kelvin/kelvin.c"), "-o", str(lib),
        ], check=True)
        cls.kernel = c.CDLL(str(lib)).kelvin_bounds
        cls.kernel.argtypes = [c.c_uint32] * 7 + [c.POINTER(c.c_int64)] * 2
        cls.kernel.restype = c.c_int

    def compare(self, a, h_min, h_max, top, base, images, bits):
        args = a, h_min, h_max, top, base, images, bits
        with self.subTest(args=args):
            expected = kelvin_oracle.bounds(*args)
            lo, hi = c.c_int64(), c.c_int64()
            self.assertEqual(self.kernel(*args, c.byref(lo), c.byref(hi)), 1)
            self.assertEqual((lo.value, hi.value), expected)
            self.assertEqual(kelvin._bounds(
                Fraction(2 * h_min, a), Fraction(2 * h_max, a),
                Fraction(base - top, base + top), images, 1 << bits,
            ), expected)

    def test_seeded(self):
        draw = random.Random(250015).randint
        for _ in range(320):
            h_min, h_max = sorted((draw(1, 1000), draw(1, 1000)))
            self.compare(draw(1, 1000), h_min, h_max, draw(1, 10000),
                         draw(1, 10000), draw(0, 48), draw(1, 20))

    def test_extremes(self):
        for top, base in ((1, 10000), (10000, 1), (10000, 10000)):
            self.compare(1000, 1, 1, top, base, 0, 20)
            self.compare(1, 1, 1000, top, base, 1, 1)
            self.compare(1000, 1000, 1000, top, base, 4096, 20)
            self.compare(250, 15, 15, top, base, 160, 20)

    def test_reject_without_write(self):
        valid = [250, 14, 16, 3, 5, 160, 20]
        lo, hi = c.c_int64(-71), c.c_int64(91)
        l, r = c.byref(lo), c.byref(hi)

        def reject(args, left=l, right=r):
            self.assertEqual(self.kernel(*args, left, right), 0, args)
            self.assertEqual((lo.value, hi.value), (-71, 91), args)

        for i, limit in enumerate((1000, 1000, 1000, 10000, 10000, 4096, 20)):
            for bad in (0, limit + 1, 2**32 - 1):
                if i == 5 and bad == 0:  # Zero images is valid.
                    continue
                args = valid.copy()
                args[i] = bad
                reject(args)
        reject([250, 16, 14, 3, 5, 160, 20])
        reject(valid, None, r)
        reject(valid, l, None)
        reject(valid, l, l)


if __name__ == "__main__":
    unittest.main()
