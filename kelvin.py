"""Exact enclosures for a square DC Kelvin patch on two conducting layers."""

from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

Q = Fraction
Range = tuple[Q, Q]


def _positive(x: Q | int) -> Q:
    if type(x) not in (int, Q) or x <= 0:
        raise ValueError("expected a positive int or Fraction")
    return Q(x)


def _pi() -> Range:
    """Machin identity with two successive alternating partial sums per angle."""
    def atan(z: int) -> Range:
        low = sum(Q((-1)**j, (2*j + 1) * z**(2*j + 1)) for j in range(64))
        return low, low + Q(1, 129 * z**129)

    a, b = atan(5)
    c, d = atan(239)
    scale = 1 << 256
    return Q((16*a - 4*d) * scale // 1, scale), Q(-((4*c - 16*b) * scale // 1), scale)


PI = _pi()


def _gap(depth: Q, scale: int) -> int:
    """Difference of floors of the two scaled reciprocal distances."""
    x, y = depth.as_integer_ratio()
    num = (scale * y)**2
    den = x*x + y*y
    return isqrt(num // den) - isqrt(num // (den + y*y))


def _bounds(thin: Q, thick: Q, q: Q, images: int, scale: int) -> tuple[int, int]:
    # Depth increments are 2h/a. The exact difference decreases with depth.
    p, b = q.as_integer_ratio()
    next_upper = _gap((images + 1) * thin, scale) + 1
    lo = 0
    hi = next_upper if p < 0 else -((-b * next_upper) // (b - p))
    for n in range(images, -1, -1):
        lower = max(0, _gap(n * thick, scale) - 1)
        upper = _gap(n * thin, scale) + 1
        if p < 0:
            lo, hi = hi, lo
        weight = p if n else 2 * p
        lo = lower + weight * lo // b
        hi = upper - (-weight * hi // b)
    return lo, hi


@dataclass(frozen=True)
class Enclosure:
    """Closed bounds. K is relative to the top material, K = rho_top / R."""
    scaled_d: tuple[int, int]
    scale: int
    k_m: Range
    resistance_ohm: Range
    half_space_bias: Range  # rho inferred with the homogeneous K, divided by rho_top

    def classify(self, minimum_m: Q | int, maximum_m: Q | int) -> str:
        """Classify K relative to a closed specification. Only INSIDE certifies it."""
        low, high = _positive(minimum_m), _positive(maximum_m)
        if low > high:
            raise ValueError("reversed specification")
        a, b = self.k_m
        if low <= a and b <= high:
            return "INSIDE"
        if b < low or high < a:
            return "OUTSIDE"
        return "UNRESOLVED"


def square_tetrapolar_two_layer_cell_constant(
    side_a_m: Q | int, thickness_m: Q | int, rho_top: Q | int, rho_base: Q | int,
    *, max_thickness_m: Q | int | None = None, subdivisions: int = 1,
    images: int = 160, bits: int = 128,
) -> Enclosure:
    """Point electrodes on a uniform top layer over a half-space, resistivities in Ω m.

    thickness_m is the minimum if a maximum is supplied. The interval covers any
    one constant thickness in that range. Subdivision tightens the enclosure
    when alternating signs make independent per-term bounds pessimistic.
    """
    a, h, top, base = map(_positive, (side_a_m, thickness_m, rho_top, rho_base))
    h_max = h if max_thickness_m is None else _positive(max_thickness_m)
    if h > h_max:
        raise ValueError("reversed thickness range")
    if type(images) is not int or not 0 <= images <= 1_000_000:
        raise ValueError("images must be an integer in [0, 1000000]")
    if type(bits) is not int or not 1 <= bits <= 1024:
        raise ValueError("bits must be an integer in [1, 1024]")
    if type(subdivisions) is not int or subdivisions < 1 or (images + 1)*subdivisions > 1_000_001:
        raise ValueError("expected positive subdivisions and at most 1000001 total rows")
    scale = 1 << bits
    q = (base - top) / (base + top)
    thin, thick = 2*h/a, 2*h_max/a
    width = (thick - thin) / subdivisions
    lo, hi = _bounds(thin, thin + width, q, images, scale)
    for j in range(1, subdivisions):
        left = thin + j*width
        x, y = _bounds(left, left + width, q, images, scale)
        lo, hi = min(lo, x), max(hi, y)
    homogeneous = _gap(Q(0), scale)
    if not 0 < lo <= hi or homogeneous <= 1:
        raise ArithmeticError("cannot certify positivity, refine images, bits or thickness range")
    k = (a * PI[0] * scale / hi, a * PI[1] * scale / lo)
    resistance = (top / k[1], top / k[0])
    bias = (Q(lo, homogeneous + 1), Q(hi, homogeneous - 1))
    return Enclosure((lo, hi), scale, k, resistance, bias)
