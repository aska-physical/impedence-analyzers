"""Independent integer replay and direct series enclosure for valid Kelvin inputs."""

from fractions import Fraction
from math import ceil, floor


def _difference(a, h, n, scale):
    """Round both reciprocal distances down separately, in physical coordinates."""
    height_sq = (2 * n * h) ** 2
    side_sq = a**2

    def search(distance_sq):
        # Largest m such that m² distance² <= (scale a)².
        ratio = distance_sq / side_sq
        limit = scale**2 * ratio.denominator
        left, right = 0, scale + 1
        while right - left > 1:
            mid = (left + right) // 2
            if mid * mid * ratio.numerator <= limit:
                left = mid
            else:
                right = mid
        return left

    return search(side_sq + height_sq) - search(2 * side_sq + height_sq)


def bounds(a, h_min, h_max, rho_top, rho_base, images, bits):
    """Replay the specified integer endpoints for 2^bits D."""
    a, h_min, h_max = map(Fraction, (a, h_min, h_max))
    ratio = Fraction(rho_base) / rho_top
    q = (ratio - 1) / (ratio + 1)
    scale = 2**bits
    cap = _difference(a, h_min, images + 1, scale) + 1
    endpoints = (0, ceil(cap / (1 - q)) if q > 0 else cap)
    for n in reversed(range(images + 1)):
        low = max(0, _difference(a, h_max, n, scale) - 1)
        high = _difference(a, h_min, n, scale) + 1
        x, y = sorted((q if n else 2 * q) * v for v in endpoints)
        endpoints = low + floor(x), high + ceil(y)
    return endpoints


def reference(a, h, rho_top, rho_base, images, bits):
    """Direct power sum for D at one thickness, with an absolute error radius.

    For |q| <= 4/5, four reflections more than halve the geometric tail.
    Larger contrasts retain a valid bound but may give a wider interval.
    """
    a, h = Fraction(a), Fraction(h)
    q = Fraction(rho_base - rho_top, rho_base + rho_top)
    scale = 2 ** (bits + 20)
    centre = Fraction(_difference(a, h, 0, scale), scale)
    radius = Fraction(1, scale)  # Difference of two floors errs by < 1 unit.
    weight = 2 * q
    for n in range(1, max(images + 1, 4 * (bits + 24)) + 1):
        centre += weight * _difference(a, h, n, scale) / scale
        radius += abs(weight) / scale
        weight *= q
        tail = abs(weight) / (1 - abs(q))  # Each unscaled difference is <= 1.
        if n > images and tail * scale <= 1:
            break
    return centre - radius - tail, centre + radius + tail
