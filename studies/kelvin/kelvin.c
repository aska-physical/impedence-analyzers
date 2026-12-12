#include "kelvin.h"

/* floor(sqrt(x)) for 0 <= x <= scale^2. The midpoint is at most 2^20. */
static int64_t root(uint64_t x, uint64_t scale)
{
    uint64_t l = 0, r = scale + 1;
    while (r - l > 1) {
        uint64_t m = (l + r) / 2;
        if (m * m <= x)
            l = m;
        else
            r = m;
    }
    return (int64_t)l;
}

/* Floors commute with integer square root. scale*a < 2^30 and the deepest
 * image has z <= 2*4097*1000 < 2^23, so both denominators are in [1, 2^47). */
static int64_t gap(uint64_t a, uint64_t h, uint64_t n, uint64_t scale)
{
    uint64_t z = 2 * n * h;
    uint64_t num = (scale * a) * (scale * a);
    uint64_t den = a * a + z * z;
    return root(num / den, scale) - root(num / (den + a * a), scale);
}

/* C11 truncates toward zero. Correct the remainder for a positive divisor. */
static int64_t down(int64_t x, int64_t y)
{
    return x / y - (x % y < 0);
}

static int64_t up(int64_t x, int64_t y)
{
    return x / y + (x % y > 0);
}

int kelvin_bounds(uint32_t side, uint32_t h_min, uint32_t h_max,
                  uint32_t top, uint32_t base, uint32_t images,
                  uint32_t bits, int64_t *lo, int64_t *hi)
{
    if (!lo || !hi || lo == hi || !side || side > 1000 ||
        !h_min || h_min > h_max || h_max > 1000 ||
        !top || top > 10000 || !base || base > 10000 ||
        images > 4096 || !bits || bits > 20)
        return 0;

    uint64_t s = UINT64_C(1) << bits;
    int64_t p = (int64_t)base - (int64_t)top;
    int64_t d = (int64_t)base + (int64_t)top;
    int64_t u = gap(side, h_min, images + 1, s) + 1;
    int64_t l = 0, r = p < 0 ? u : up(u * d, d - p);

    /* Tail cap <= 5001*(s+1) since d/(d-p) <= 5001. Each ordinary
     * step adds at most s+2 to the larger absolute endpoint (|p| < d).
     * Both stay below 2^34 before the final double step. All signed
     * products are below 2^49 in magnitude and outputs below 2^35. */
    for (uint32_t n = images; ; --n) {
        int64_t a = gap(side, h_max, n, s);
        int64_t b = gap(side, h_min, n, s);
        int64_t k = n == 0 ? 2 * p : p;
        int64_t lower = down(k * (p < 0 ? r : l), d);
        int64_t upper = up(k * (p < 0 ? l : r), d);
        l = (a > 0 ? a - 1 : 0) + lower;
        r = b + 1 + upper;
        if (n == 0)
            break;
    }
    *lo = l;
    *hi = r;
    return 1;
}
