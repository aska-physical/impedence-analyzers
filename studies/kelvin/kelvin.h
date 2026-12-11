#ifndef SQUARE_KELVIN_H
#define SQUARE_KELVIN_H

#include <stdint.h>

/* On success return 1 and enclose 2^bits * D in [*lo, *hi]. A nonpositive
 * lower bound is inconclusive for inversion. Return 0 and write nothing for
 * invalid inputs. Output pointers must address distinct writable integers.
 *
 * side and both thickness limits share a length unit, each in [1, 1000].
 * top and base share a resistivity unit, each in [1, 10000].
 * images in [0, 4096], bits in [1, 20]. */
int kelvin_bounds(uint32_t side, uint32_t h_min, uint32_t h_max,
                  uint32_t top, uint32_t base, uint32_t images,
                  uint32_t bits, int64_t *lo, int64_t *hi);

#endif
