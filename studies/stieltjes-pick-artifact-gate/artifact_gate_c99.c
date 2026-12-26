/* artifact_gate_c99.c -- zero-float passive-RC (Stieltjes) + reciprocity artifact gate.
 *
 *   gcc -std=c99 -O2 -Wall -Wextra -Werror artifact_gate_c99.c -o gate
 *
 * Samples Z_j = re_j + i im_j (signed fixed point, any common LSB) at integer angular
 * frequencies w_j (any common unit), strictly increasing.  Decides, by exact integer
 * arithmetic, whether both K x K Hermitian matrices
 *   P1_jk = [-(X_j+X_k) + i (R_j-R_k)] / (w_j+w_k)          + tol * diag(sum_k 2/(w_j+w_k))
 *   P2_jk = [w_j R_j + w_k R_k + i (w_j X_j - w_k X_k)]/(w_j+w_k)      + tol * K * I
 * are positive semidefinite (Theorems 5 and 7 of the companion document).
 * A rejection certifies: no passive RC spectrum lies within tol LSB (complex modulus) of
 * the data at every frequency.  An acceptance does NOT certify absence of artifacts.
 *
 * Method: Hermitian Bareiss elimination on L*P, L = lcm(w_j+w_k); every pivot is a principal
 * minor.  Exact division = arithmetic shift + multiplication by a 2-adic (Newton) inverse.
 * No-overflow proof: |entries| < 2^93, so (Hadamard) every intermediate is below
 * 2^1323 (K<=8) or 2^564 (K<=4); widths used are 1536 and 640 bits.
 *
 * 64-bit limbs via unsigned __int128 where the compiler has it; otherwise (32-bit MCUs, where
 * GCC has no __int128) or with -DGATE_LIMB32, 32-bit limbs via uint64_t.  No heap, no libc in
 * the core.  -DGATE_NO_MAIN drops the stdio test harness.
 */
#include <stdint.h>

#ifndef GATE_KMAX
#define GATE_KMAX 8
#endif
#if GATE_KMAX < 2 || GATE_KMAX > 8
#error "GATE_KMAX must be in 2..8"
#elif GATE_KMAX <= 4
#define GATE_BITS 640
#else
#define GATE_BITS 1536
#endif

#if defined(__SIZEOF_INT128__) && !defined(GATE_LIMB32)
typedef uint64_t limb_t;
__extension__ typedef unsigned __int128 dlimb_t;
#define LB 64
#else
typedef uint32_t limb_t;
typedef uint64_t dlimb_t;
#define LB 32
#endif
#define NL (GATE_BITS / LB)
#define TRI (GATE_KMAX * (GATE_KMAX + 1) / 2)
#define IDX(i, j) ((i) * ((i) + 1) / 2 + (j)) /* i >= j */

typedef struct { limb_t w[NL]; } wide_t; /* two's complement modulo 2^GATE_BITS */
typedef struct { int32_t re, im; } gate_z_t;
typedef struct {
    wide_t re[TRI], im[TRI], piv[2][GATE_KMAX];
    int stage[2]; /* 0 = PSD, otherwise 1-based index of the failing pivot */
} gate_ws_t;

enum {
    GATE_OK = 0,
    GATE_P1 = 1,    /* first Stieltjes Pick matrix not PSD  */
    GATE_P2 = 2,    /* second Stieltjes Pick matrix not PSD */
    GATE_PAIR = 4,  /* M_ij != M_ji: gain mismatch, CMRR or time variance */
    GATE_CYCLE = 8, /* gain-free cyclic reciprocity broken  */
    GATE_RANGE = 16 /* input outside the proven range: fail closed */
};
#define GATE_ZMAX (1L << 30)
#define GATE_TOLMAX (1UL << 24)
#define GATE_WMAX (1UL << 31)
#define GATE_LMAX ((uint64_t)1 << 62)

/* ---------- fixed-width two's complement integers ---------- */
static wide_t w_i64(int64_t v)
{
    wide_t r;
    const uint64_t u = (uint64_t)v;
    int i;
    for (i = 0; i < NL; i++)
        r.w[i] = (i * LB < 64) ? (limb_t)(u >> (i * LB)) : (v < 0 ? (limb_t)~(limb_t)0 : 0);
    return r;
}
static wide_t w_add(const wide_t *a, const wide_t *b)
{
    wide_t r;
    dlimb_t c = 0;
    int i;
    for (i = 0; i < NL; i++) {
        c += (dlimb_t)a->w[i] + b->w[i];
        r.w[i] = (limb_t)c;
        c >>= LB;
    }
    return r;
}
static wide_t w_sub(const wide_t *a, const wide_t *b)
{
    wide_t r;
    dlimb_t c = 1;
    int i;
    for (i = 0; i < NL; i++) {
        c += (dlimb_t)a->w[i] + (limb_t)~b->w[i];
        r.w[i] = (limb_t)c;
        c >>= LB;
    }
    return r;
}
static wide_t w_mul(const wide_t *a, const wide_t *b)
{
    wide_t r;
    int i, j;
    for (i = 0; i < NL; i++) r.w[i] = 0;
    for (i = 0; i < NL; i++) {
        dlimb_t c = 0;
        if (a->w[i] == 0) continue;
        for (j = 0; j < NL - i; j++) {
            c += (dlimb_t)a->w[i] * b->w[j] + r.w[i + j];
            r.w[i + j] = (limb_t)c;
            c >>= LB;
        }
    }
    return r;
}
static int w_sign(const wide_t *a)
{
    int i;
    if (a->w[NL - 1] >> (LB - 1)) return -1;
    for (i = 0; i < NL; i++)
        if (a->w[i]) return 1;
    return 0;
}
static int w_ctz(const wide_t *a) /* a != 0 */
{
    int n = 0;
    while (!((a->w[n / LB] >> (n % LB)) & 1u)) n++;
    return n;
}
static wide_t w_sar(const wide_t *a, int t)
{
    wide_t r;
    const limb_t fill = (a->w[NL - 1] >> (LB - 1)) ? (limb_t)~(limb_t)0 : 0;
    const int q = t / LB, s = t % LB;
    int i;
    for (i = 0; i < NL; i++) {
        const limb_t lo = (i + q < NL) ? a->w[i + q] : fill;
        const limb_t hi = (i + q + 1 < NL) ? a->w[i + q + 1] : fill;
        r.w[i] = s ? (limb_t)((lo >> s) | (hi << (LB - s))) : lo;
    }
    return r;
}
static wide_t w_inv(const wide_t *d) /* d odd: d*x = 1 mod 2^GATE_BITS */
{
    const wide_t two = w_i64(2);
    wide_t x = *d; /* correct to 3 bits */
    int bits;
    for (bits = 3; bits < GATE_BITS; bits *= 2) {
        wide_t t = w_mul(d, &x);
        t = w_sub(&two, &t);
        x = w_mul(&x, &t);
    }
    return x;
}

/* ---------- exact Hermitian PSD decision ---------- */
static int herm_psd(int K, gate_ws_t *ws, int which)
{
    wide_t *re = ws->re, *im = ws->im, prev = w_i64(1);
    int i, j, k;
    for (k = 0; k < K; k++) {
        const wide_t p = re[IDX(k, k)];
        const int s = w_sign(&p);
        wide_t dinv, dodd;
        int tz;
        ws->piv[which][k] = p;
        if (s < 0) return k + 1;
        if (s == 0) { /* PSD forces the whole residual column to vanish */
            for (i = k + 1; i < K; i++)
                if (w_sign(&re[IDX(i, k)]) || w_sign(&im[IDX(i, k)])) return k + 1;
            continue;
        }
        tz = w_ctz(&prev);
        dodd = w_sar(&prev, tz);
        dinv = w_inv(&dodd);
        for (i = K - 1; i > k; i--)
            for (j = i; j > k; j--) {
                const wide_t *a = &re[IDX(i, k)], *b = &im[IDX(i, k)];
                const wide_t *c = &re[IDX(j, k)], *d = &im[IDX(j, k)];
                wide_t x, y, u;
                x = w_mul(&p, &re[IDX(i, j)]);
                u = w_mul(a, c); x = w_sub(&x, &u);
                u = w_mul(b, d); x = w_sub(&x, &u);
                y = w_mul(&p, &im[IDX(i, j)]);
                u = w_mul(b, c); y = w_sub(&y, &u);
                u = w_mul(a, d); y = w_add(&y, &u);
                x = w_sar(&x, tz); re[IDX(i, j)] = w_mul(&x, &dinv);
                y = w_sar(&y, tz); im[IDX(i, j)] = w_mul(&y, &dinv);
            }
        prev = p;
    }
    return 0;
}

static uint64_t gcd64(uint64_t a, uint64_t b)
{
    while (b) { const uint64_t t = a % b; a = b; b = t; }
    return a;
}
static int z_ok(const gate_z_t *z)
{
    return z->re >= -GATE_ZMAX && z->re <= GATE_ZMAX && z->im >= -GATE_ZMAX && z->im <= GATE_ZMAX;
}

unsigned gate_passive_rc(int K, const uint32_t *w, const gate_z_t *z, uint32_t tol, gate_ws_t *ws)
{
    uint64_t L = 1;
    unsigned flags = GATE_OK;
    int j, k;
    ws->stage[0] = ws->stage[1] = 0;
    if (K < 2 || K > GATE_KMAX || tol > GATE_TOLMAX) return GATE_RANGE;
    for (j = 0; j < K; j++)
        if (!z_ok(&z[j]) || w[j] < 1 || w[j] > GATE_WMAX || (j && w[j] <= w[j - 1])) return GATE_RANGE;
    for (j = 0; j < K; j++)
        for (k = 0; k <= j; k++) {
            const uint64_t s = (uint64_t)w[j] + w[k], m = s / gcd64(L, s);
            if (L > GATE_LMAX / m) return GATE_RANGE;
            L *= m;
        }
    for (j = 0; j < K; j++) /* L*P1 */
        for (k = 0; k <= j; k++) {
            const wide_t c = w_i64((int64_t)(L / ((uint64_t)w[j] + w[k])));
            const wide_t a = w_i64(-((int64_t)z[j].im + z[k].im));
            const wide_t b = w_i64((int64_t)z[j].re - z[k].re);
            ws->re[IDX(j, k)] = w_mul(&c, &a);
            ws->im[IDX(j, k)] = w_mul(&c, &b);
        }
    for (j = 0; j < K; j++)
        for (k = 0; k < K; k++) {
            const wide_t c = w_i64((int64_t)(L / ((uint64_t)w[j] + w[k])));
            const wide_t t = w_i64(2 * (int64_t)tol);
            const wide_t u = w_mul(&c, &t);
            ws->re[IDX(j, j)] = w_add(&ws->re[IDX(j, j)], &u);
        }
    ws->stage[0] = herm_psd(K, ws, 0);
    if (ws->stage[0]) flags |= GATE_P1;
    for (j = 0; j < K; j++) /* L*P2 */
        for (k = 0; k <= j; k++) {
            const wide_t c = w_i64((int64_t)(L / ((uint64_t)w[j] + w[k])));
            const wide_t a = w_i64((int64_t)w[j] * z[j].re + (int64_t)w[k] * z[k].re);
            const wide_t b = w_i64((int64_t)w[j] * z[j].im - (int64_t)w[k] * z[k].im);
            ws->re[IDX(j, k)] = w_mul(&c, &a);
            ws->im[IDX(j, k)] = w_mul(&c, &b);
        }
    for (j = 0; j < K; j++) {
        const wide_t c = w_i64((int64_t)L), t = w_i64((int64_t)K * (int64_t)tol);
        const wide_t u = w_mul(&c, &t);
        ws->re[IDX(j, j)] = w_add(&ws->re[IDX(j, j)], &u);
    }
    ws->stage[1] = herm_psd(K, ws, 1);
    if (ws->stage[1]) flags |= GATE_P2;
    return flags;
}

/* ---------- reciprocity: m = {M12, M23, M31, M21, M32, M13} ---------- */
typedef struct { wide_t re, im; } cwide_t;
static cwide_t c_mul(const cwide_t *a, const cwide_t *b)
{
    cwide_t r;
    wide_t t, u;
    t = w_mul(&a->re, &b->re); u = w_mul(&a->im, &b->im); r.re = w_sub(&t, &u);
    t = w_mul(&a->re, &b->im); u = w_mul(&a->im, &b->re); r.im = w_add(&t, &u);
    return r;
}
static cwide_t c_z(const gate_z_t *z)
{
    cwide_t r;
    r.re = w_i64(z->re);
    r.im = w_i64(z->im);
    return r;
}
static int c_far(const cwide_t *a, const cwide_t *b, const wide_t *t) /* |a-b| > t */
{
    wide_t x = w_sub(&a->re, &b->re), y = w_sub(&a->im, &b->im), s;
    x = w_mul(&x, &x); y = w_mul(&y, &y); x = w_add(&x, &y);
    s = w_mul(t, t); x = w_sub(&x, &s);
    return w_sign(&x) > 0;
}
unsigned gate_reciprocity(const gate_z_t m[6], uint32_t tol)
{
    static const int partner[3] = {3, 4, 5};
    cwide_t c[6], f, g;
    wide_t t, u, b3;
    int64_t B = 0;
    unsigned flags = GATE_OK;
    int i;
    if (tol > GATE_TOLMAX) return GATE_RANGE;
    for (i = 0; i < 6; i++) {
        int64_t a, b;
        if (!z_ok(&m[i])) return GATE_RANGE;
        a = m[i].re < 0 ? -(int64_t)m[i].re : m[i].re;
        b = m[i].im < 0 ? -(int64_t)m[i].im : m[i].im;
        if (a + b > B) B = a + b;
        c[i] = c_z(&m[i]);
    }
    t = w_i64(2 * (int64_t)tol);
    for (i = 0; i < 3; i++)
        if (c_far(&c[i], &c[partner[i]], &t)) flags |= GATE_PAIR;
    f = c_mul(&c[0], &c[1]); f = c_mul(&f, &c[2]);
    g = c_mul(&c[3], &c[4]); g = c_mul(&g, &c[5]);
    u = w_i64(B); b3 = w_mul(&u, &u); b3 = w_mul(&b3, &u);
    u = w_i64(B + (int64_t)tol); t = w_mul(&u, &u); t = w_mul(&t, &u);
    t = w_sub(&t, &b3); t = w_add(&t, &t); /* 2((B+tol)^3 - B^3) */
    if (c_far(&f, &g, &t)) flags |= GATE_CYCLE;
    return flags;
}

#ifndef GATE_NO_MAIN
#include <inttypes.h>
#include <stdio.h>
static void put_hex(const wide_t *a)
{
    const wide_t zero = w_i64(0);
    const int neg = w_sign(a) < 0;
    const wide_t m = neg ? w_sub(&zero, a) : *a;
    int i, on = 0;
    putchar(' ');
    if (neg) putchar('-');
    for (i = GATE_BITS / 4 - 1; i >= 0; i--) {
        const unsigned d = (unsigned)((m.w[i * 4 / LB] >> (i * 4 % LB)) & 15u);
        if (d || on || i == 0) { putchar("0123456789abcdef"[d]); on = 1; }
    }
}
/* stdin records:  S K tol w_1..w_K re_1 im_1 .. re_K im_K   |   R tol re im (x6) */
int main(void)
{
    static gate_ws_t ws;
    char tag;
    while (scanf(" %c", &tag) == 1) {
        gate_z_t z[GATE_KMAX < 6 ? 6 : GATE_KMAX]; /* R records carry six values */
        uint32_t w[GATE_KMAX], tol;
        int K = 6, j, q;
        if (tag == 'S' && (scanf("%d", &K) != 1 || K < 1 || K > GATE_KMAX)) return 2;
        if (tag != 'S' && tag != 'R') return 2;
        if (scanf("%" SCNu32, &tol) != 1) return 2;
        if (tag == 'S')
            for (j = 0; j < K; j++)
                if (scanf("%" SCNu32, &w[j]) != 1) return 2;
        for (j = 0; j < K; j++)
            if (scanf("%" SCNd32 " %" SCNd32, &z[j].re, &z[j].im) != 2) return 2;
        if (tag == 'R') {
            printf("R %u\n", gate_reciprocity(z, tol));
            continue;
        }
        {
            const unsigned f = gate_passive_rc(K, w, z, tol, &ws);
            printf("S %u", f);
            if (!(f & GATE_RANGE))
                for (q = 0; q < 2; q++) {
                    printf(" | %d", ws.stage[q]);
                    for (j = 0; j < (ws.stage[q] ? ws.stage[q] : K); j++) put_hex(&ws.piv[q][j]);
                }
            putchar('\n');
        }
    }
    return 0;
}
#endif
