/* Erdős #773: large Sidon subsets of {1^2, ..., N^2} by simulated annealing (lower bounds).
   Constraint: for every sum s with two or more representations s = x^2 + y^2 (x <= y, x = y allowed),
   at most one of those pairs may lie inside A. Violations V = sum_s max(0, pairs_in_A(s) - 1).
   Move: flip one x in/out of A; objective |A| - lambda * V; keeps the best set with V = 0.
   Every reported set is re-checked from scratch (all pairwise sums distinct).
   Usage: ./sidon_squares_sa N seconds seed  ->  prints best size and the set */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

typedef struct { unsigned long long s; int x, y; } Pair;
static int cmp(const void *a, const void *b) {
    unsigned long long u = ((const Pair *)a)->s, v = ((const Pair *)b)->s;
    return u < v ? -1 : u > v;
}
static unsigned long long rng = 88172645463325252ULL;
static inline unsigned long long xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static inline double ur(void) { return (xr() >> 11) * (1.0 / 9007199254740992.0); }

static int verify(int N, const char *in) {  /* exact Sidon check of the set */
    int k = 0; for (int i = 1; i <= N; i++) k += in[i];
    long long m = (long long)k * (k + 1) / 2, t = 0;
    unsigned long long *s = malloc(sizeof(unsigned long long) * (m ? m : 1));
    for (int i = 1; i <= N; i++) if (in[i]) for (int j = i; j <= N; j++) if (in[j])
        s[t++] = (unsigned long long)i * i + (unsigned long long)j * j;
    for (long long a = 1; a < t; a++) { /* insertion-free: sort then scan */ }
    qsort(s, t, sizeof *s, (int (*)(const void *, const void *))cmp);  /* first field compare works */
    int ok = 1; for (long long a = 1; a < t; a++) if (s[a] == s[a - 1]) ok = 0;
    free(s); return ok;
}

int main(int argc, char **argv) {
    int N = argc > 1 ? atoi(argv[1]) : 100;
    double secs = argc > 2 ? atof(argv[2]) : 10;
    rng ^= (unsigned long long)(argc > 3 ? atoll(argv[3]) : 1) * 0x9E3779B97F4A7C15ULL;
    long long P = (long long)N * (N + 1) / 2;
    Pair *pr = malloc(sizeof(Pair) * P);
    long long t = 0;
    for (int x = 1; x <= N; x++) for (int y = x; y <= N; y++)
        { pr[t].s = (unsigned long long)x * x + (unsigned long long)y * y; pr[t].x = x; pr[t].y = y; t++; }
    qsort(pr, P, sizeof(Pair), cmp);
    /* groups of size >= 2; per element list of (group, partner) */
    int *deg = calloc(N + 1, sizeof(int)); long long G = 0;
    for (long long a = 0; a < P;) { long long b = a; while (b < P && pr[b].s == pr[a].s) b++;
        if (b - a >= 2) { G++; for (long long c = a; c < b; c++) { deg[pr[c].x]++; if (pr[c].y != pr[c].x) deg[pr[c].y]++; } }
        a = b; }
    int **lg = malloc(sizeof(int *) * (N + 1)), **lp = malloc(sizeof(int *) * (N + 1)), *fill = calloc(N + 1, sizeof(int));
    for (int x = 1; x <= N; x++) { lg[x] = malloc(sizeof(int) * (deg[x] + 1)); lp[x] = malloc(sizeof(int) * (deg[x] + 1)); }
    long long g = 0;
    for (long long a = 0; a < P;) { long long b = a; while (b < P && pr[b].s == pr[a].s) b++;
        if (b - a >= 2) { for (long long c = a; c < b; c++) { int x = pr[c].x, y = pr[c].y;
            lg[x][fill[x]] = g; lp[x][fill[x]++] = y; if (y != x) { lg[y][fill[y]] = g; lp[y][fill[y]++] = x; } } g++; }
        a = b; }
    free(pr);
    int *cnt = calloc(G + 1, sizeof(int));
    char *in = calloc(N + 1, 1), *best = calloc(N + 1, 1);
    int size = 0, bestsize = 0; long long V = 0;
    double lambda = 1.5, T0 = 0.6, T1 = 0.05;
    clock_t start = clock(); long long it = 0; double T = T0;
    while (1) {
        if ((it & 4095) == 0) { double el = (double)(clock() - start) / CLOCKS_PER_SEC; if (el > secs) break;
            T = T0 * pow(T1 / T0, fmod(el, secs / 4) / (secs / 4)); }  /* 4 cooling cycles */
        it++;
        int x = 1 + xr() % N;
        long long dV = 0;
        if (!in[x]) { for (int i = 0; i < deg[x]; i++) { int y = lp[x][i]; if (y == x || in[y]) dV += cnt[lg[x][i]] >= 1; } }
        else        { for (int i = 0; i < deg[x]; i++) { int y = lp[x][i]; if (y == x || in[y]) dV -= cnt[lg[x][i]] >= 2; } }
        double df = (in[x] ? -1 : 1) - lambda * dV;
        if (df >= 0 || ur() < exp(df / T)) {
            int add = !in[x];
            for (int i = 0; i < deg[x]; i++) { int y = lp[x][i]; if (y == x || in[y]) cnt[lg[x][i]] += add ? 1 : -1; }
            in[x] = add; size += add ? 1 : -1; V += dV;
            if (V == 0 && size > bestsize) { bestsize = size; memcpy(best, in, N + 1); }
        }
    }
    int ok = verify(N, best);
    printf("N=%d best=%d verified=%s iters=%lld set:", N, bestsize, ok ? "yes" : "NO", it);
    for (int i = 1; i <= N; i++) if (best[i]) printf(" %d", i);
    printf("\n");
    return 0;
}
