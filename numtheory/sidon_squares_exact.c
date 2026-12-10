/* Erdős #773: exact size of the largest Sidon subset of {1^2, 2^2, ..., N^2}.
   Sidon (as in formal-conjectures): a + b = c + d with a, b, c, d in A forces {a, b} = {c, d};
   a = b is allowed, so 2x^2 = y^2 + z^2 is a conflict too.
   Branch and bound over x = N, N-1, ..., 1 with the set of used pairwise sums.
   Usage: ./sidon_squares_exact Nmax   (prints N, best size, one optimal set) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int N, best, cur[512], bestset[512], ncur;
static long long sq[512];
static unsigned char *used;
static long long nodes;

static void dfs(int x) {
    nodes++;
    if (ncur > best) { best = ncur; memcpy(bestset, cur, sizeof(int) * ncur); }
    if (x < 1 || ncur + x <= best) return;
    /* include x if every new sum x^2 + a^2 (a in A, and a = x) is unused */
    int ok = !used[2 * sq[x]];
    for (int i = 0; ok && i < ncur; i++) if (used[sq[x] + sq[cur[i]]]) ok = 0;
    if (ok) {
        used[2 * sq[x]] = 1;
        for (int i = 0; i < ncur; i++) used[sq[x] + sq[cur[i]]] = 1;
        cur[ncur++] = x;
        dfs(x - 1);
        ncur--;
        for (int i = 0; i < ncur; i++) used[sq[x] + sq[cur[i]]] = 0;
        used[2 * sq[x]] = 0;
    }
    dfs(x - 1);
}

int main(int argc, char **argv) {
    int nmax = argc > 1 ? atoi(argv[1]) : 30;
    int prev = 0;
    for (N = 1; N <= nmax; N++) {
        for (int i = 1; i <= N; i++) sq[i] = (long long)i * i;
        used = calloc(2 * sq[N] + 1, 1);
        best = prev; /* F(N) >= F(N-1): start the bound there, keep the old set */
        ncur = 0; nodes = 0;
        dfs(N);
        prev = best;
        printf("N=%d  max=%d  nodes=%lld  set:", N, best, nodes);
        for (int i = best - 1; i >= 0; i--) printf(" %d", bestset[i]);
        printf("\n");
        fflush(stdout);
        free(used);
    }
    return 0;
}
