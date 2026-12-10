/* Exact solver for the (m,n,k)-game: two players alternately place stones on an m-by-n board,
   the first to get k in a row (horizontal, vertical or diagonal) wins; a full board is a draw.
   Negamax over values {-1, 0, +1} (loss / draw / win for the side to move) with alpha-beta,
   a Zobrist transposition table, and three sound reductions:
     * if the side to move can complete a line, it wins;
     * if the opponent has two different completing cells, the side to move loses;
       if it has one, that cell is the only move;
     * a cell that lies in no line still open for either player is "dead": a stone there is a
       pass, and an extra stone never hurts its owner in this game, so dead cells are skipped
       while any live cell exists; with no open line left the game is a draw.
   Usage: ./mnk_solve m n k   ->  prints the value for the first player. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define MAXC 256
#define MAXL 2048
static int M, N, K, C, L, WEAK;  /* WEAK: only the first player (0) can win; a weak draw implies a draw */
static int line_cells[MAXL][16];
static int cell_lines[MAXC][64], ncl[MAXC];
static int cnt[2][MAXL];          /* stones of each player in each line */
static signed char board[MAXC];   /* -1 empty, 0/1 player */
static uint64_t zob[2][MAXC], hsh;
static int NS, sym[8][MAXC];        /* board symmetries as cell permutations */
static uint64_t hs[8];               /* hash of the position under each symmetry */
static long long nodes;

typedef struct { uint64_t key; signed char lo, hi; } TT;
static TT *tt; static uint64_t ttmask;

static uint64_t rnd(void) { static uint64_t s = 0x9E3779B97F4A7C15ULL; s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }

static void rehash(void) { hsh = hs[0]; for (int t = 1; t < NS; t++) if (hs[t] < hsh) hsh = hs[t]; }
static void place(int c, int p) { board[c] = p; for (int t = 0; t < NS; t++) hs[t] ^= zob[p][sym[t][c]]; rehash(); for (int i = 0; i < ncl[c]; i++) cnt[p][cell_lines[c][i]]++; }
static void undo(int c, int p)  { board[c] = -1; for (int t = 0; t < NS; t++) hs[t] ^= zob[p][sym[t][c]]; rehash(); for (int i = 0; i < ncl[c]; i++) cnt[p][cell_lines[c][i]]--; }

/* empty cells completing a line for player p; returns how many distinct (up to 2) */
static int completing(int p, int *first) {
    int found = -1;
    for (int l = 0; l < L; l++) if (cnt[p][l] == K - 1 && cnt[!p][l] == 0) {
        for (int j = 0; j < K; j++) { int c = line_cells[l][j]; if (board[c] < 0) {
            if (found < 0) found = c; else if (c != found) { *first = found; return 2; } } }
    }
    *first = found; return found >= 0;
}


/* Pairing certificate (Hales-Jewett style): if every line with no stone of blk can be given two
   empty cells of its own, disjoint from every other line's, then blk can always answer att's
   stone in such a pair with the other cell of the pair, so att never completes a line, whoever
   is to move. Checked by bipartite b-matching (lines need 2, cells give 1). */
static int ol[MAXL], nol, owner[MAXC], vis[MAXC], stamp;
static int augment(int li) {
    int l = ol[li];
    for (int j = 0; j < K; j++) { int c = line_cells[l][j];
        if (board[c] >= 0 || vis[c] == stamp) continue;
        vis[c] = stamp;
        if (owner[c] < 0 || augment(owner[c])) { owner[c] = li; return 1; } }
    return 0;
}
static long long pair_calls, pair_hits;
static int pairing(int att, int empties) {
    int blk = !att; nol = 0;
    for (int l = 0; l < L; l++) if (cnt[blk][l] == 0) { if (K - cnt[att][l] < 2) return 0; ol[nol++] = l; }
    if (2 * nol > empties) return 0;
    pair_calls++;
    for (int c = 0; c < C; c++) owner[c] = -1;
    for (int i = 0; i < nol; i++) for (int r = 0; r < 2; r++) { stamp++; if (!augment(i)) return 0; }
    pair_hits++;
    return 1;
}


/* Optional move ordering by the Gumbel-trained policy net (mnk_gumbel.py --export).
   Only used at nodes within NETD plies of the root, where ordering matters most. */
static int NL, co[16], ci[16], kh[16]; static float *Wt[16], *Bs[16];
static int NETD; static float NETW = 1000; static long long net_calls;  /* score = heuristic + NETW * logit */
static int load_net(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return 0;
    if (fread(&NL, 4, 1, f) != 1) return 0;
    for (int i = 0; i < NL; i++) { int sh[4]; if (fread(sh, 4, 4, f) != 4) return 0;
        co[i] = sh[0]; ci[i] = sh[1]; kh[i] = sh[2];
        size_t nw = (size_t)sh[0] * sh[1] * sh[2] * sh[3];
        Wt[i] = malloc(nw * 4); Bs[i] = malloc(sh[0] * 4);
        if (fread(Wt[i], 4, nw, f) != nw || fread(Bs[i], 4, sh[0], f) != (size_t)sh[0]) return 0; }
    fclose(f); return 1;
}
static void conv(int l, const float *in, float *out) {   /* same padding, zero outside the board */
    int k = kh[l], pd = k / 2;
    for (int o = 0; o < co[l]; o++) for (int r = 0; r < M; r++) for (int c = 0; c < N; c++) {
        float s = Bs[l][o];
        for (int i = 0; i < ci[l]; i++) for (int a = 0; a < k; a++) { int rr = r + a - pd; if (rr < 0 || rr >= M) continue;
            for (int b = 0; b < k; b++) { int cc = c + b - pd; if (cc < 0 || cc >= N) continue;
                s += Wt[l][((o * ci[l] + i) * k + a) * k + b] * in[(i * M + rr) * N + cc]; } }
        out[(o * M + r) * N + c] = s; }
}
static void net_logits(int p, float *logit) {
    static float x[4 * MAXC], h[64 * MAXC], t[64 * MAXC];
    net_calls++;
    for (int c = 0; c < C; c++) { x[c] = board[c] == p; x[C + c] = board[c] == !p; x[2 * C + c] = 1; x[3 * C + c] = K / 10.0f; }
    conv(0, x, h); for (int i = 0; i < co[0] * C; i++) if (h[i] < 0) h[i] = 0;
    for (int l = 1; l < NL - 1; l++) { conv(l, h, t);
        int res = (l - 1) % 2;   /* body index i = l - 1; odd i adds the skip connection */
        for (int i = 0; i < co[l] * C; i++) { float v = t[i] > 0 ? t[i] : 0; h[i] = res ? v + h[i] : v; } }
    conv(NL - 1, h, logit);
}

static int solve(int p, int empties, int alpha, int beta) {
    nodes++;
    int c1;
    if ((!WEAK || p == 0) && completing(p, &c1)) return 1;
    if (empties == 0) return 0;
    int oc = -1, no = (!WEAK || p == 1) ? completing(!p, &oc) : 0;
    if (no == 2) return -1;
    if (beta > 0 && (WEAK && p == 1 ? 1 : pairing(p, empties))) { beta = 0; if (alpha >= 0) return 0; }   /* p cannot win */
    if (alpha < 0 && (WEAK && p == 0 ? 1 : pairing(!p, empties))) { alpha = 0; if (beta <= 0) return 0; } /* p cannot lose */
    TT *e = &tt[hsh & ttmask];
    if (e->key == hsh) {
        if (e->lo >= beta) return e->lo;
        if (e->hi <= alpha) return e->hi;
        if (e->lo == e->hi) return e->lo;
        if (e->lo > alpha) alpha = e->lo;
        if (e->hi < beta) beta = e->hi;
    }
    int a0 = alpha, b0 = beta;
    int moves[MAXC], sc[MAXC], nm = 0;
    if (no == 1) { moves[nm] = oc; sc[nm++] = 0; }
    else {
        for (int c = 0; c < C; c++) if (board[c] < 0) {
            int s = 0, live = 0;
            for (int i = 0; i < ncl[c]; i++) { int l = cell_lines[c][i];
                if (cnt[!p][l] == 0 && (!WEAK || p == 0)) { live = 1; s += 1 + 4 * cnt[p][l] * cnt[p][l]; }
                if (cnt[p][l] == 0 && (!WEAK || p == 1)) { live = 1; s += 1 + 3 * cnt[!p][l] * cnt[!p][l]; } }
            if (live) { moves[nm] = c; sc[nm++] = s; }
        }
        if (nm == 0) return 0;  /* no open line for anyone */
        if (NL && C - empties < NETD) { float lg[MAXC]; net_logits(p, lg);
            for (int i = 0; i < nm; i++) sc[i] += (int)(lg[moves[i]] * NETW);
            for (int i = 1; i < nm; i++) { int m = moves[i], s = sc[i], j = i;
                while (j > 0 && sc[j - 1] < s) { moves[j] = moves[j - 1]; sc[j] = sc[j - 1]; j--; }
                moves[j] = m; sc[j] = s; } }
        for (int i = 1; i < nm; i++) { int m = moves[i], s = sc[i], j = i;
            while (j > 0 && sc[j - 1] < s) { moves[j] = moves[j - 1]; sc[j] = sc[j - 1]; j--; }
            moves[j] = m; sc[j] = s; }
    }
    int best = -2;
    for (int i = 0; i < nm; i++) {
        place(moves[i], p);
        int v = -solve(!p, empties - 1, -beta, -alpha);
        undo(moves[i], p);
        if (v > best) best = v;
        if (best > alpha) alpha = best;
        if (alpha >= beta) break;
    }
    /* store bounds */
    if (e->key != hsh) { e->key = hsh; e->lo = -1; e->hi = 1; }
    if (best <= a0) { if (best < e->hi) e->hi = best; }
    else if (best >= b0) { if (best > e->lo) e->lo = best; }
    else { e->lo = e->hi = best; }
    return best;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s m n k [tt_log2] [weak] [net.bin depth [weight]]\n", argv[0]); return 1; }
    M = atoi(argv[1]); N = atoi(argv[2]); K = atoi(argv[3]);
    int tl = argc > 4 ? atoi(argv[4]) : 25;
    WEAK = argc > 5 ? atoi(argv[5]) : 0;
    if (argc > 8) NETW = atof(argv[8]);
    if (argc > 7) { NETD = atoi(argv[7]); if (!load_net(argv[6])) { fprintf(stderr, "cannot load net %s\n", argv[6]); return 1; } }
    C = M * N;
    int d[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
    for (int r = 0; r < M; r++) for (int c = 0; c < N; c++) for (int t = 0; t < 4; t++) {
        int er = r + d[t][0] * (K - 1), ec = c + d[t][1] * (K - 1);
        if (er < 0 || er >= M || ec < 0 || ec >= N) continue;
        for (int j = 0; j < K; j++) { int cc = (r + d[t][0] * j) * N + c + d[t][1] * j;
            line_cells[L][j] = cc; cell_lines[cc][ncl[cc]++] = L; }
        L++;
    }
    for (int c = 0; c < C; c++) { board[c] = -1; zob[0][c] = rnd(); zob[1][c] = rnd(); }
    { uint64_t h0 = rnd() | 1;  /* nonzero, so an empty table slot (key 0) never matches */
      NS = 0;
      for (int t = 0; t < 8; t++) {
          int tr = t & 4; if (tr && M != N) continue;   /* transposes only on square boards */
          for (int r = 0; r < M; r++) for (int c = 0; c < N; c++) {
              int rr = (t & 1) ? M - 1 - r : r, cc = (t & 2) ? N - 1 - c : c;
              sym[NS][r * N + c] = tr ? cc * N + rr : rr * N + cc; }
          hs[NS++] = h0; }
      hsh = h0; }
    ttmask = (1ULL << tl) - 1; tt = calloc(1ULL << tl, sizeof(TT));
    clock_t t0 = clock();
    int v = solve(0, C, -1, 1);
    printf("%s(%d,%d,%d): %s  nodes=%lld  pairing %lld/%lld  syms=%d  net_calls=%lld  %.1fs\n", WEAK ? "weak " : "", M, N, K, v > 0 ? "first player wins" : v < 0 ? "second player wins" : "draw",
           nodes, pair_hits, pair_calls, NS, net_calls, (double)(clock() - t0) / CLOCKS_PER_SEC);
    return 0;
}
