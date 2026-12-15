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
static int M, N, K, C, L, WEAK;
static int ES = 0, ESORD = 0; static long long es_hits = 0;   /* ES=1: Erdos-Selfridge breaker-win cutoff in weak mode */  /* WEAK: only the first player (0) can win; a weak draw implies a draw */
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
/* hot[q] = number of lines with K-1 stones of q and none of the other player, kept up to date by
   place/undo, so completing() can answer "none" without scanning every line */
static int hot[2];
#define OPENKM1(q, l) (cnt[q][l] == K - 1 && cnt[!(q)][l] == 0)
static int hl[2][MAXL], hpos[2][MAXL];   /* the hot lines themselves (unordered list + index) */
static inline void hot_upd(int l, int w0, int w1) {
    int n0 = OPENKM1(0, l), n1 = OPENKM1(1, l);
    if (n0 != w0) { if (n0) { hpos[0][l] = hot[0]; hl[0][hot[0]++] = l; } else { int i = hpos[0][l], m = hl[0][--hot[0]]; hl[0][i] = m; hpos[0][m] = i; } }
    if (n1 != w1) { if (n1) { hpos[1][l] = hot[1]; hl[1][hot[1]++] = l; } else { int i = hpos[1][l], m = hl[1][--hot[1]]; hl[1][i] = m; hpos[1][m] = i; } }
}
static inline void place_nh(int c, int p) { board[c] = p;
    for (int i = 0; i < ncl[c]; i++) { int l = cell_lines[c][i]; int w0 = OPENKM1(0, l), w1 = OPENKM1(1, l); cnt[p][l]++; hot_upd(l, w0, w1); } }
static inline void undo_nh(int c, int p) { board[c] = -1;
    for (int i = 0; i < ncl[c]; i++) { int l = cell_lines[c][i]; int w0 = OPENKM1(0, l), w1 = OPENKM1(1, l); cnt[p][l]--; hot_upd(l, w0, w1); } }
static void place(int c, int p) { for (int t = 0; t < NS; t++) hs[t] ^= zob[p][sym[t][c]]; rehash(); place_nh(c, p); }
static void undo(int c, int p)  { for (int t = 0; t < NS; t++) hs[t] ^= zob[p][sym[t][c]]; rehash(); undo_nh(c, p); }

/* empty cells completing a line for player p; returns how many distinct (up to 2) */
static int completing(int p, int *first) {
    if (!hot[p]) { *first = -1; return 0; }
    int found = -1;
    for (int h = 0; h < hot[p]; h++) { int l = hl[p][h];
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

/* VCF (victory by continuous fours): p, to move, with no completing cell of its own and none
   of the opponent, plays stones that each create exactly one completing cell (a "four"), the
   opponent's reply is forced to that cell, and p wins once a stone creates two completing cells.
   A line of the forced sequence is abandoned when the opponent's forced stone gives the opponent
   a completing cell (unless the opponent cannot win, in the weak game). Sound: a found sequence
   is a forced win. Depth-limited by VCFD four-moves. */
static int VCFD = 0; static long long vcf_calls, vcf_hits;
static int vcf_win_move = -1;   /* first four of the last VCF found (for proof-tree extraction) */
/* the whole winning sequence of the last VCF found: p's fours vcf_seq[0..vcf_len-1]
   (call with depth == vcf_top; each level writes its own four on the way back up) */
static int vcf_top = 0, vcf_seq[64], vcf_len = 0;
static long long vcf_budget, VCFN = 20000;   /* four-moves per top-level VCF call (VCF_NODES); running out = "not found" */
static int vcf(int p, int depth) {
    if (depth <= 0 || --vcf_budget < 0) return 0;
    static unsigned char tried[64][MAXC];
    unsigned char *tr = tried[depth & 63]; memset(tr, 0, C);
    for (int l = 0; l < L; l++) if (cnt[p][l] == K - 2 && cnt[!p][l] == 0)
        for (int j = 0; j < K; j++) { int c = line_cells[l][j];
            if (board[c] >= 0 || tr[c]) continue; tr[c] = 1;
            place_nh(c, p);
            int f, n = completing(p, &f), win = 0;
            if (n == 2) { win = 1; vcf_len = vcf_top - depth + 1; }
            else if (n == 1) {
                place_nh(f, !p);
                int g; int opp = WEAK ? 0 : completing(!p, &g);
                if (!opp) win = vcf(p, depth - 1);
                undo_nh(f, !p);
            }
            undo_nh(c, p);
            if (win) { vcf_win_move = c;   /* the outermost level writes last: its first four */
                       if (vcf_top - depth >= 0 && vcf_top - depth < 64) vcf_seq[vcf_top - depth] = c;
                       return 1; }
        }
    return 0;
}

/* Erdos-Selfridge family of breaker-win (weak draw) tests; 1 = player 0 can never complete a line.
   Used by both alpha-beta (solve) and df-pn (dfpn_leaf_compute). */
static int es_cut(int p) {   /* Erdos-Selfridge: maker = player 0, breaker = player 1 (the weak game is maker-breaker).
                           S = sum over lines with no breaker stone of 2^(maker stones) = 2^K * sum 2^-(cells still needed).
                           Breaker wins (weak draw) if sum < 1/2 with maker to move, < 1 with breaker to move. */
        long long S = 0, lim = p == 0 ? (1LL << (K - 1)) : (1LL << K);
        for (int l = 0; l < L; l++) if (cnt[1][l] == 0) S += 1LL << cnt[0][l];
        if (S < lim) return 1;
        if (ES >= 2) {   /* the same criterion one move ahead: a cell's weight g(c) = sum over its breaker-free lines of 2^(maker stones) */
            long long gmax = 0;
            for (int c = 0; c < C; c++) if (board[c] < 0) {
                long long g = 0;
                for (int i = 0; i < ncl[c]; i++) { int l = cell_lines[c][i]; if (cnt[1][l] == 0) g += 1LL << cnt[0][l]; }
                if (g > gmax) gmax = g;
            }
            /* maker to move: every maker move c gives S + g(c) <= S + gmax with breaker to move -> need < 2^K.
               breaker to move: its best move removes gmax, leaving S - gmax with maker to move -> need < 2^(K-1). */
            if (p == 0 ? S + gmax < (1LL << K) : S - gmax < (1LL << (K - 1))) return 1;
        }
        if (ES >= 3) {   /* split the breaker-free lines into components that share no empty cell (a maker-breaker
                            sum): breaker answers every maker move inside the same component, so if each component
                            alone has potential < 2^(K-1) with maker moving first there, breaker wins the whole game */
            static int par[MAXC]; static long long cs[MAXC];
            for (int c = 0; c < C; c++) { par[c] = c; cs[c] = 0; }
            static int anchor[MAXL]; int nl = 0;
            for (int l = 0; l < L; l++) if (cnt[1][l] == 0) {
                int first = -1;
                for (int j = 0; j < K; j++) { int c = line_cells[l][j]; if (board[c] >= 0) continue;
                    int a = c; while (par[a] != a) a = par[a] = par[par[a]];
                    if (first < 0) first = a; else if (a != first) { par[a] = first; } }
                anchor[nl++] = first;   /* -1 cannot happen: a full breaker-free line is a maker five */
            }
            int ok = 1, k2 = 0;
            for (int l = 0; l < L && ok; l++) if (cnt[1][l] == 0) {
                int a = anchor[k2++]; if (a < 0) { ok = 0; break; }
                while (par[a] != a) a = par[a];
                cs[a] += 1LL << cnt[0][l];
                if (cs[a] >= (1LL << (K - 1))) ok = 0;
            }
            if (ok) return 1;
        }
        return 0;
}

static int solve(int p, int empties, int alpha, int beta) {
    nodes++;
    int c1;
    if ((!WEAK || p == 0) && completing(p, &c1)) return 1;
    if (empties == 0) return 0;
    int oc = -1, no = (!WEAK || p == 1) ? completing(!p, &oc) : 0;
    if (no == 2) return -1;
    if (VCFD && no == 0 && beta > 0 && (!WEAK || p == 0)) {   /* tried after the TT would miss nothing: VCF result is exact */
        vcf_calls++; vcf_budget = VCFN; if (vcf(p, VCFD)) { vcf_hits++; return 1; } }
    if (WEAK && ES && es_cut(p)) { es_hits++; return 0; }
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
                if (cnt[p][l] == 0 && (!WEAK || p == 1)) { live = 1;
                    /* ESORD: breaker orders by the Erdos-Selfridge potential it removes, sum 2^(maker stones) */
                    s += (WEAK && ESORD) ? (1 << (2 * cnt[!p][l])) : 1 + 3 * cnt[!p][l] * cnt[!p][l]; } }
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

/* ---------------- df-pn (Nagai 2002) ----------------
   Proves or disproves "player ATT wins" (2-valued). Stored per position as (phi, delta) from the
   view of the side to move: phi = proof number of "side to move wins the ATT question"...
   concretely, at an ATT-to-move node phi = pn, delta = dn; at the other side's node phi = dn,
   delta = pn. Rules: phi(n) = min delta(child), delta(n) = sum phi(child).
   Positions are a DAG (stones are only added), so there are no GHI/cycle issues; sums over
   transpositions can overestimate, which only costs time. Leaves use the same sound reductions
   as solve(): immediate wins, double threats, forced blocks, pairing, and VCF if enabled. */
#define INF 100000000u
static int ATT; static long long dfpn_nodes;
typedef struct { uint64_t key; uint32_t phi, delta; } DT;   /* delta's top bit: leaf checks done */
#define CHK 0x80000000u
static DT *dt;
static uint32_t sat(uint64_t x) { return x >= INF ? INF : (uint32_t)x; }

/* ---- threat-space reduction at the defender's nodes ----
   At a node where player 1 (defender) is to move and player 0 (ATT) has a forcing sequence
   it could play if it were its turn (a "threat": e.g. an open three, which becomes a four
   and then a double four), every defender move after which that sequence, replayed by the
   certificate checker's rules, still wins is a lost move for the defender. Only the other
   moves (the defences) need to be searched; if there is none, the defender has lost.
   This is the search-side counterpart of the X record, and it is what makes threats of
   threes (VCT) cheap: they show up as a VCF the attacker could play next. The threat found
   for an exact position is memoised (keyed by the exact-position hash, since the sequence is
   in that orientation). */
static int replay_ok(const int *seq, int n);
static int find_vcf_b(int depth, long long budget);
static int THREAT = 1;    /* env THREAT=0 turns the reduction off */
static long long threat_hits, threat_pruned, threat_closed;
#define TMEMO (1 << 20)
typedef struct { uint64_t key; signed char n; unsigned char s[24]; } TM;
static TM *tmemo;
static int threat_seq(int *seq) {
    if (!tmemo) tmemo = calloc(TMEMO, sizeof(TM));
    TM *e = &tmemo[hs[0] & (TMEMO - 1)];
    if (e->key == hs[0]) { for (int i = 0; i < e->n; i++) seq[i] = e->s[i]; return e->n > 0 ? e->n : 0; }
    int n = find_vcf_b(VCFD ? VCFD : 20, VCFN) ? vcf_len : 0;
    if (n > 24) n = 0;
    for (int i = 0; i < n; i++) { seq[i] = vcf_seq[i]; e->s[i] = (unsigned char)vcf_seq[i]; }
    e->key = hs[0]; e->n = (signed char)n;
    return n;
}

/* ---- pinned positions: wins already proven elsewhere (the shared proof database) ----
   Registered with the server command "K <id> r,c ..." (id: SHA-256 of the canonical position,
   64 hex chars). Keyed by the canonical hash, so all 8 symmetric copies hit. During search a
   pinned position is a win for player 0; during extraction it becomes "I <id> <ts> <tc>":
   include the stored certificate <id>, stored in the orientation of symmetry ts, at the
   current orientation tc. The caller (book_prove.py) inlines it before any verifier sees it. */
#define PINN (1 << 20)
typedef struct { uint64_t key; char id[65]; unsigned char ts; } PIN;
static PIN *pins; static long long pin_count, pin_hits, pin_includes;
static int canon_index(void) { int b = 0; for (int t = 1; t < NS; t++) if (hs[t] < hs[b]) b = t; return b; }
static PIN *pin_find(uint64_t k) {
    if (!pins) return NULL;
    uint64_t i = k & (PINN - 1);
    while (pins[i].key) { if (pins[i].key == k) return &pins[i]; i = (i + 1) & (PINN - 1); }
    return NULL;
}
static void pin_add(uint64_t k, const char *id, int ts) {
    if (!pins) pins = calloc(PINN, sizeof(PIN));
    if (pin_find(k) || pin_count >= PINN / 2) return;
    uint64_t i = k & (PINN - 1);
    while (pins[i].key) i = (i + 1) & (PINN - 1);
    pins[i].key = k; memcpy(pins[i].id, id, 64); pins[i].id[64] = 0; pins[i].ts = (unsigned char)ts; pin_count++;
}

/* returns 1 if ATT wins, 0 if not, -1 if not terminal (then fills moves) */
/* checked: this position was already found non-terminal, so only the move list is rebuilt
   (skips the win/pairing/VCF tests, which give the same answer for the same position) */
static int dfpn_leaf_compute(int p, int empties, int *moves, int *nm, int checked) {
    int c1, oc = -1, no;
    if (pins && ATT == 0 && pin_find(hsh)) { pin_hits++; return 1; }   /* proven before (any symmetry) */
    if (!checked) {
        if ((!WEAK || p == 0) && completing(p, &c1)) return p == ATT;
        if (empties == 0) return 0;
    }
    no = (!WEAK || p == 1) ? completing(!p, &oc) : 0;
    if (!checked) {
        if (no == 2) return (!p) == ATT;
        if (pairing(ATT, empties)) return 0;                     /* ATT can never complete a line */
        if (WEAK && ES && ATT == 0 && es_cut(p)) { es_hits++; return 0; }   /* Erdos-Selfridge: weak draw */
        if (VCFD && no == 0 && (!WEAK || p == 0)) { vcf_calls++; vcf_budget = VCFN; if (vcf(p, VCFD)) { vcf_hits++; return p == ATT; } }
    }
    *nm = 0;
    if (no == 1) { moves[(*nm)++] = oc; return -1; }
    int sc[MAXC]; float lg[MAXC]; int usenet = NL && !checked && C - empties < NETD;   /* only on first expansion: later the children are in the TT */
    if (usenet) net_logits(p, lg);   /* policy net: shifts the move rank, hence the initial delta */
    for (int c = 0; c < C; c++) if (board[c] < 0) {
        int s = usenet ? (int)(lg[c] * NETW) : 0, live = 0;
        for (int i = 0; i < ncl[c]; i++) { int l = cell_lines[c][i];
            if (cnt[!p][l] == 0 && (!WEAK || p == 0)) { live = 1; s += 1 + 4 * cnt[p][l] * cnt[p][l]; }
            if (cnt[p][l] == 0 && (!WEAK || p == 1)) { live = 1; s += 1 + 3 * cnt[!p][l] * cnt[!p][l]; } }
        if (live) { int j = (*nm)++;   /* insertion by score, best first */
            while (j > 0 && sc[j - 1] < s) { moves[j] = moves[j - 1]; sc[j] = sc[j - 1]; j--; }
            moves[j] = c; sc[j] = s; }
    }
    if (THREAT && !WEAK && ATT == 0 && p == 1 && no == 0 && *nm) {   /* defender to move, no four to block */
        int seq[24], ns = threat_seq(seq);
        if (ns) {
            int k = 0; threat_hits++;
            for (int i = 0; i < *nm; i++) {
                int w = moves[i], g;
                place(w, 1);
                int lost = completing(0, &g) || replay_ok(seq, ns);   /* attacker wins at once, or the threat still works */
                undo(w, 1);
                if (!lost) moves[k++] = w;
            }
            threat_pruned += *nm - k;
            *nm = k;
            if (!k) { threat_closed++; return 1; }   /* no defence: ATT wins */
        }
    }
    return *nm ? -1 : 0;
}

/* ---- expansion cache ----
   df-pn re-enters the same node many times; each visit rebuilt the move list (scoring, sorting)
   and, at defender nodes, re-ran the threat filter (a replay per candidate move). The final move
   list of a non-terminal node is stored here, keyed by the exact-position hash plus the
   canonical hash (128 bits together) and the attacker, and reused on re-entry.
   A wrong entry (a 128-bit collision) could only misdirect the search; every claimed win is
   still checked by the independent verifiers. env ECACHE=0 turns it off. */
static int ECACHE = 1; static long long ec_hits, ec_stores;
#define ECN (1 << 18)
typedef struct { uint64_t k1, k2; unsigned char n; unsigned char m[MAXC < 255 ? MAXC : 255]; } EC;
static EC *ectab;
static int dfpn_leaf(int p, int empties, int *moves, int *nm, int checked) {
    if (!ECACHE) return dfpn_leaf_compute(p, empties, moves, nm, checked);
    if (!ectab) ectab = calloc(ECN, sizeof(EC));
    uint64_t k1 = hs[0] ^ (ATT ? 0x5bd1e9955bd1e995ULL : 0), k2 = hsh | 1;
    EC *e = &ectab[k1 & (ECN - 1)];
    if (checked && e->k1 == k1 && e->k2 == k2) {   /* known non-terminal node: its move list */
        ec_hits++; *nm = e->n;
        for (int i = 0; i < e->n; i++) moves[i] = e->m[i];
        return -1;
    }
    int r = dfpn_leaf_compute(p, empties, moves, nm, checked);
    if (r == -1 && *nm <= 255) {
        e->k1 = k1; e->k2 = k2; e->n = (unsigned char)*nm; ec_stores++;
        for (int i = 0; i < *nm; i++) e->m[i] = (unsigned char)moves[i];
    }
    return r;
}

static DT *dt_get(void) { return &dt[hsh & ttmask]; }
/* unexplored child: phi = 1, delta grows with its rank in the heuristic move order, so the
   parent (which follows the child of least delta) tries well-ordered moves first */
static int DFR = 2;   /* DFPN_RANK: delta = 1 + rank / DFR; 0 = plain (1, 1) */
static void lookup_key(uint64_t key, int rank, uint32_t *phi, uint32_t *delta) {
    DT *e = &dt[key & ttmask];
    if (e->key == key) { *phi = e->phi; *delta = e->delta & ~CHK; }
    else { *phi = 1; *delta = 1 + (DFR ? rank / DFR : 0); }
}
static void lookup(int p, uint32_t *phi, uint32_t *delta) { (void)p; lookup_key(hsh, 0, phi, delta); }
static void store(uint32_t phi, uint32_t delta, uint32_t chk) { DT *e = dt_get(); e->key = hsh; e->phi = phi; e->delta = delta | chk; }
/* symmetric-canonical hash of the position after p plays c, without touching the board */
static uint64_t child_key(int c, int p) {
    uint64_t h = hs[0] ^ zob[p][sym[0][c]];
    for (int t = 1; t < NS; t++) { uint64_t x = hs[t] ^ zob[p][sym[t][c]]; if (x < h) h = x; }
    return h;
}

/* Distinct-position counter for progress reports (not used by the search or the proofs).
   dfpn_nodes counts visits, so a position the search comes back to is counted again; this
   HyperLogLog sketch counts each canonical position (8 symmetries identified) once.
   2^14 one-byte registers, standard error 1.04/sqrt(16384) = 0.8%. The canonical hash is the
   minimum over the symmetries, so its top bits lean towards 0: it is remixed first.
   Env HLL_EXACT=1 also keeps an exact set (test only, up to 2^24 positions). */
#define HLL_P 14
static unsigned char hll_reg[1 << HLL_P];
static int HLL_EXACT; static uint64_t *hx_set; static long long hx_count;
static inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline void hll_add(uint64_t key) {
    uint64_t h = mix64(key);
    unsigned idx = (unsigned)(h >> (64 - HLL_P));
    uint64_t rest = (h << HLL_P) | ((uint64_t)1 << (HLL_P - 1));   /* guard bit: rank <= 64-P+1 */
    unsigned char rank = (unsigned char)(__builtin_clzll(rest) + 1);
    if (rank > hll_reg[idx]) hll_reg[idx] = rank;
    if (HLL_EXACT && hx_count < (1LL << 23)) {
        uint64_t m = (1ULL << 24) - 1, i = h & m, v = h | 1;
        while (hx_set[i] && hx_set[i] != v) i = (i + 1) & m;
        if (!hx_set[i]) { hx_set[i] = v; hx_count++; }
    }
}
static double DFSEC = 0; static clock_t dft0; static int dfabort;
static int CHILD_CACHE = 1;
static int QPEN = 0, PREF = 0;   /* QPEN: extra initial pn for black moves that make no 3/4 in an open window */
static int quiet_move(int c) { for (int i = 0; i < ncl[c]; i++) { int l = cell_lines[c][i]; if (cnt[1][l] == 0 && cnt[0][l] >= 2) return 0; } return 1; }   /* env CHILD_CACHE=0 turns the child-value cache in mid() off */
static void mid(int p, int empties, uint32_t thphi, uint32_t thdelta) {
    dfpn_nodes++; hll_add(hsh);
    if (DFSEC > 0 && (dfpn_nodes & 0x3FF) == 0 && (double)(clock() - dft0) / CLOCKS_PER_SEC > DFSEC) dfabort = 1;
    if (dfabort) return;
    int checked = 0;
    { DT *e = dt_get();
      if (e->key == hsh) { if (e->phi >= thphi || (e->delta & ~CHK) >= thdelta) return; checked = (e->delta & CHK) != 0; } }
    int moves[MAXC], nm;
    int t = dfpn_leaf(p, empties, moves, &nm, checked);
    if (t >= 0) { int win = (t == 1) == (p == ATT);   /* side to move wins the question */
        if (win) store(0, INF, 0); else store(INF, 0, 0); return; }
    uint32_t cphi[MAXC], cdel[MAXC];
    /* Children's (phi, delta) are read from the table once; after each descent only the child
       just searched is read again (it is the only one the descent can have changed, apart from
       rare transpositions, which are picked up on the next visit of this node). Values that
       were read are real table entries, so this only affects efficiency, never a proof. */
    uint64_t ckey[MAXC];
    int rk[MAXC];
    for (int i = 0; i < nm; i++) rk[i] = i + ((QPEN && p == 0 && ATT == 0 && quiet_move(moves[i])) ? QPEN * (DFR ? DFR : 1) : 0);
    if (PREF) { for (int i = 0; i < nm; i++) { ckey[i] = child_key(moves[i], p); __builtin_prefetch(&dt[ckey[i] & ttmask]); }
                for (int i = 0; i < nm; i++) lookup_key(ckey[i], rk[i], &cphi[i], &cdel[i]); }
    else for (int i = 0; i < nm; i++) { ckey[i] = child_key(moves[i], p); lookup_key(ckey[i], rk[i], &cphi[i], &cdel[i]); }
    int last = -1;
    for (;;) {
        uint32_t phi = INF; uint64_t dsum = 0; int b = -1; uint32_t d2 = INF;
        if (last >= 0) lookup_key(ckey[last], rk[last], &cphi[last], &cdel[last]);
        else if (!CHILD_CACHE && last == -2) for (int i = 0; i < nm; i++) lookup_key(ckey[i], i, &cphi[i], &cdel[i]);
        for (int i = 0; i < nm; i++) {
            dsum += cphi[i];
            if (cdel[i] < phi) { d2 = phi; phi = cdel[i]; b = i; } else if (cdel[i] < d2) d2 = cdel[i];
        }
        uint32_t delta = sat(dsum);
        if (phi == 0) delta = INF;     /* a winning child settles it */
        uint32_t ck = (phi == 0 || delta == 0) ? 0 : CHK;
        if (phi >= thphi || delta >= thdelta || ck == 0 || dfabort) { store(phi, delta, ck); return; }
        store(phi, delta, ck);
        uint32_t cthphi = sat((uint64_t)thdelta + cphi[b] - delta);
        uint64_t eps = d2 >= INF ? INF : (uint64_t)d2 + 1 + d2 / 4;   /* 1+epsilon trick (Pawlewicz-Lew) */
        uint32_t cthdel = eps < thphi ? (uint32_t)eps : thphi;
        place(moves[b], p);
        mid(!p, empties - 1, cthphi, cthdel);
        undo(moves[b], p);
        last = CHILD_CACHE ? b : -2;   /* CHILD_CACHE=0: re-read every child each time (old behaviour) */
    }
}

/* value for player ATT at the root (player 0 to move): 1 win, 0 not */
static int dfpn_root_at(int att, int p, int empties) {   /* from the current board, p to move */
    ATT = att;
    for (uint64_t i = 0; i <= ttmask; i++) dt[i].key = 0;
    dft0 = clock(); dfabort = 0;
    mid(p, empties, INF, INF);
    uint32_t phi, delta; lookup(p, &phi, &delta);
    if (dfabort) { printf("df-pn (ATT=%d) stopped after %.0fs: root pn/dn (to-move view) = %u / %u, nodes=%lld\n",
                          att, DFSEC, phi, delta, dfpn_nodes); exit(2); }
    return (phi == 0) == (p == ATT);   /* phi = 0: the side to move gets its way */
}
static int dfpn_root(int att) {
    ATT = att;
    for (uint64_t i = 0; i <= ttmask; i++) dt[i].key = 0;
    dft0 = clock(); dfabort = 0;
    mid(0, C, INF, INF);
    uint32_t phi, delta; lookup(0, &phi, &delta);
    if (dfabort) { printf("df-pn (ATT=%d) stopped after %.0fs: root pn/dn (to-move view) = %u / %u, nodes=%lld\n",
                          att, DFSEC, phi, delta, dfpn_nodes); exit(2); }
    return phi == 0 ? (ATT == 0) : (ATT != 0);   /* phi = 0: player 0 (to move) wins the question */
}

/* Server mode (SERVE=1, implies df-pn with ATT = player 0): reads one query per stdin line,
     "<seconds> r,c r,c ..."   (stones in play order, player 0 first; rows/cols 0-based)
   and answers "RESULT win|nowin|unknown <pn> <dn> <nodes> <secs>", pn/dn from player 0's view.
   The table is kept between queries (entries are facts about canonical positions, or heuristic
   pn/dn estimates that stay valid), so book leaves that share subtrees reuse each other's work. */
static int write_proof_ex(const char *path, int p, int empties, int header, int quiet);
static FILE *pf; static long long pf_nodes, pf_refs;
static double ext_sec = 0;   /* time cap for each re-proof during extraction (0 = none) */
/* "P <seconds> r,c ..." instead of a query: prove the position (if not yet) and write its
   certificate, with header, to the file named by env SUBPROOF; answers "PROOF ok <nodes>" or
   "PROOF fail". */
static void serve(void) {
    char line[8192];
    ATT = 0;
    if (getenv("HLL_EXACT") && atoi(getenv("HLL_EXACT"))) { HLL_EXACT = 1; hx_set = calloc((size_t)1 << 24, 8); }
    while (fgets(line, sizeof line, stdin)) {
        if (line[0] == 'H') {   /* "H": dump the distinct-position registers (hex), see hll_add */
            static char hex[2 * (1 << HLL_P) + 1]; const char *d = "0123456789abcdef";
            for (int i = 0; i < 1 << HLL_P; i++) { hex[2 * i] = d[hll_reg[i] >> 4]; hex[2 * i + 1] = d[hll_reg[i] & 15]; }
            hex[2 * (1 << HLL_P)] = 0;
            printf("HLL %d %s %lld\n", HLL_P, hex, HLL_EXACT ? hx_count : -1LL); fflush(stdout);
            continue;
        }
        if (line[0] == 'K') {   /* "K <id> r,c ...": register a proven win (see pinned positions) */
            char id[65] = {0}; char *s = line + 1;
            while (*s == ' ') s++;
            int j = 0; while (*s && *s != ' ' && *s != '\n' && j < 64) id[j++] = *s++;
            int mv[MAXC], n = 0, ok = j == 64;
            while (ok && *s) {
                while (*s == ' ' || *s == '\t') s++;
                if (*s == '\n' || *s == '\r' || !*s) break;
                int r = (int)strtol(s, &s, 10); if (*s != ',') { ok = 0; break; } s++;
                int c = (int)strtol(s, &s, 10);
                if (r < 0 || r >= M || c < 0 || c >= N || board[r * N + c] >= 0) { ok = 0; break; }
                mv[n] = r * N + c; place(mv[n], n & 1); n++;
            }
            if (ok) pin_add(hsh, id, canon_index());
            while (n--) undo(mv[n], n & 1);
            printf("PINNED %s %lld\n", ok ? "ok" : "bad", pin_count); fflush(stdout);
            continue;
        }
        if (line[0] == 'T') {   /* "T r,c ...": player 1 to move; player 0's threat and the defences that refute it */
            char *s = line + 1; int mv[MAXC], n = 0, ok = 1;
            while (*s) {
                while (*s == ' ' || *s == '\t') s++;
                if (*s == '\n' || *s == '\r' || !*s) break;
                int r = (int)strtol(s, &s, 10); if (*s != ',') { ok = 0; break; } s++;
                int c = (int)strtol(s, &s, 10);
                if (r < 0 || r >= M || c < 0 || c >= N || board[r * N + c] >= 0) { ok = 0; break; }
                mv[n] = r * N + c; place(mv[n], n & 1); n++;
            }
            int g, seq[24], ns = 0;
            if (ok && (n & 1) && !completing(1, &g) && !completing(0, &g)) ns = threat_seq(seq);
            printf("THREAT %d", ns);
            for (int i = 0; i < ns; i++) printf(" %d,%d", seq[i] / N, seq[i] % N);
            int keep[MAXC], k = 0;
            if (ns) for (int w = 0; w < C; w++) if (board[w] < 0) {   /* every empty cell, dead or not */
                place(w, 1);
                int five = 0; for (int t = 0; t < ncl[w]; t++) if (cnt[1][cell_lines[w][t]] == K) five = 1;
                int lost = !five && (completing(0, &g) || replay_ok(seq, ns));
                undo(w, 1);
                if (!lost) keep[k++] = w;
            }
            printf(" KEEP %d", k);
            for (int i = 0; i < k; i++) printf(" %d,%d", keep[i] / N, keep[i] % N);
            printf("\n"); fflush(stdout);
            while (n--) undo(mv[n], n & 1);
            continue;
        }
        int want_proof = line[0] == 'P';
        char *s = want_proof ? line + 1 : line; double sec = strtod(s, &s);
        int mv[MAXC], n = 0, ok = 1;
        while (*s) {
            while (*s == ' ' || *s == '\t') s++;
            if (*s == '\n' || *s == '\r' || !*s) break;
            int r = (int)strtol(s, &s, 10); if (*s != ',') { ok = 0; break; } s++;
            int c = (int)strtol(s, &s, 10);
            if (r < 0 || r >= M || c < 0 || c >= N || board[r * N + c] >= 0) { ok = 0; break; }
            mv[n] = r * N + c; place(mv[n], n & 1); n++;
        }
        if (!ok) { printf("ERROR bad position\n"); fflush(stdout); while (n--) undo(mv[n], n & 1); continue; }
        int rp = n & 1; long long n0 = dfpn_nodes; clock_t q0 = clock();
        DFSEC = sec; dft0 = clock(); dfabort = 0;
        mid(rp, C - n, INF, INF);
        uint32_t phi, delta; lookup(rp, &phi, &delta);
        if (want_proof) {
            uint32_t pn0 = rp == 0 ? phi : delta;
            const char *sp = getenv("SUBPROOF");
            ext_sec = sec > 0 ? sec : 0;
            int okp = pn0 == 0 && sp && write_proof_ex(sp, rp, C - n, 1, 1);
            if (okp) printf("PROOF ok %lld %lld\n", pf_nodes, pin_includes); else printf("PROOF fail\n");
            fflush(stdout);
            while (n--) undo(mv[n], n & 1);
            continue;
        }
        uint32_t pn = rp == 0 ? phi : delta, dn = rp == 0 ? delta : phi;
        const char *res = pn == 0 ? "win" : dn == 0 ? "nowin" : "unknown";
        printf("RESULT %s %u %u %lld %.2f %lld %lld\n", res, pn, dn, dfpn_nodes - n0, (double)(clock() - q0) / CLOCKS_PER_SEC, pin_hits, ec_hits);
        fflush(stdout);
        while (n--) undo(mv[n], n & 1);
    }
}

/* ---------------- proof-tree extraction ----------------
   Writes a certificate that player 0 wins from the current position, for an independent
   checker (games/verify_proof.py), one record per line in depth-first order:
     B <id> <r> <c>   player 0 to move plays (r,c); unless that makes K in a row, the next
                      record is the player-1 node that follows
     W <id> <k>       player 1 to move; k listed replies follow, each "M <r> <c>" + its subtree.
                      Every unlisted empty cell must be a move after which player 0 completes
                      a line at once (the checker verifies this itself)
     R <id>           the same exact position (not up to symmetry) as node <id>, already proven
     V <id> <n>       player 0 to move wins by the forcing sequence in the next n lines "F <r> <c>"
                      (each a four with exactly one completing cell, the opponent's block being
                      forced; the last makes two completing cells or K in a row)
     X <id> <k> <n>   player 1 to move; n "F" lines give a forcing sequence for player 0, then k
                      listed replies as in W. Every unlisted empty cell must be a move after which
                      player 0 completes at once or that sequence, replayed, still wins
   Moves come from the df-pn table; a missing or overwritten entry is re-proved by mid()
   without a time limit. */
#define PMEMO (1 << 22)
static uint64_t *pm_key; static int32_t *pm_id; static unsigned char *pm_board; static int pm_bytes;
static void pack(unsigned char *out) {   /* exact board, 2 bits per cell */
    memset(out, 0, pm_bytes);
    for (int c = 0; c < C; c++) out[c >> 2] |= (unsigned char)((board[c] + 1) << ((c & 3) * 2));
}
static int pm_find(uint64_t k) {   /* hash only locates; the packed board decides */
    unsigned char cur[MAXC / 4 + 1]; pack(cur);
    uint64_t i = k & (PMEMO - 1);
    while (pm_key[i]) {
        if (pm_key[i] == k && !memcmp(pm_board + (size_t)pm_id[i] * pm_bytes, cur, pm_bytes)) return pm_id[i];
        i = (i + 1) & (PMEMO - 1); }
    return -1; }
static long long pm_cap;
static void pm_put(uint64_t k, int id) {
    if (id >= pm_cap) { pm_cap = pm_cap ? pm_cap * 2 : 1 << 16; pm_board = realloc(pm_board, (size_t)pm_cap * pm_bytes); }
    pack(pm_board + (size_t)id * pm_bytes);
    uint64_t i = k & (PMEMO - 1);
    while (pm_key[i]) i = (i + 1) & (PMEMO - 1); pm_key[i] = k; pm_id[i] = id; }

/* replay a forcing sequence for player 0 by the checker's rules; 1 = it wins. Board restored. */
static int replay_ok(const int *seq, int n) {
    int stack[128], sp = 0, ok = 0;
    for (int i = 0; i < n; i++) {
        int c = seq[i], f;
        if (board[c] >= 0) break;
        place_nh(c, 0); stack[sp++] = c;
        int five = 0; for (int t = 0; t < ncl[c]; t++) if (cnt[0][cell_lines[c][t]] == K) five = 1;
        if (five) { ok = (i == n - 1); break; }
        int g; if (completing(1, &g)) break;          /* opponent would win at once */
        int cc = completing(0, &f);
        if (cc >= 2) { ok = (i == n - 1); break; }
        if (cc == 0 || i == n - 1) break;
        place_nh(f, 1); stack[sp++] = ~f;               /* the forced block */
        int wl = 0; for (int t = 0; t < ncl[f]; t++) if (cnt[1][cell_lines[f][t]] == K) wl = 1;
        if (wl) break;
    }
    while (sp) { int s = stack[--sp]; if (s >= 0) undo_nh(s, 0); else undo_nh(~s, 1); }
    return ok;
}
static int find_vcf_b(int depth, long long budget) {   /* player 0's VCF from here into vcf_seq/vcf_len; needs no player-1 completing cell */
    int g; if (completing(1, &g)) return 0;
    vcf_top = depth; vcf_len = 0; vcf_budget = budget;
    if (!vcf(0, depth)) return 0;
    return vcf_len > 0 && replay_ok(vcf_seq, vcf_len);   /* double check by the checker's own rules */
}
static int find_vcf(int depth) { return find_vcf_b(depth, VCFN * 100); }
static int has_line(int p) { for (int l = 0; l < L; l++) if (cnt[p][l] == K) return 1; return 0; }
static int black_won_here(int p, int empties) {   /* is "player 0 wins" proven in the table for this node? */
    uint32_t phi, delta; lookup(p, &phi, &delta);
    return p == 0 ? phi == 0 : delta == 0;
    (void)empties;
}
static int ensure_proven(int p, int empties) {
    if (black_won_here(p, empties)) return 1;
    DFSEC = ext_sec; dft0 = clock(); dfabort = 0; ATT = 0;
    mid(p, empties, INF, INF);
    if (dfabort) { dfabort = 0; return 0; }   /* ran out of time: extraction fails, nothing is claimed */
    return black_won_here(p, empties);
}
static int extract(int p, int empties) {
    int ref = pm_find(hs[0]);   /* hs[0]: hash under the identity symmetry = exact position */
    if (ref >= 0) { fprintf(pf, "R %d\n", ref); pf_refs++; return 1; }
    if (pins && ATT == 0) { PIN *q = pin_find(hsh);
        if (q) { fprintf(pf, "I %s %d %d\n", q->id, q->ts, canon_index()); pin_includes++; return 1; } }
    int id = (int)pf_nodes++; pm_put(hs[0], id);
    int vd = VCFD ? VCFD : 30;
    if (p == 0) {
        int c, mv = -1;
        if (completing(0, &c)) { fprintf(pf, "B %d %d %d\n", id, c / N, c % N); return 1; }
        if (find_vcf(vd)) {   /* compact leaf: the forcing sequence itself */
            fprintf(pf, "V %d %d\n", id, vcf_len);
            for (int i = 0; i < vcf_len; i++) fprintf(pf, "F %d %d\n", vcf_seq[i] / N, vcf_seq[i] % N);
            return 1;
        }
        for (int pass = 0; pass < 2 && mv < 0; pass++) {
            for (int m = 0; m < C && mv < 0; m++) if (board[m] < 0) {
                DT *e = &dt[child_key(m, 0) & ttmask];
                if (e->key == child_key(m, 0) && (e->delta & ~CHK) == 0) mv = m;   /* player 1 to move, lost */
            }
            if (mv < 0 && pass == 0) {   /* children were overwritten: forget this node and re-prove it */
                dt_get()->key = 0;
                if (!ensure_proven(0, empties)) return 0; }
        }
        if (mv < 0) { fprintf(stderr, "extract: no winning move found at node %d\n", id); return 0; }
        fprintf(pf, "B %d %d %d\n", id, mv / N, mv % N);
        place(mv, 0);
        int ok = has_line(0) ? 1 : (ensure_proven(1, empties - 1) && extract(1, empties - 1));
        undo(mv, 0);
        return ok;
    }
    int list[MAXC], k = 0, seq[64], ns = 0;
    if (find_vcf(vd)) { ns = vcf_len; memcpy(seq, vcf_seq, sizeof(int) * ns); }   /* player 0's threat */
    for (int w = 0; w < C; w++) if (board[w] < 0) {
        place(w, 1);
        int five = has_line(1), c, imm = completing(0, &c);
        int covered = !five && !imm && ns && replay_ok(seq, ns);   /* the threat survives this reply */
        undo(w, 1);
        if (five) { fprintf(stderr, "extract: player 1 completes a line at node %d\n", id); return 0; }
        if (!imm && !covered) list[k++] = w;
    }
    if (ns) {
        fprintf(pf, "X %d %d %d\n", id, k, ns);
        for (int i = 0; i < ns; i++) fprintf(pf, "F %d %d\n", seq[i] / N, seq[i] % N);
    } else fprintf(pf, "W %d %d\n", id, k);
    for (int i = 0; i < k; i++) {
        fprintf(pf, "M %d %d\n", list[i] / N, list[i] % N);
        place(list[i], 1);
        int ok = ensure_proven(0, empties - 1) && extract(0, empties - 1);
        undo(list[i], 1);
        if (!ok) return 0;
    }
    return 1;
}
static int write_proof_ex(const char *path, int p, int empties, int header, int quiet) {
    pf = fopen(path, "w"); if (!pf) return 0;
    if (!pm_key) { pm_key = calloc(PMEMO, 8); pm_id = calloc(PMEMO, 4); }
    else memset(pm_key, 0, (size_t)PMEMO * 8);   /* fresh memo: ids restart at 0 in every file */
    pm_bytes = C / 4 + 1; pf_nodes = pf_refs = 0;
    if (header) fprintf(pf, "H %d %d %d\n", M, N, K);
    int ok = extract(p, empties);
    fclose(pf);
    if (!quiet) fprintf(stderr, "proof %s: %s, %lld nodes, %lld references\n", path, ok ? "written" : "FAILED", pf_nodes, pf_refs);
    return ok;
}
static int write_proof(const char *path, int p, int empties) { return write_proof_ex(path, p, empties, 1, 0); }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s m n k [tt_log2] [weak] [net.bin depth [weight]]\n", argv[0]); return 1; }
    M = atoi(argv[1]); N = atoi(argv[2]); K = atoi(argv[3]);
    int tl = argc > 4 ? atoi(argv[4]) : 25;
    WEAK = argc > 5 ? atoi(argv[5]) : 0;
    { const char *v = getenv("ES"); if (v) ES = atoi(v); }
    { const char *v = getenv("ESORD"); if (v) ESORD = atoi(v); }
    { const char *v = getenv("VCF"); if (v) VCFD = atoi(v); }   /* VCF=<depth> enables the VCF search */
    { const char *v = getenv("VCF_NODES"); if (v) VCFN = atoll(v); }
    { const char *v = getenv("CHILD_CACHE"); if (v) CHILD_CACHE = atoi(v); }
    { const char *v = getenv("THREAT"); if (v) THREAT = atoi(v); }
    { const char *v = getenv("ECACHE"); if (v) ECACHE = atoi(v); }
    { const char *v = getenv("QPEN"); if (v) QPEN = atoi(v); }
    { const char *v = getenv("PREF"); if (v) PREF = atoi(v); }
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
    int v;
    if (getenv("SERVE") && atoi(getenv("SERVE"))) {
        free(tt); dt = calloc(1ULL << tl, sizeof(DT));
        if (getenv("DFPN_RANK")) DFR = atoi(getenv("DFPN_RANK"));
        /* env HLL_HELLO=1: a client that wants the "H" command asks this way; older binaries
           ignore the variable and answer plain READY, so the client knows not to send "H"
           (which they would read as an unlimited query on the empty board) */
        printf(getenv("HLL_HELLO") && atoi(getenv("HLL_HELLO")) ? "READY HLL\n" : "READY\n"); fflush(stdout);
        serve(); return 0;
    }
    if (getenv("DFPN") && atoi(getenv("DFPN"))) {   /* DFPN=1: df-pn instead of alpha-beta */
        free(tt); dt = calloc(1ULL << tl, sizeof(DT));
        if (getenv("DFPN_RANK")) DFR = atoi(getenv("DFPN_RANK"));
        if (getenv("DFPN_SEC")) DFSEC = atof(getenv("DFPN_SEC"));
        if (getenv("START")) {   /* DFPN with START: weak/strong value of that position, player 0 = first player */
            const char *s0 = getenv("START"); int n = 0;
            while (*s0) { while (*s0 == ' ') s0++; if (!*s0) break;
                char *e; int r = (int)strtol(s0, &e, 10); if (*e != ',') break; s0 = e + 1;
                int c = (int)strtol(s0, &e, 10); s0 = e; place(r * N + c, n & 1); n++; }
            int w = dfpn_root_at(0, n & 1, C - n);
            printf("EXACT %s\n", w ? "black_wins" : (WEAK ? "draw" : "black_cannot_win"));
            printf("STATS dfpn %s stones=%d nodes=%lld es %lld %.2fs\n", WEAK ? "weak" : "strong", n, dfpn_nodes, es_hits,
                   (double)(clock() - t0) / CLOCKS_PER_SEC);
            return 0;
        }
        if (dfpn_root(0)) { v = 1;
            if (getenv("PROOF")) write_proof(getenv("PROOF"), 0, C); }   /* PROOF=<file>: certificate of the win */
        else if (WEAK) v = 0;
        else v = dfpn_root(1) ? -1 : 0;
        nodes = dfpn_nodes;
    } else if (getenv("START")) {   /* START="r,c r,c ...": exact alpha-beta value of that position */
        const char *s = getenv("START"); int n = 0;
        while (*s) { while (*s == ' ') s++; if (!*s) break;
            char *e; int r = (int)strtol(s, &e, 10); if (*e != ',') break; s = e + 1;
            int c = (int)strtol(s, &e, 10); s = e; place(r * N + c, n & 1); n++; }
        int rp = n & 1, vv = solve(rp, C - n, -1, 1);
        int black = rp == 0 ? vv : -vv;   /* value for player 0 */
        printf("EXACT %s\n", black > 0 ? "black_wins" : black < 0 ? "white_wins" : "draw");
        printf("STATS %s stones=%d nodes=%lld pairing %lld/%lld vcf %lld/%lld es %lld %.2fs\n", WEAK ? "weak" : "strong", n, nodes,
               pair_hits, pair_calls, vcf_hits, vcf_calls, es_hits, (double)(clock() - t0) / CLOCKS_PER_SEC);
        fflush(stdout);
        /* ALLMOVES=1: also the exact value of every legal move, for the side to move
           ("MOVE r,c v", v = +1 win / 0 draw / -1 loss); training labels, not used by any proof */
        if (getenv("ALLMOVES") && atoi(getenv("ALLMOVES")) && n < C) {
            for (int c = 0; c < C; c++) if (board[c] < 0) {
                int win = 0;
                for (int i = 0; i < ncl[c] && !win; i++) { int l = cell_lines[c][i];
                    if (cnt[rp][l] == K - 1 && cnt[!rp][l] == 0) win = 1; }
                int mv = 1;
                if (!win) { place(c, rp); mv = -solve(!rp, C - n - 1, -1, 1); undo(c, rp); }
                printf("MOVE %d,%d %d\n", c / N, c % N, mv);
            }
        }
        return 0;
    } else v = solve(0, C, -1, 1);
    printf("%s(%d,%d,%d): %s  nodes=%lld  pairing %lld/%lld  vcf %lld/%lld  syms=%d  net_calls=%lld  es=%lld  %.1fs\n", WEAK ? "weak " : "", M, N, K, v > 0 ? "first player wins" : v < 0 ? "second player wins" : "draw",
           nodes, pair_hits, pair_calls, vcf_hits, vcf_calls, NS, net_calls, es_hits, (double)(clock() - t0) / CLOCKS_PER_SEC);
    return 0;
}
