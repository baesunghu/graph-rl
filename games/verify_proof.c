/* Second, independent checker for (m,n,k) proof certificates (same format as verify_proof.py,
   written separately in another language with different methods, so that one bug is unlikely
   to be shared by both).

   Claim: the first player (B) wins the (m,n,k)-game from the root position: players alternate,
   B first, no passing; whoever first has k or more stones in a row (horizontal, vertical or
   diagonal) wins; a full board without that is a draw.

   Methods (deliberately different from the Python checker):
     * win test: every length-k window (all k cells on the board, one of 4 directions) is
       precomputed; a stone wins iff some window through its cell is entirely its colour;
     * "B wins at once": some window holds k-1 B stones and 1 empty cell;
     * references: exact board comparison (memcmp) with the board stored when the node was
       accepted;
     * strict parsing: every record has exactly its number of integer fields, ids are never
       reused (not even by a node that is still being checked).
   Any violation prints REJECTED and exits with status 1; VERIFIED is printed only at the end.

   Records (one per line, blank lines ignored):
     H m n k        header (first line)
     B id r c       B to move plays (r,c); if not winning, the W node follows
     W id cnt       W to move; cnt listed replies follow as "M r c" + subtree; every other empty
                    cell must be a W move after which B wins at once
     R id           the board equals the board of accepted node id

   Build: gcc -O2 -o verify_proof games/verify_proof.c
   Usage: verify_proof proof.txt [--game m,n,k] [--start "r,c r,c ..."] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <ctype.h>
#include <stdarg.h>

#define MAXCELL 1024
#define MAXK 32

static int M, N, K, CELLS;
static int nwin, (*win)[MAXK];            /* window -> its k cells */
static int *wofs, *wlist;                 /* cell -> windows through it: wlist[wofs[c] .. wofs[c+1]) */
static unsigned char bd[MAXCELL];         /* 0 empty, 1 B, 2 W */
static FILE *in; static long lineno;
static long long nB, nW, nR, nFive, nImm;

static void reject(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    printf("REJECTED: "); vprintf(fmt, ap); printf(" (certificate line %ld)\n", lineno);
    va_end(ap); exit(1);
}

/* ---- id -> accepted board, plus "id ever used" ---- */
typedef struct { long long id; unsigned char *snap; int used; } Ent;
static Ent *tab; static size_t cap, cnt;
static Ent *slot(long long id) {
    size_t h = (size_t)(id * 0x9E3779B97F4A7C15ULL) & (cap - 1);
    while (tab[h].used && tab[h].id != id) h = (h + 1) & (cap - 1);
    return &tab[h];
}
static void grow(void) {
    Ent *old = tab; size_t oc = cap;
    cap = cap ? cap * 2 : 1 << 16; tab = calloc(cap, sizeof(Ent));
    if (!tab) { printf("REJECTED: out of memory\n"); exit(1); }
    for (size_t i = 0; i < oc; i++) if (old[i].used) *slot(old[i].id) = old[i];
    free(old);
}
static void claim_id(long long id) {          /* reject reuse of any id */
    if ((cnt + 1) * 2 > cap) grow();
    Ent *e = slot(id);
    if (e->used) reject("node id %lld used twice", id);
    e->used = 1; e->id = id; e->snap = NULL; cnt++;
}

/* ---- rules ---- */
static int wins_with(int cell, int who) {    /* stone of who at cell: completes a window? */
    for (int i = wofs[cell]; i < wofs[cell + 1]; i++) {
        int *w = win[wlist[i]], all = 1;
        for (int j = 0; j < K; j++) if (bd[w[j]] != who) { all = 0; break; }
        if (all) return 1;
    }
    return 0;
}
/* distinct empty cells where `who` completes a window (window: k-1 of who + 1 empty);
   returns how many, and the first one in *first */
static int completing_cells(int who, int *first) {
    static unsigned char mark[MAXCELL]; int n = 0;
    memset(mark, 0, CELLS);
    for (int i = 0; i < nwin; i++) {
        int s = 0, e = 0, ec = -1;
        for (int j = 0; j < K; j++) { int v = bd[win[i][j]]; if (v == who) s++; else if (v == 0) { e++; ec = win[i][j]; } }
        if (s == K - 1 && e == 1 && !mark[ec]) { mark[ec] = 1; if (!n) *first = ec; n++; }
    }
    return n;
}
static int b_wins_at_once(void) { int f; return completing_cells(1, &f) > 0; }

/* B to move: does the forcing sequence win? (same rules as verify_proof.py forcing_wins)
   each B stone on an empty cell; k in a row only as the last step; then W must have no
   completing cell; >= 2 B completing cells only as the last step; exactly 1 (not last) is
   W's forced block, which must not make k for W; 0 fails. Board restored. */
static int forcing_wins(const int *seq, int n) {
    int placed[2 * MAXCELL], np = 0, ok = 0;
    for (int i = 0; i < n; i++) {
        int x = seq[i], f;
        if (bd[x]) break;
        bd[x] = 1; placed[np++] = x;
        if (wins_with(x, 1)) { ok = (i == n - 1); break; }
        if (completing_cells(2, &f)) break;
        int cc = completing_cells(1, &f);
        if (cc >= 2) { ok = (i == n - 1); break; }
        if (cc == 0 || i == n - 1) break;
        bd[f] = 2; placed[np++] = f;
        if (wins_with(f, 2)) break;
    }
    while (np) bd[placed[--np]] = 0;
    return ok;
}

/* ---- strict record reading ---- */
static char tok_type;
static long long fld[3];
static int read_record(int *nf) {             /* returns 0 at end of file */
    static char line[512];
    for (;;) {
        if (!fgets(line, sizeof line, in)) return 0;
        lineno++;
        if (!strchr(line, '\n') && !feof(in)) reject("line too long");
        char *p = line; while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) continue;                    /* blank line */
        tok_type = *p++;
        if (!isspace((unsigned char)*p)) reject("bad record type");
        *nf = 0;
        for (;;) {
            while (*p && isspace((unsigned char)*p)) p++;
            if (!*p) break;
            if (*nf == 3) reject("too many fields");
            char *e; errno = 0; long long v = strtoll(p, &e, 10);
            if (e == p || errno || (*e && !isspace((unsigned char)*e))) reject("bad number");
            fld[(*nf)++] = v; p = e;
        }
        return 1;
    }
}
static void need(int nf, int want, char type) {
    if (tok_type != type) reject("expected record '%c'", type);
    if (nf != want) reject("record needs %d fields, has %d", want, nf);
}
static int cell_of(long long r, long long c) {
    if (r < 0 || r >= M || c < 0 || c >= N) reject("cell %lld,%lld off the board", r, c);
    int x = (int)(r * N + c);
    if (bd[x]) reject("cell %lld,%lld is not empty", r, c);
    return x;
}
static int read_seq(long long n, int *seq) {    /* n "F r c" lines: cells on the board (emptiness is checked on replay) */
    if (n < 1 || n > CELLS) reject("bad sequence length %lld", n);
    for (long long i = 0; i < n; i++) {
        int nf;
        if (!read_record(&nf)) reject("certificate ended early");
        need(nf, 2, 'F');
        if (fld[0] < 0 || fld[0] >= M || fld[1] < 0 || fld[1] >= N) reject("cell %lld,%lld off the board", fld[0], fld[1]);
        seq[i] = (int)(fld[0] * N + fld[1]);
    }
    return (int)n;
}
static long long nV, nX, nSeq;

/* ---- the check: returns only if B wins from the current board with `mover` to move ---- */
static void check(int mover) {
    int nf;
    if (!read_record(&nf)) reject("certificate ended early");
    if (tok_type == 'R') {
        need(nf, 1, 'R');
        Ent *e = slot(fld[0]);
        if (!e->used || !e->snap) reject("reference %lld is not an accepted node", fld[0]);
        if (memcmp(e->snap, bd, CELLS)) reject("reference %lld: board differs", fld[0]);
        nR++; return;
    }
    long long id = fld[0];
    unsigned char *snap = malloc(CELLS);
    if (!snap) reject("out of memory");
    memcpy(snap, bd, CELLS);
    if (tok_type == 'B') {
        need(nf, 3, 'B');
        if (mover != 1) reject("B record but W is to move (node %lld)", id);
        claim_id(id);
        int x = cell_of(fld[1], fld[2]);
        bd[x] = 1;
        if (wins_with(x, 1)) nFive++;
        else check(2);
        bd[x] = 0; nB++;
    } else if (tok_type == 'V') {
        need(nf, 2, 'V');
        if (mover != 1) reject("V record but W is to move (node %lld)", id);
        claim_id(id);
        int seq[MAXCELL], ns = read_seq(fld[1], seq);
        if (!forcing_wins(seq, ns)) reject("node %lld: the forcing sequence does not win", id);
        nV++;
    } else if (tok_type == 'W' || tok_type == 'X') {
        int isx = tok_type == 'X';
        need(nf, isx ? 3 : 2, tok_type);
        if (mover != 2) reject("W record but B is to move (node %lld)", id);
        claim_id(id);
        long long k = fld[1];
        int seq[MAXCELL], ns = isx ? read_seq(fld[2], seq) : 0;
        if (k < 0 || k > CELLS) reject("bad reply count %lld at node %lld", k, id);
        unsigned char listed[MAXCELL]; memset(listed, 0, sizeof listed);
        for (long long i = 0; i < k; i++) {
            int mf;
            if (!read_record(&mf)) reject("certificate ended early");
            need(mf, 2, 'M');
            int x = cell_of(fld[0], fld[1]);
            if (listed[x]) reject("reply listed twice at node %lld", id);
            listed[x] = 1;
            bd[x] = 2;
            if (wins_with(x, 2)) reject("W wins with a listed reply at node %lld", id);
            check(1);
            bd[x] = 0;
        }
        int empty = 0;
        for (int x = 0; x < CELLS; x++) {
            if (bd[x]) continue;
            empty++;
            if (listed[x]) continue;
            bd[x] = 2;
            if (wins_with(x, 2)) reject("unlisted W move at cell %d wins for W (node %lld)", x, id);
            if (b_wins_at_once()) nImm++;
            else if (ns && forcing_wins(seq, ns)) nSeq++;
            else reject("unlisted W move at cell %d not answered by an immediate B win%s (node %lld)", x,
                        ns ? " or by the shared forcing sequence" : "", id);
            bd[x] = 0;
        }
        if (!empty) reject("board full: draw at node %lld", id);
        if (isx) nX++; else nW++;
    } else reject("unknown record type");
    if (memcmp(snap, bd, CELLS)) reject("internal: board not restored at node %lld", id);
    slot(id)->snap = snap;                    /* accepted: only now can it be referenced */
}

int main(int argc, char **argv) {
    const char *path = NULL, *game = NULL, *start = "";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--game") && i + 1 < argc) game = argv[++i];
        else if (!strcmp(argv[i], "--start") && i + 1 < argc) start = argv[++i];
        else if (!path) path = argv[i];
        else { fprintf(stderr, "usage: %s proof.txt [--game m,n,k] [--start \"r,c ...\"]\n", argv[0]); return 2; }
    }
    if (!path) { fprintf(stderr, "usage: %s proof.txt [--game m,n,k] [--start \"r,c ...\"]\n", argv[0]); return 2; }
    in = fopen(path, "r"); if (!in) { printf("REJECTED: cannot open %s\n", path); return 1; }
    int nf;
    if (!read_record(&nf) || tok_type != 'H' || nf != 3) reject("missing header");
    if (fld[0] < 1 || fld[1] < 1 || fld[2] < 1 || fld[2] > MAXK || fld[0] * fld[1] > MAXCELL)
        reject("unsupported game %lld x %lld", fld[0], fld[1]);
    M = (int)fld[0]; N = (int)fld[1]; K = (int)fld[2]; CELLS = M * N;
    if (game) {
        int gm, gn, gk;
        if (sscanf(game, "%d,%d,%d", &gm, &gn, &gk) != 3 || gm != M || gn != N || gk != K) {
            printf("REJECTED: certificate is for (%d,%d,%d), not (%s)\n", M, N, K, game); return 1; }
    }
    /* windows */
    int dir[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
    win = malloc(sizeof(*win) * (size_t)CELLS * 4); nwin = 0;
    int *deg = calloc(CELLS + 1, sizeof(int));
    for (int r = 0; r < M; r++) for (int c = 0; c < N; c++) for (int d = 0; d < 4; d++) {
        int er = r + dir[d][0] * (K - 1), ec = c + dir[d][1] * (K - 1);
        if (er < 0 || er >= M || ec < 0 || ec >= N) continue;
        for (int j = 0; j < K; j++) win[nwin][j] = (r + dir[d][0] * j) * N + (c + dir[d][1] * j);
        nwin++;
    }
    for (int i = 0; i < nwin; i++) for (int j = 0; j < K; j++) deg[win[i][j]]++;
    wofs = calloc(CELLS + 1, sizeof(int));
    for (int x = 0; x < CELLS; x++) wofs[x + 1] = wofs[x] + deg[x];
    wlist = malloc(sizeof(int) * (size_t)(wofs[CELLS] + 1));
    memset(deg, 0, sizeof(int) * (CELLS + 1));
    for (int i = 0; i < nwin; i++) for (int j = 0; j < K; j++) { int x = win[i][j]; wlist[wofs[x] + deg[x]++] = i; }
    grow();
    /* start position: legal alternating moves, game not over */
    int moves = 0; const char *p = start;
    for (;;) {
        while (*p == ' ') p++;
        if (!*p) break;
        int r, c, used;
        if (sscanf(p, "%d,%d%n", &r, &c, &used) != 2) { printf("REJECTED: bad --start\n"); return 1; }
        p += used;
        if (r < 0 || r >= M || c < 0 || c >= N || bd[r * N + c]) { printf("REJECTED: bad --start move\n"); return 1; }
        int who = moves % 2 == 0 ? 1 : 2;
        bd[r * N + c] = (unsigned char)who; moves++;
        if (wins_with(r * N + c, who)) { printf("REJECTED: --start is a finished game\n"); return 1; }
    }
    check(moves % 2 == 0 ? 1 : 2);
    if (read_record(&nf)) reject("records left after the root");
    printf("VERIFIED: first player wins (%d,%d,%d) from the given position | B %lld W %lld X %lld V %lld R %lld"
           " | fives %lld immediate %lld by-sequence %lld\n", M, N, K, nB, nW, nX, nV, nR, nFive, nImm, nSeq);
    return 0;
}
