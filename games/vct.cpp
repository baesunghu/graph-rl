// VCT prover for 11x11 freestyle (k=5), black to move, on the "hypergraph with counts" view:
// 252 five-cell lines, each line keeps (black count, white count). A line is alive for p iff the
// other side's count is 0; p has a four on it iff count_p == 4 (and alive); five iff count_p == 5.
//
// Black plays only threats (cells of lines with >= 2 black and 0 white, or the forced block of a
// white four). After a black threat m, if white passed black would win by a VCF S. White's replies
// that must be listed are exactly those after which neither an immediate black five nor S replayed
// wins (verify_proof's own X-record rule) - this includes the real defences and white's counter-
// fours. The output is a verify_proof certificate; the verifiers, not this program, are trusted.
//
// usage: vct "r,c r,c ..." out.txt [max_depth] [vcf_depth] [max_r] [node_limit] [seconds]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <chrono>
#include <algorithm>
#include <functional>
using namespace std;

static const int N = 11, K = 5, C = N * N;
static int NW = 0;
static int WC[400][5];             // window -> cells
static vector<int> WOF[C];         // cell -> windows
static uint64_t ZB[C][3];

struct Pos {
    int8_t b[C];
    uint8_t cnt[400][3];           // cnt[w][1] black, cnt[w][2] white
    uint64_t h;
    void clear() { memset(b, 0, sizeof b); memset(cnt, 0, sizeof cnt); h = 0; }
    void put(int x, int p) { b[x] = p; h ^= ZB[x][p]; for (int w : WOF[x]) cnt[w][p]++; }
    void take(int x) { int p = b[x]; b[x] = 0; h ^= ZB[x][p]; for (int w : WOF[x]) cnt[w][p]--; }
    bool five_at(int x, int p) const { for (int w : WOF[x]) if (cnt[w][p] == 5) return true; return false; }
    int empty_of(int w) const { for (int i = 0; i < 5; i++) if (!b[WC[w][i]]) return WC[w][i]; return -1; }
    // empty cells where p makes five (deduplicated), up to 'cap' entries
    int completing(int p, int* out, int cap = 8) const {
        int n = 0, o = 3 - p;
        for (int w = 0; w < NW; w++) if (cnt[w][p] == 4 && cnt[w][o] == 0) {
            int e = empty_of(w); bool dup = false;
            for (int i = 0; i < n; i++) if (out[i] == e) dup = true;
            if (!dup) { out[n++] = e; if (n >= cap) return n; }
        }
        return n;
    }
};

static long long nodes = 0, node_limit = 50000000;
static double tlimit = 600;
static chrono::steady_clock::time_point T0;
struct Stop {};

// verify_proof.forcing_wins for black (1); board restored
static bool forcing_wins(Pos& P, const vector<int>& seq) {
    vector<int> placed; bool res = false;
    for (size_t i = 0; i < seq.size(); i++) {
        int x = seq[i];
        if (P.b[x]) { res = false; goto done; }
        P.put(x, 1); placed.push_back(x);
        if (P.five_at(x, 1)) { res = (i == seq.size() - 1); goto done; }
        int tmp[8];
        if (P.completing(2, tmp, 1)) { res = false; goto done; }
        int nc = P.completing(1, tmp, 2);
        if (nc >= 2) { res = (i == seq.size() - 1); goto done; }
        if (nc == 0 || i == seq.size() - 1) { res = false; goto done; }
        int g = tmp[0]; P.put(g, 2); placed.push_back(g);
        if (P.five_at(g, 2)) { res = false; goto done; }
    }
done:
    for (int i = (int)placed.size() - 1; i >= 0; i--) P.take(placed[i]);
    return res;
}

static unordered_map<uint64_t, int> vfail, pfail;

static bool vcf(Pos& P, int depth, vector<int>& out) {
    int c1[8];
    if (P.completing(1, c1, 1)) { out.assign(1, c1[0]); return true; }
    if (depth <= 0) return false;
    auto it = vfail.find(P.h); if (it != vfail.end() && it->second >= depth) return false;
    int c2[8]; int n2 = P.completing(2, c2, 2);
    if (n2 >= 2) { vfail[P.h] = 99; return false; }
    vector<int> cands;
    if (n2 == 1) cands.push_back(c2[0]);
    else {
        static bool mark[C]; memset(mark, 0, sizeof mark);
        for (int w = 0; w < NW; w++) if (P.cnt[w][1] == 3 && P.cnt[w][2] == 0)
            for (int i = 0; i < 5; i++) { int y = WC[w][i]; if (!P.b[y] && !mark[y]) { mark[y] = true; cands.push_back(y); } }
    }
    for (int m : cands) {
        P.put(m, 1); bool ok = false;
        int t[8];
        if (!P.completing(2, t, 1)) {
            int nc = P.completing(1, t, 2);
            if (nc >= 2) { out.assign(1, m); ok = true; }
            else if (nc == 1) {
                int g = t[0]; P.put(g, 2);
                if (!P.five_at(g, 2)) { vector<int> r; if (vcf(P, depth - 1, r)) { out.assign(1, m); out.insert(out.end(), r.begin(), r.end()); ok = true; } }
                P.take(g);
            }
        }
        P.take(m);
        if (ok) return true;
    }
    vfail[P.h] = depth;
    return false;
}

// white to move after a black threat with shared sequence seq: replies that must be listed.
// returns false if some white move makes five (threat invalid).
static bool refuters(Pos& P, const vector<int>& seq, vector<int>& R, int max_r) {
    R.clear();
    // cells that can influence the replay: cells of lines through seq stones / their forced replies,
    // plus lines where white could make a four. Everything else is covered for free (the verifier
    // re-checks every cell anyway).
    static bool rel[C]; memset(rel, 0, sizeof rel);
    {   // replay seq to collect the cells it touches
        vector<int> placed; vector<int> touched;
        for (size_t i = 0; i < seq.size(); i++) {
            int x = seq[i]; if (P.b[x]) break;
            P.put(x, 1); placed.push_back(x); touched.push_back(x);
            int t[8]; int nc = P.completing(1, t, 2);
            if (P.five_at(x, 1) || nc != 1) break;
            P.put(t[0], 2); placed.push_back(t[0]); touched.push_back(t[0]);
        }
        for (int i = (int)placed.size() - 1; i >= 0; i--) P.take(placed[i]);
        for (int x : touched) for (int w : WOF[x]) for (int j = 0; j < 5; j++) rel[WC[w][j]] = true;
        for (int w = 0; w < NW; w++) if (P.cnt[w][2] >= 3 && P.cnt[w][1] == 0) for (int j = 0; j < 5; j++) rel[WC[w][j]] = true;
    }
    for (int x = 0; x < C; x++) {
        if (P.b[x] || !rel[x]) continue;
        P.put(x, 2);
        if (P.five_at(x, 2)) { P.take(x); return false; }
        int t[8];
        bool covered = P.completing(1, t, 1) > 0 || forcing_wins(P, seq);
        P.take(x);
        if (!covered) { R.push_back(x); if ((int)R.size() > max_r) return true; }
    }
    return true;
}

struct Node { int kind; int m; vector<int> seq; vector<pair<int,int>> subs; }; // kind 0 five,1 vcf,2 threat
static vector<Node> pool;
static int vcf_depth = 14, max_r = 10;

static int prove(Pos& P, int d) {        // returns node index or -1
    if (++nodes > node_limit) throw Stop();
    if ((nodes & 255) == 0 && chrono::duration<double>(chrono::steady_clock::now() - T0).count() > tlimit) throw Stop();
    int c1[8];
    if (P.completing(1, c1, 1)) { pool.push_back({0, c1[0], {}, {}}); return (int)pool.size() - 1; }
    vector<int> s;
    if (vcf(P, vcf_depth, s)) { pool.push_back({1, -1, s, {}}); return (int)pool.size() - 1; }
    if (d <= 0) return -1;
    uint64_t key = P.h * 31 + 7;
    auto it = pfail.find(key); if (it != pfail.end() && it->second >= d) return -1;
    int c2[8]; int n2 = P.completing(2, c2, 2);
    if (n2 >= 2) { pfail[key] = 99; return -1; }
    vector<int> cands;
    if (n2 == 1) cands.push_back(c2[0]);
    else {
        static bool mark[C]; bool mk[C]; memset(mk, 0, sizeof mk);
        for (int w = 0; w < NW; w++) if (P.cnt[w][1] >= 2 && P.cnt[w][2] == 0)
            for (int i = 0; i < 5; i++) { int y = WC[w][i]; if (!P.b[y] && !mk[y]) { mk[y] = true; cands.push_back(y); } }
        (void)mark;
    }
    struct Cand { int r; int m; vector<int> seq; vector<int> R; };
    vector<Cand> sc;
    for (int m : cands) {
        P.put(m, 1); int t[8];
        if (!P.completing(2, t, 1)) {
            vector<int> seq;
            if (vcf(P, vcf_depth, seq)) {
                vector<int> R;
                if (refuters(P, seq, R, max_r) && (int)R.size() <= max_r) sc.push_back({(int)R.size(), m, seq, R});
            }
        }
        P.take(m);
    }
    sort(sc.begin(), sc.end(), [](const Cand& a, const Cand& b) { return a.r < b.r; });
    for (auto& c : sc) {
        P.put(c.m, 1);
        vector<pair<int,int>> subs; bool ok = true;
        for (int w : c.R) {
            P.put(w, 2); int t = prove(P, d - 1); P.take(w);
            if (t < 0) { ok = false; break; }
            subs.push_back({w, t});
        }
        P.take(c.m);
        if (ok) { pool.push_back({2, c.m, c.seq, subs}); return (int)pool.size() - 1; }
    }
    pfail[key] = d;
    return -1;
}

// ---------------------------------------------------------------- proof-number search (best-first
// hyperpath search on the AND/OR threat graph). OR node = black to move (children: threats),
// AND node = after a black threat (children: the listed white replies, each a black-to-move OR node).
static const uint32_t INF = 1u << 30;
struct PN {
    bool is_or; int depth; int move;           // move: black threat (AND) / white reply (OR); -1 root
    uint32_t pn = 1, dn = 1; bool expanded = false;
    int parent; vector<int> kids;
    int term = -1;                             // OR proved directly: pool index (five / vcf)
    vector<int> seq;                           // AND: shared sequence
};
static vector<PN> T;
static int pns_max_depth = 20;
static uint32_t sat_add(uint32_t a, uint32_t b) { uint64_t s = (uint64_t)a + b; return s >= INF ? INF : (uint32_t)s; }

static void set_from_kids(int i) {
    PN& n = T[i];
    if (n.is_or) { uint32_t p = INF, d = 0; for (int k : n.kids) { p = min(p, T[k].pn); d = sat_add(d, T[k].dn); } n.pn = p; n.dn = d; }
    else { uint32_t p = 0, d = INF; for (int k : n.kids) { p = sat_add(p, T[k].pn); d = min(d, T[k].dn); } n.pn = p; n.dn = d; }
}

static void expand(Pos& P, int i) {
    T[i].expanded = true;
    if (T[i].is_or) {
        int c1[8];
        if (P.completing(1, c1, 1)) { pool.push_back({0, c1[0], {}, {}}); T[i].term = (int)pool.size() - 1; T[i].pn = 0; T[i].dn = INF; return; }
        vector<int> s;
        if (vcf(P, vcf_depth, s)) { pool.push_back({1, -1, s, {}}); T[i].term = (int)pool.size() - 1; T[i].pn = 0; T[i].dn = INF; return; }
        int c2[8]; int n2 = P.completing(2, c2, 2);
        if (n2 >= 2 || T[i].depth >= pns_max_depth) { T[i].pn = INF; T[i].dn = 0; return; }
        vector<int> cands;
        if (n2 == 1) cands.push_back(c2[0]);
        else {
            bool mk[C]; memset(mk, 0, sizeof mk);
            for (int w = 0; w < NW; w++) if (P.cnt[w][1] >= 2 && P.cnt[w][2] == 0)
                for (int j = 0; j < 5; j++) { int y = WC[w][j]; if (!P.b[y] && !mk[y]) { mk[y] = true; cands.push_back(y); } }
        }
        for (int m : cands) {
            P.put(m, 1); int t[8];
            if (!P.completing(2, t, 1)) {
                vector<int> seq;
                if (vcf(P, vcf_depth, seq)) {
                    vector<int> R;
                    if (refuters(P, seq, R, max_r) && (int)R.size() <= max_r) {
                        PN a; a.is_or = false; a.depth = T[i].depth; a.move = m; a.parent = i; a.seq = seq;
                        a.pn = R.empty() ? 0 : (uint32_t)R.size(); a.dn = R.empty() ? INF : 1;
                        int ai = (int)T.size(); T.push_back(a); T[i].kids.push_back(ai);
                        bool dead = false;
                        for (int w : R) {                     // AND children: settle the VCF ones at once
                            PN o; o.is_or = true; o.depth = T[i].depth + 1; o.move = w; o.parent = ai;
                            P.put(w, 2);
                            int t1[8]; vector<int> s2; int n2b = P.completing(2, t1, 2);
                            if (P.completing(1, t1, 1)) { pool.push_back({0, t1[0], {}, {}}); o.term = (int)pool.size() - 1; o.pn = 0; o.dn = INF; o.expanded = true; }
                            else if (vcf(P, vcf_depth, s2)) { pool.push_back({1, -1, s2, {}}); o.term = (int)pool.size() - 1; o.pn = 0; o.dn = INF; o.expanded = true; }
                            else if (n2b >= 2 || o.depth >= pns_max_depth) { o.pn = INF; o.dn = 0; o.expanded = true; dead = true; }
                            P.take(w);
                            int oi = (int)T.size(); T.push_back(o); T[ai].kids.push_back(oi);
                            if (dead) break;
                        }
                        T[ai].expanded = true;
                        set_from_kids(ai);
                    }
                }
            }
            P.take(m);
        }
        if (T[i].kids.empty()) { T[i].pn = INF; T[i].dn = 0; return; }
        set_from_kids(i);
    }
}

static bool pns_verbose = true;
static int last_pns_status = 0;               // 1 proved, 0 disproved (no VCT), -1 limit
static int pns(Pos& P, double sec = -1, long long tree_limit = -1) {
    if (sec < 0) sec = tlimit;
    if (tree_limit < 0) tree_limit = node_limit;
    auto t0 = chrono::steady_clock::now();
    T.clear(); PN r; r.is_or = true; r.depth = 0; r.move = -1; r.parent = -1; T.push_back(r);
    long long it = 0;
    while (T[0].pn != 0 && T[0].dn != 0) {
        if ((long long)T.size() > tree_limit) { last_pns_status = -1; return -1; }
        if ((++it & 63) == 0 && chrono::duration<double>(chrono::steady_clock::now() - t0).count() > sec) { last_pns_status = -1; return -1; }
        // descend to the most-proving node, playing moves on P
        int i = 0; vector<int> played;
        while (T[i].expanded && !T[i].kids.empty()) {
            int best = -1;
            for (int k : T[i].kids) {
                if (T[i].is_or ? T[k].pn == T[i].pn : T[k].dn == T[i].dn) { best = k; break; }
            }
            if (best < 0) break;
            i = best;
            if (T[i].move >= 0) { P.put(T[i].move, T[i].is_or ? 2 : 1); played.push_back(T[i].move); }
        }
        if (!T[i].expanded) { expand(P, i); nodes++; }
        for (int j = (int)played.size() - 1; j >= 0; j--) P.take(played[j]);
        for (int j = T[i].parent; j >= 0; j = T[j].parent) {
            uint32_t op = T[j].pn, od = T[j].dn; set_from_kids(j);
            if (T[j].pn == op && T[j].dn == od) break;
        }
        if (pns_verbose && (it & 4095) == 0) { printf("  iter %lld  tree %zu  root pn %u dn %u\n", it, T.size(), T[0].pn, T[0].dn); fflush(stdout); }
    }
    if (T[0].pn != 0) { last_pns_status = 0; return -1; }
    last_pns_status = 1;
    // convert the proved part of the PN tree into proof Nodes
    function<int(int)> build = [&](int i) -> int {
        if (T[i].term >= 0) return T[i].term;
        for (int a : T[i].kids) if (T[a].pn == 0) {
            Node nd{2, T[a].move, T[a].seq, {}};
            for (int o : T[a].kids) nd.subs.push_back({T[o].move, build(o)});
            pool.push_back(nd); return (int)pool.size() - 1;
        }
        return -1;
    };
    return build(0);
}

// ---------------------------------------------------------------- one quiet black move + VCT
// Black plays a non-forcing move q; white may then play ANYWHERE, so every white reply that is not
// answered by an immediate black five is listed ("W" record) and must be proven by VCT. White
// replies are tried most dangerous first (they kill the most black potential), so a failing q is
// dropped early.
static double potential_gain(Pos& P, int x, int p) {     // sum over alive lines through x of 4^count
    double g = 0; int o = 3 - p;
    for (int w : WOF[x]) if (P.cnt[w][o] == 0) g += (double)(1 << (2 * P.cnt[w][p]));
    return g;
}
static double q_reply_sec = 3.0; static int q_cands = 12;
static int quiet_prove(Pos& P, double total_sec) {
    auto t0 = chrono::steady_clock::now();
    auto left = [&]() { return total_sec - chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };
    int c2[8]; if (P.completing(2, c2, 1)) return -1;      // white four pending: not a quiet situation
    vector<pair<double,int>> qs;
    for (int x = 0; x < C; x++) if (!P.b[x]) {
        double g = potential_gain(P, x, 1) + 0.5 * potential_gain(P, x, 2);   // own build + spoiling white
        if (g > 0) qs.push_back({-g, x});
    }
    sort(qs.begin(), qs.end());
    if ((int)qs.size() > q_cands) qs.resize(q_cands);
    for (auto& qq : qs) {
        int q = qq.second; if (left() <= 0) break;
        P.put(q, 1);
        int t[8]; bool ok = !P.completing(2, t, 1);
        vector<pair<double,int>> ws;
        if (ok) for (int w = 0; w < C; w++) if (!P.b[w]) ws.push_back({-(potential_gain(P, w, 1) + potential_gain(P, w, 2)), w});
        sort(ws.begin(), ws.end());
        vector<pair<int,int>> subs; int fails = 0;
        printf("  quiet %d,%d: %zu white replies\n", q / N, q % N, ws.size()); fflush(stdout);
        for (auto& ww : ws) {
            if (!ok || left() <= 0) { ok = false; break; }
            int w = ww.second; P.put(w, 2);
            if (P.five_at(w, 2)) { P.take(w); ok = false; break; }
            int tt[8];
            if (P.completing(1, tt, 1)) { P.take(w); continue; }          // unlisted: immediate five
            pns_verbose = false;
            int r = pns(P, min(q_reply_sec, left()), 2000000);
            P.take(w);
            if (r < 0) { ok = false; printf("    reply %d,%d not proved (%s)\n", w / N, w % N, last_pns_status == 0 ? "no VCT" : "limit"); fflush(stdout); break; }
            subs.push_back({w, r});
        }
        P.take(q);
        if (ok) { pool.push_back({3, q, {}, subs}); return (int)pool.size() - 1; }
    }
    return -1;
}

static int nid = 0;
static void emit(FILE* f, int i) {
    Node& n = pool[i];
    if (n.kind == 0) fprintf(f, "B %d %d %d\n", ++nid, n.m / N, n.m % N);
    else if (n.kind == 1) { fprintf(f, "V %d %d\n", ++nid, (int)n.seq.size()); for (int x : n.seq) fprintf(f, "F %d %d\n", x / N, x % N); }
    else if (n.kind == 3) {
        fprintf(f, "B %d %d %d\n", ++nid, n.m / N, n.m % N);
        fprintf(f, "W %d %d\n", ++nid, (int)n.subs.size());
        for (auto& s : n.subs) { fprintf(f, "M %d %d\n", s.first / N, s.first % N); emit(f, s.second); }
    }
    else {
        fprintf(f, "B %d %d %d\n", ++nid, n.m / N, n.m % N);
        fprintf(f, "X %d %d %d\n", ++nid, (int)n.subs.size(), (int)n.seq.size());
        for (int x : n.seq) fprintf(f, "F %d %d\n", x / N, x % N);
        for (auto& s : n.subs) { fprintf(f, "M %d %d\n", s.first / N, s.first % N); emit(f, s.second); }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: vct \"r,c ...\" out.txt [max_depth vcf_depth max_r node_limit seconds]\n"); return 2; }
    int max_depth = argc > 3 ? atoi(argv[3]) : 12;
    if (argc > 4) vcf_depth = atoi(argv[4]);
    if (argc > 5) max_r = atoi(argv[5]);
    if (argc > 6) node_limit = atoll(argv[6]);
    if (argc > 7) tlimit = atof(argv[7]);
    for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) {
        int d[4][2] = {{0,1},{1,0},{1,1},{1,-1}};
        for (auto& dd : d) {
            int rr = r + 4 * dd[0], cc = c + 4 * dd[1];
            if (rr < 0 || rr >= N || cc < 0 || cc >= N) continue;
            for (int i = 0; i < 5; i++) { int x = (r + i * dd[0]) * N + c + i * dd[1]; WC[NW][i] = x; WOF[x].push_back(NW); }
            NW++;
        }
    }
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    for (int x = 0; x < C; x++) for (int p = 0; p < 3; p++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ZB[x][p] = s; }
    Pos P; P.clear();
    int i = 0; const char* q = argv[1];
    while (*q) {
        while (*q == ' ') q++;
        if (!*q) break;
        int r = atoi(q); while (*q && *q != ',') q++; q++;
        int c = atoi(q); while (*q && *q != ' ') q++;
        P.put(r * N + c, i % 2 == 0 ? 1 : 2); i++;
    }
    if (i % 2) { fprintf(stderr, "black must be to move\n"); return 2; }
    fprintf(stderr, "lines %d, stones %d\n", NW, i);
    T0 = chrono::steady_clock::now();
    int root = -1;
    try {
        if (getenv("VCT_Q")) {
            pns_max_depth = max_depth; q_reply_sec = atof(getenv("VCT_Q"));
            if (getenv("VCT_QC")) q_cands = atoi(getenv("VCT_QC"));
            pns_verbose = false;
            root = pns(P, min(30.0, tlimit), 3000000);
            if (root < 0) root = quiet_prove(P, tlimit);
            printf("Q: %s  %.1fs\n", root >= 0 ? "PROVED" : "not proved", chrono::duration<double>(chrono::steady_clock::now() - T0).count());
        } else
        if (getenv("VCT_PNS")) {
            pns_max_depth = max_depth;
            root = pns(P);
            printf("PNS: %s  tree %zu  %.1fs\n", root >= 0 ? "PROVED" : "disproved",
                   T.size(), chrono::duration<double>(chrono::steady_clock::now() - T0).count());
        } else
        for (int d = 0; d <= max_depth; d++) {
            root = prove(P, d);
            double el = chrono::duration<double>(chrono::steady_clock::now() - T0).count();
            printf("depth %d: %s  nodes %lld  %.1fs\n", d, root >= 0 ? "PROVED" : "no", nodes, el); fflush(stdout);
            if (root >= 0) break;
        }
    } catch (Stop&) { printf("limit reached  nodes %lld\n", nodes); }
    if (root >= 0) {
        FILE* f = fopen(argv[2], "w"); fprintf(f, "H 11 11 5\n"); emit(f, root); fclose(f);
        printf("PROVED -> %s\n", argv[2]); return 0;
    }
    printf("NOT PROVED\n"); return 1;
}
