"""황혼: 정오 (11x11 v3_ep530) fine-tuned, step by step, on what the 11x11 proof establishes.

  data    labels from every verified certificate (games/mnk_labels.py certs -> cert_11_11_5.jsonl):
            black to move -> the move the proof plays          value +1 (black wins: proven)
            white to move -> the reply whose subproof is largest (the defence that held out
                             longest; at a threat node only the replies that stop the threat
                             count, the rest lose at once)  value -1 (white loses: proven)
          -> games/results/hwanghon_data.npz
  train   from the latest 황혼 (or 정오), loss per batch (8 board symmetries as augmentation):
            cross-entropy(policy, label) + val_w * (value - proven value)^2
            + kl_w * KL(정오 policy || student policy)
          The KL term is always to the ORIGINAL 정오, so 황혼 learns the proof without
          drifting away from 정오's play. Shares the GPU: small batches, capped memory.
          -> games/nets/hwanghon_vNNN.pth (정오's file is never modified)
  eval    held-out label accuracy (black move / white defence / value sign) for 정오 and 황혼,
          and policy-only games 황혼 vs 정오 from the same openings with colours swapped.
  promote if 황혼 is not weaker than 정오 in those games (score >= --min-score) and predicts the
          held-out proof labels better, games/nets/guide.txt points at it: book_prove.py (and so
          every next ladder step) uses the model named there as its guide.
  loop    waits for each newly verified ladder step, then data -> train -> eval -> promote.

The proofs never depend on the guide: a better guide can only make them faster.

Usage: python games/hwanghon.py all          (data, train, eval, promote once)
       python games/hwanghon.py loop         (and again after every new verified ladder step)
"""
import argparse, glob, json, os, random, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = r"C:\Users\My PC\Desktop\final\11x11_v2"
JEONGO = os.path.join(V2, "v3", "model", "v3_ep530.pth")
NETS = os.path.join(HERE, "nets")
GUIDE = os.path.join(NETS, "guide.txt")         # proof guide: used by book_prove.py
CHAMPION = os.path.join(NETS, "champion.txt")   # 황혼 대표: the strongest player so far
DATA = os.path.join(HERE, "results", "hwanghon_data.npz")
LABELS = os.path.join(HERE, "results", "labels", "cert_11_11_5.jsonl")
LOG = os.path.join(HERE, "results", "hwanghon.jsonl")
N = 11


def log(rec):
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False), flush=True)


HISTORY = os.path.join(HERE, "HWANGHON.md")
MARK = "<!-- 아래는 hwanghon.py가 자동으로 다시 쓴다. 직접 고치지 말 것. -->"


def history_rows():
    """one row per 황혼 version, from hwanghon.jsonl (data -> train -> eval -> promote/kept)"""
    rows, data, by = [], None, {}
    if not os.path.exists(LOG):
        return rows
    for l in open(LOG, encoding="utf-8"):
        try:
            e = json.loads(l)
        except json.JSONDecodeError:
            continue
        if e["event"] == "data":
            data = e
        elif e["event"] == "train":
            r = {"version": os.path.basename(e["out"]).replace(".pth", ""), "trained": e["time"],
                 "init": os.path.basename(e["init"]), "steps": e["steps"], "sec": e["sec"], "samples": e["samples"], "data": data}
            by[e["out"]] = r; rows.append(r)
        elif e["event"] == "eval" and e["model"] in by:
            by[e["model"]]["eval"] = e
        elif e["event"] == "promote" and e["guide"] in by:
            by[e["guide"]]["result"] = ("안내자 승격", e["time"])
        elif e["event"] == "champion" and e["model"] in by:
            r0 = by[e["model"]].get("result")
            by[e["model"]]["result"] = ((r0[0] + " · 대표 승격") if r0 else "대표 승격", e["time"])
        elif e["event"] == "kept" and rows and "result" not in rows[-1]:
            rows[-1]["result"] = ("유지 (통과 못함)", e["time"])
    return rows


def write_history():
    if not os.path.exists(HISTORY):
        return
    head = open(HISTORY, encoding="utf-8").read().split(MARK)[0]
    out = [MARK, "", "## 버전 기록 (자동)", "",
           f"현재 증명 안내자: `{os.path.basename(current_guide())}` · 현재 황혼 대표: `{os.path.basename(current_champion()).replace('v3_ep530.pth', '(아직 없음, 정오)')}`", "",
           "| 버전 | 학습 시각 | 출발 | 학습 표본 | 안내자와 대국 | 대표와 대국 | 정오와 대국 | 흑 수 1순위 | 흑 위협 1순위 | 백 수비 1순위 | 결과 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    pct = lambda d, k: f"{100 * d[k]['top1']:.1f}%" if d and k in d else "–"
    for r in history_rows():
        ev = r.get("eval") or {}
        vs, vg, vc = ev.get("vs_jeongo"), ev.get("vs_guide"), ev.get("vs_champion")
        j, h = ev.get("heldout_guide") or ev.get("heldout_jeongo"), ev.get("heldout_hwanghon")
        cell = lambda k: f"{pct(j, k)} → {pct(h, k)}" if j else "–"
        d = r.get("data") or {}
        res = r.get("result")
        out.append(f"| {r['version']} | {r['trained']} | {r['init']} | {format(d['samples'], ',') if d.get('samples') else '–'} | "
                   + (f"{vg['win']}-{vg['draw']}-{vg['loss']} ({vg['score']:.2f})" if vg else "–") + " | "
                   + (f"{vc['win']}-{vc['draw']}-{vc['loss']} ({vc['score']:.2f})" if vc else "–") + " | "
                   + (f"{vs['win']}-{vs['draw']}-{vs['loss']} ({vs['score']:.2f})" if vs else "평가 전")
                   + f" | {cell('black_move')} | {cell('black_threat')} | {cell('white_defence')} | "
                   + (f"{res[0]} ({res[1][5:16]})" if res else "–") + " |")
    out += ["", "수 맞히기 칸은 그때의 안내자 → 이 후보 (같은 시험 국면, 학습에 쓰지 않은 증명 국면). 2026-12-12 09시 이전 행은 정오 → 후보이고 시험 국면이 라운드마다 달랐다.", ""]
    with open(HISTORY + ".tmp", "w", encoding="utf-8") as f:
        f.write(head + "\n".join(out))
    os.replace(HISTORY + ".tmp", HISTORY)


def versions():
    return sorted(glob.glob(os.path.join(NETS, "hwanghon_v*.pth")))


def current_guide():
    if os.path.exists(GUIDE):
        p = open(GUIDE, encoding="utf-8").read().strip()
        if os.path.exists(p):
            return p
    return JEONGO


# ---------------------------------------------------------------- data
def current_champion():
    """황혼 대표 (the version that beat the previous champion clearly); 정오 until the first one"""
    if os.path.exists(CHAMPION):
        p = open(CHAMPION, encoding="utf-8").read().strip()
        if os.path.exists(p):
            return p
    return JEONGO


def cmd_data(a):
    subprocess.run([sys.executable, os.path.join(HERE, "mnk_labels.py"), "certs"], check=True)
    boards, tomove, moves, values, kinds = [], [], [], [], []
    for l in open(LABELS, encoding="utf-8"):
        d = json.loads(l)
        b = np.zeros((N, N), np.int8)
        for r, c in d["black"]: b[r, c] = 1
        for r, c in d["white"]: b[r, c] = 2
        if d["to_move"] == 0:
            r, c = d["win_moves"][0]; kind = 0 if "threat" not in d else 1
        else:
            if not d.get("replies"):
                continue
            r, c, _ = max(d["replies"], key=lambda x: x[2]); kind = 2
        boards.append(b); tomove.append(d["to_move"]); moves.append(r * N + c)
        values.append(1.0 if d["to_move"] == 0 else -1.0); kinds.append(kind)
    np.savez_compressed(DATA, boards=np.array(boards), to_move=np.array(tomove, np.int8),
                        moves=np.array(moves, np.int16), values=np.array(values, np.float32), kind=np.array(kinds, np.int8))
    k = np.array(kinds)
    log({"event": "data", "samples": len(moves), "black_moves": int((k == 0).sum()), "black_threats": int((k == 1).sum()),
         "white_defences": int((k == 2).sum())})


# ---------------------------------------------------------------- nets
def torch_setup(a):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.gpu_frac)   # the GPU is shared with other training
    return torch, dev


def load_net(torch, path, dev):
    sys.path.insert(0, V2); sys.path.insert(1, os.path.join(V2, "v3"))
    cwd = os.getcwd(); os.chdir(V2)
    from alphago_lee import board_to_input_array_from_numeric
    from net_v3 import NetV3
    os.chdir(cwd)
    m = NetV3(); m.load_state_dict(torch.load(path, map_location=dev)); m.to(dev)
    return m, board_to_input_array_from_numeric


def sym(b, mv, t):
    r, c = divmod(int(mv), N)
    if t & 1: b = b[::-1, :]; r = N - 1 - r
    if t & 2: b = b[:, ::-1]; c = N - 1 - c
    if t & 4: b = b.T; r, c = c, r
    return np.ascontiguousarray(b), r * N + c


class Data:
    def __init__(self, enc, dev, torch):
        d = np.load(DATA)
        self.b, self.tm, self.mv, self.v, self.kind = d["boards"], d["to_move"], d["moves"].astype(np.int64), d["values"], d["kind"]
        # held-out = positions whose board hash falls in 1 of 10 buckets: a position stays on the
        # same side of the split however much data is added later, so every version is scored on
        # the same positions (plus new ones) and is never trained on a held-out position
        import zlib
        bucket = np.array([zlib.crc32(b.tobytes() + bytes([int(t)])) % 10 for b, t in zip(self.b, self.tm)])
        self.test, self.train = np.nonzero(bucket == 0)[0], np.nonzero(bucket != 0)[0]
        self.enc, self.dev, self.torch = enc, dev, torch

    def batch(self, ids, rng=None):
        xs, ys = [], []
        for i in ids:
            b, m = sym(self.b[i], self.mv[i], int(rng.integers(8))) if rng is not None else (self.b[i], self.mv[i])
            xs.append(self.enc(b, 'X' if self.tm[i] == 0 else 'O')); ys.append(m)
        t = self.torch
        return (t.from_numpy(np.stack(xs)).float().to(self.dev), t.tensor(ys, device=self.dev),
                t.from_numpy(self.v[ids]).to(self.dev))


def accuracy(torch, net, data):
    """top-1 / top-3 on the held-out labels, per kind, and value sign accuracy"""
    net.eval(); res = {}
    names = {0: "black_move", 1: "black_threat", 2: "white_defence"}
    with torch.inference_mode():
        for k, name in names.items():
            ids = np.array([i for i in data.test if data.kind[i] == k])
            if not len(ids):
                continue
            t1 = t3 = vs = 0
            for s in range(0, len(ids), 128):
                x, y, v = data.batch(ids[s:s + 128])
                lp, pv = net(x)
                top = lp.topk(3, dim=1).indices
                t1 += (top[:, 0] == y).sum().item(); t3 += (top == y[:, None]).any(1).sum().item()
                vs += (torch.sign(pv.reshape(-1)) == torch.sign(v)).sum().item()
            res[name] = {"n": len(ids), "top1": round(t1 / len(ids), 4), "top3": round(t3 / len(ids), 4), "value_sign": round(vs / len(ids), 4)}
    net.train()
    return res


def cmd_train(a):
    torch, dev = torch_setup(a)
    import torch.nn.functional as F
    init = a.init or current_guide()   # the latest PROMOTED version (else 정오), never a rejected candidate
    student, enc = load_net(torch, init, dev)
    teacher, _ = load_net(torch, JEONGO, dev); teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    data = Data(enc, dev, torch)
    rng = np.random.default_rng(int(time.time()))
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    student.train(); step, t0 = 0, time.time()
    for ep in range(a.epochs):
        order = rng.permutation(data.train)
        for s in range(0, len(order), a.batch):
            x, y, v = data.batch(order[s:s + a.batch], rng)
            lp, pv = student(x)
            with torch.no_grad():
                tlp, tv = teacher(x)
            ce = F.nll_loss(lp, y)
            kl = F.kl_div(lp, tlp, log_target=True, reduction="batchmean")
            # value: follow 정오's judgement (proven positions are all "black wins", and training
            # the value head on them saturated it at +1 for every position, which blinds search)
            vl = F.mse_loss(pv.reshape(-1), tv.reshape(-1) if a.value_target == "teacher" else v)
            loss = ce + a.kl_w * kl + a.val_w * vl
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if step % 100 == 0:
                print(f"ep {ep} step {step} ce {ce.item():.3f} kl {kl.item():.3f} value {vl.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
            if a.steps and step >= a.steps:
                break
        if a.steps and step >= a.steps:
            break
    if a.steps:
        print(f"smoke test: {step} steps in {time.time() - t0:.0f}s, nothing saved", flush=True)
        return None
    os.makedirs(NETS, exist_ok=True)
    trained = sum(1 for l in open(LOG, encoding="utf-8") if '"event": "train"' in l) if os.path.exists(LOG) else 0
    out = os.path.join(NETS, f"hwanghon_v{trained + 1:03d}.pth")
    torch.save(student.state_dict(), out)
    log({"event": "train", "out": out, "init": init, "steps": step, "sec": round(time.time() - t0), "samples": len(data.train),
         "lr": a.lr, "kl_w": a.kl_w, "val_w": a.val_w, "epochs": a.epochs})
    return out


# ---------------------------------------------------------------- games (policy only)
def five_at(b, r, c, who):
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        n = 1
        for s in (1, -1):
            rr, cc = r + s * dr, c + s * dc
            while 0 <= rr < N and 0 <= cc < N and b[rr, cc] == who:
                n += 1; rr += s * dr; cc += s * dc
        if n >= 5:
            return True
    return False


def play(torch, nets, enc, dev, opening):
    """nets = (black, white); greedy policy moves after the opening; returns 1 black win, -1 white, 0 draw"""
    b = np.zeros((N, N), np.int8)
    for i, (r, c) in enumerate(opening):
        b[r, c] = 1 if i % 2 == 0 else 2
    ply = len(opening)
    while ply < N * N:
        me = ply % 2
        x = torch.from_numpy(enc(b, 'X' if me == 0 else 'O')[None]).float().to(dev)
        with torch.inference_mode():
            lp, _ = nets[me](x)
        p = lp.reshape(-1).cpu().numpy()
        p[b.reshape(-1) != 0] = -1e9
        mv = int(p.argmax()); r, c = divmod(mv, N)
        b[r, c] = 1 if me == 0 else 2
        if five_at(b, r, c, 1 if me == 0 else 2):
            return 1 if me == 0 else -1
        ply += 1
    return 0


def make_searcher(torch, enc, dev, sims, topk):
    """Gumbel top-k search with sequential halving (games/mnk_gumbel.py) driven by a NetV3
    (정오 / 황혼): `sims` network evaluations per move, the `topk` best root moves by
    policy considered. Deterministic (no Gumbel noise) for evaluation games; the tactical rule
    of mnk_gumbel (complete a line if possible, else block a single completing cell) applies."""
    import mnk_gumbel as mg
    g = mg.Game(N, N, 5)

    class Search(mg.Gumbel):
        def __init__(self, net):
            super().__init__(g, None, sims, topk)
            self.v3 = net

        def expand(self, nd):
            if nd.term is not None:
                nd.v = nd.term
                return nd.v
            nd.moves, _ = g.legal(nd.flat, nd.p)
            b = nd.flat.reshape(N, N).astype(np.int8)
            x = torch.from_numpy(enc(b, 'X' if nd.p == 1 else 'O')[None]).float().to(dev)
            with torch.inference_mode():
                lp, v = self.v3(x)
            lg = lp[0].float().cpu().numpy().astype(np.float64)[nd.moves]
            nd.logits = lg
            e = np.exp(lg - lg.max())
            nd.prior = e / e.sum()
            nd.v = float(v.reshape(-1)[0])
            return nd.v

    def play_search(nets, opening):
        flat = np.zeros(N * N, np.int8)
        for i, (r, c) in enumerate(opening):
            flat[r * N + c] = 1 if i % 2 == 0 else 2
        searchers = (Search(nets[0]), Search(nets[1]))
        ply = len(opening)
        while ply < N * N:
            p = 1 if ply % 2 == 0 else 2
            root = mg.Node(flat.copy(), p, None)
            i, _ = searchers[p - 1].run(root, greedy=True)
            flat[int(root.moves[i])] = p
            if g.won(flat, p):
                return 1 if p == 1 else -1
            ply += 1
        return 0
    return play_search


def openings(count, seed=7):
    """random 4-stone openings near the centre (the same list for every evaluation)"""
    rnd, out = random.Random(seed), []
    while len(out) < count:
        cells = [(r, c) for r in range(3, 8) for c in range(3, 8)]
        rnd.shuffle(cells)
        out.append(cells[:4])
    return out


def cmd_eval(a, cand=None):
    torch, dev = torch_setup(a)
    cand = cand or (versions()[-1] if versions() else None)
    if not cand:
        print("no 황혼 version to evaluate"); return None
    base, enc = load_net(torch, JEONGO, dev); base.eval()
    net, _ = load_net(torch, cand, dev); net.eval()
    data = Data(enc, dev, torch)
    acc_base, acc_new = accuracy(torch, base, data), accuracy(torch, net, data)
    guide = current_guide()             # the model the candidate would replace, on the same held-out set
    gnet = base
    if guide == JEONGO:
        acc_guide = acc_base
    else:
        gnet, _ = load_net(torch, guide, dev); gnet.eval()
        acc_guide = accuracy(torch, gnet, data)

    play_search = make_searcher(torch, enc, dev, a.search_sims, a.search_topk) if a.search_sims > 0 else None

    def match(opp, n_games):
        """candidate vs opp from the fixed openings, colours swapped; score for the candidate.
        With --search-sims > 0 both sides play with Gumbel search, else with the raw policy."""
        w = d = l = 0
        for op in openings(n_games // 2):
            for nets, sign in (((net, opp), 1), ((opp, net), -1)):      # candidate black, then white
                res = (play_search(nets, op) if play_search else play(torch, nets, enc, dev, op)) * sign
                w += res > 0; l += res < 0; d += res == 0
        g = w + d + l
        return {"games": g, "win": int(w), "draw": int(d), "loss": int(l), "score": round((w + 0.5 * d) / g, 3)}

    # promotion: not weaker than the CURRENT guide (the line should get stronger), and a floor
    # against 정오 so that small losses cannot pile up version after version
    vs_guide = match(gnet, a.games)
    champion = current_champion()
    if guide == JEONGO:
        vs_jeongo = vs_guide
    elif champion == JEONGO:
        vs_jeongo = match(base, a.games)          # also the champion match: full length
    else:
        vs_jeongo = match(base, a.jeongo_games)
    if champion == guide:
        vs_champion = vs_guide
    elif champion == JEONGO:
        vs_champion = vs_jeongo
    else:
        cnet, _ = load_net(torch, champion, dev); cnet.eval()
        vs_champion = match(cnet, a.games)
    top = lambda acc: acc.get("black_move", {}).get("top1", 0) + acc.get("white_defence", {}).get("top1", 0)
    better = top(acc_new) > top(acc_guide)   # must beat the CURRENT guide, not just 정오
    rec = {"event": "eval", "model": cand, "vs_guide": vs_guide, "vs_jeongo": vs_jeongo,
           "champion": os.path.basename(champion), "vs_champion": vs_champion,
           # 황혼 대표: clearly stronger than the current champion (0.55 over 200 games), above the 정오 floor
           "pass_champion": bool(vs_champion["score"] >= a.champion_score and vs_jeongo["score"] >= a.jeongo_floor),
           "heldout_jeongo": acc_base, "heldout_hwanghon": acc_new, "guide": os.path.basename(guide),
           "heldout_guide": acc_guide, "predicts_better": bool(better),
           "pass": bool(vs_guide["score"] >= a.min_score and vs_jeongo["score"] >= a.jeongo_floor and better)}
    log(rec)
    return rec


def cmd_promote(rec):
    """two separate promotions: proof guide (predicts the proof better, not weaker) and
    황혼 대표 (clearly stronger player). A candidate that wins neither is deleted."""
    kept = False
    os.makedirs(NETS, exist_ok=True)
    if rec and rec["pass"]:
        with open(GUIDE, "w", encoding="utf-8") as f:
            f.write(rec["model"])
        log({"event": "promote", "guide": rec["model"]}); kept = True
    if rec and rec.get("pass_champion"):
        with open(CHAMPION, "w", encoding="utf-8") as f:
            f.write(rec["model"])
        log({"event": "champion", "model": rec["model"]}); kept = True
    if not kept:
        log({"event": "kept", "guide": current_guide(), "champion": current_champion(), "reason": "candidate did not pass"})
        if rec and os.path.exists(rec["model"]) and rec["model"] not in (current_guide(), current_champion()):
            os.remove(rec["model"])   # this round's rejected candidate (its scores stay in the log)
    write_history()


def cmd_all(a):
    cmd_data(a)
    out = cmd_train(a)
    if a.steps:
        return
    cmd_promote(cmd_eval(a, out))


def seen_positions():
    """distinct positions the proof runs have searched so far: the sum over run directories of
    the latest "distinct" estimate (runs with the position counter only)"""
    tot = 0
    for p in glob.glob(os.path.join(HERE, "results", "runs", "*", "progress.jsonl")):
        last = None
        with open(p, encoding="utf-8") as f:
            for line in f:
                if '"distinct"' in line:
                    last = line
        if last:
            try:
                tot += json.loads(last).get("distinct") or 0
            except json.JSONDecodeError:
                pass
    return tot


def cmd_loop(a):
    """retrain after each newly verified ladder step, and also every --every-distinct new
    positions searched (periodic rounds use --round-epochs epochs from the latest 황혼)"""
    path = os.path.join(HERE, "results", "ladder.jsonl")
    def verified():
        if not os.path.exists(path):
            return 0
        return sum(1 for l in open(path, encoding="utf-8") if '"verified": true' in l)
    seen_steps = verified() if a.skip_existing else -1
    base = seen_positions()
    log({"event": "loop_start", "every_distinct": a.every_distinct, "seen_positions": base})
    while True:
        v, s = verified(), seen_positions()
        reason = "ladder step verified" if v != seen_steps else                  f"{s - base:,} new positions searched" if s - base >= a.every_distinct else None
        if reason:
            seen_steps, base = v, s
            log({"event": "round", "reason": reason, "seen_positions": s})
            epochs = a.epochs
            if reason != "ladder step verified":
                a.epochs = a.round_epochs
            try:
                cmd_all(a)
            finally:
                a.epochs = epochs
        time.sleep(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train", "eval", "all", "loop"])
    ap.add_argument("--init", help="start from this checkpoint (default: latest 황혼, else 정오)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-w", type=float, default=0.5)
    ap.add_argument("--val-w", type=float, default=0.5)
    ap.add_argument("--games", type=int, default=120, help="evaluation games vs 정오 (half the openings, both colours)")
    ap.add_argument("--min-score", type=float, default=0.47, help="needed score against the current guide")
    ap.add_argument("--jeongo-games", type=int, default=60, help="games against 정오 (when the guide is not 정오)")
    ap.add_argument("--jeongo-floor", type=float, default=0.40, help="needed score against 정오")
    ap.add_argument("--champion-score", type=float, default=0.55, help="needed score against the current 황혼 대표")
    ap.add_argument("--value-target", choices=["teacher", "proof"], default="teacher", help="value head target: 정오's value (default) or the proven result")
    ap.add_argument("--search-sims", type=int, default=0, help="Gumbel search: network evaluations per move in evaluation games (0 = raw policy)")
    ap.add_argument("--search-topk", type=int, default=4, help="Gumbel search: root moves considered (top-k by policy)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-frac", type=float, default=0.3, help="cap on this process's share of GPU memory")
    ap.add_argument("--steps", type=int, default=0, help="stop training after this many steps (smoke test, no save)")
    ap.add_argument("--skip-existing", action="store_true", help="loop: wait for the next step before the first round")
    ap.add_argument("--every-distinct", type=int, default=5_000_000, help="loop: also retrain after this many new positions searched")
    ap.add_argument("--round-epochs", type=int, default=1, help="loop: epochs for the periodic (position-count) rounds")
    a = ap.parse_args()
    if a.cmd == "data": cmd_data(a)
    elif a.cmd == "train": cmd_train(a)
    elif a.cmd == "eval": cmd_promote(cmd_eval(a))
    elif a.cmd == "all": cmd_all(a)
    else: cmd_loop(a)


if __name__ == "__main__":
    main()
