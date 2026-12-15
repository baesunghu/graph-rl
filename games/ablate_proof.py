"""Ablation: does the proof data help 황혼? Re-train v008's round (same init v007, same 40
self-play shards) with --proof-w 0, into results/ablation_proof/, without touching the
promotion log, guide or champion. Then compare with v008 (proof-w 0.5):
  1. policy-only matches vs 정오 and head-to-head (hwanghon.play_match)
  2. top-1 accuracy on held-out proof moves (crc32 bucket 0, same split as hwanghon.py)

Usage: python games/ablate_proof.py train | eval
"""
import glob, json, os, sys, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hwanghon as H
import hwanghon_selfplay as S

OUTDIR = os.path.join(HERE, "results", "ablation_proof")
V007 = os.path.join(H.NETS, "hwanghon_v007.pth")
V008 = os.path.join(H.NETS, "hwanghon_v008.pth")
CUTOFF = "sp_20261214_094756"          # v008's training started 11:11:40 - 5024 s


def train(tag="noproof", proof_w=0.0, proof_frac=0.25, proof_val_w=0.0):
    os.makedirs(OUTDIR, exist_ok=True)
    shards = sorted(s for s in glob.glob(os.path.join(S.SP, "sp_*.npz")) if os.path.basename(s) < CUTOFF)[-40:]
    print("shards", os.path.basename(shards[0]), "..", os.path.basename(shards[-1]), len(shards), flush=True)
    real_glob = glob.glob
    S.glob.glob = lambda pat: shards if "sp_" in pat else real_glob(pat)
    H.current_guide = lambda: V007
    H.NETS, H.LOG = OUTDIR, os.path.join(OUTDIR, "log.jsonl")
    import argparse
    ap = argparse.ArgumentParser()
    for k, v in dict(buffer_shards=40, epochs=1, batch=128, lr=5e-5, kl_w=0.1, val_w=1.0, proof_w=proof_w, proof_frac=proof_frac, proof_val_w=proof_val_w,
                     device="cuda", gpu_frac=0.35).items():
        ap.add_argument("--" + k.replace("_", "-"), default=v, type=type(v))
    a = ap.parse_args([])
    torch, dev = H.torch_setup(a)
    out = S.train(a, torch, dev)
    os.replace(out, os.path.join(OUTDIR, tag + ".pth"))
    print("saved", os.path.join(OUTDIR, tag + ".pth"), flush=True)


def evaluate(n_openings=200):
    import argparse
    a = argparse.Namespace(device="cuda", gpu_frac=0.2)
    torch, dev = H.torch_setup(a)
    nets, enc = {}, None
    for name, path in (("jeongo", H.JEONGO), ("v007", V007), ("v008_proof", V008), ("noproof", os.path.join(OUTDIR, "noproof.pth"))):
        nets[name], enc = H.load_net(torch, path, dev); nets[name].eval()
    data = H.Data(enc, dev, torch)
    res = {"heldout": {k: H.accuracy(torch, n, data) for k, n in nets.items()}}

    def match(x, y):
        w = d = l = 0
        for op in H.openings(n_openings, seed=11):
            for pair, sign in (((nets[x], nets[y]), 1), ((nets[y], nets[x]), -1)):
                r = H.play(torch, pair, enc, dev, op) * sign
                w += r > 0; l += r < 0; d += r == 0
        g = w + d + l
        return {"games": g, "win": int(w), "draw": int(d), "loss": int(l), "score": round((w + 0.5 * d) / g, 3)}
    for x, y in (("v008_proof", "jeongo"), ("noproof", "jeongo"), ("noproof", "v008_proof"), ("v008_proof", "v007"), ("noproof", "v007")):
        res[f"{x}_vs_{y}"] = match(x, y); print(x, "vs", y, res[f"{x}_vs_{y}"], flush=True)
    for k, v in res["heldout"].items():
        print(k, v, flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "eval.json"), "w"), indent=1)


def evaluate_heavy(n_openings=200, sims=16, topk=8):
    """the 'heavy' net (proof share 50 %, proven values) vs v008 and 정오: policy-only, then search"""
    import argparse, time
    a = argparse.Namespace(device="cuda", gpu_frac=0.2)
    torch, dev = H.torch_setup(a)
    nets, enc = {}, None
    for name, path in (("jeongo", H.JEONGO), ("v008_proof", V008), ("noproof", os.path.join(OUTDIR, "noproof.pth")), ("heavy", os.path.join(OUTDIR, "heavy.pth"))):
        nets[name], enc = H.load_net(torch, path, dev); nets[name].eval()
    ps = H.make_searcher(torch, enc, dev, sims, topk)
    pol = lambda pair, op: H.play(torch, pair, enc, dev, op)
    res, out = {}, os.path.join(OUTDIR, "eval_heavy.json")
    for mode, fn in (("policy", pol), ("search16", ps)):
        for x, y in (("heavy", "v008_proof"), ("heavy", "noproof"), ("heavy", "jeongo")):
            w = d = l = 0; t0 = time.time()
            for op in H.openings(n_openings, seed=11):
                for pair, sign in (((nets[x], nets[y]), 1), ((nets[y], nets[x]), -1)):
                    r = fn(pair, op) * sign
                    w += r > 0; l += r < 0; d += r == 0
            g = w + d + l
            res[f"{mode}:{x}_vs_{y}"] = {"games": g, "win": int(w), "draw": int(d), "loss": int(l), "score": round((w + 0.5 * d) / g, 3), "sec": round(time.time() - t0)}
            print(mode, x, "vs", y, res[f"{mode}:{x}_vs_{y}"], flush=True)
            json.dump(res, open(out, "w"), indent=1)


def evaluate_search(n_openings=200, sims=16, topk=8):
    """the same comparison with Gumbel search on both sides (each net uses its own value head)"""
    import argparse, time
    a = argparse.Namespace(device="cuda", gpu_frac=0.2)
    torch, dev = H.torch_setup(a)
    nets, enc = {}, None
    for name, path in (("jeongo", H.JEONGO), ("v008_proof", V008), ("noproof", os.path.join(OUTDIR, "noproof.pth"))):
        nets[name], enc = H.load_net(torch, path, dev); nets[name].eval()
    ps = H.make_searcher(torch, enc, dev, sims, topk)
    res = {}
    for x, y in (("noproof", "v008_proof"), ("v008_proof", "jeongo"), ("noproof", "jeongo")):
        w = d = l = 0; t0 = time.time()
        for op in H.openings(n_openings, seed=11):
            for pair, sign in (((nets[x], nets[y]), 1), ((nets[y], nets[x]), -1)):
                r = ps(pair, op) * sign
                w += r > 0; l += r < 0; d += r == 0
        g = w + d + l
        res[f"{x}_vs_{y}"] = {"games": g, "win": int(w), "draw": int(d), "loss": int(l), "score": round((w + 0.5 * d) / g, 3), "sec": round(time.time() - t0)}
        print(x, "vs", y, res[f"{x}_vs_{y}"], flush=True)
        json.dump(res, open(os.path.join(OUTDIR, f"eval_search{sims}.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "train_heavy":     # proof share 50 %, policy weight 1.0, proven results as value targets
        train("heavy", proof_w=1.0, proof_frac=0.5, proof_val_w=1.0)
    elif sys.argv[1] == "eval":
        evaluate()
    elif sys.argv[1] == "eval_heavy":
        evaluate_heavy()
    elif sys.argv[1] == "search":
        evaluate_search()
