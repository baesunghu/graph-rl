"""Proof-size head: predicts how big the proof below a position is (log of certificate records),
on top of the frozen trunk of the current guide net (정오 / 황혼).

Purpose: lower the growth rate b. At a black node, the book prover orders black's candidate
moves by the predicted proof size of the position after the move (white to move), so it tries
first the moves that leave white the fewest hard replies. The head only changes the ORDER in
which moves are tried; every proof is still checked by the verifiers.

Data: every white-to-move position of every verified certificate (results/labels/
cert_11_11_5.jsonl, field proof_size). Held-out = the same position-hash bucket as hwanghon.py.

Usage: python games/size_head.py [--epochs 4]      -> games/nets/size_head.pth
"""
import argparse, json, os, sys, time, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hwanghon as H

OUT = os.path.join(HERE, "nets", "size_head.pth")
N = 11


def build_head(torch, ch=128):
    nn = torch.nn
    return nn.Sequential(nn.Conv2d(ch, 16, 1), nn.ReLU(), nn.Flatten(), nn.Linear(16 * N * N, 64), nn.ReLU(), nn.Linear(64, 1))


def load_data():
    boards, y = [], []
    for l in open(H.LABELS, encoding="utf-8"):
        d = json.loads(l)
        if d["to_move"] != 1:
            continue
        b = np.zeros((N, N), np.int8)
        for r, c in d["black"]: b[r, c] = 1
        for r, c in d["white"]: b[r, c] = 2
        boards.append(b); y.append(np.log1p(d["proof_size"]))
    return np.array(boards), np.array(y, np.float32)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gpu-frac", type=float, default=0.3)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch, dev = H.torch_setup(a)
    trunk_path = H.current_guide()
    net, enc = H.load_net(torch, trunk_path, dev); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    boards, y = load_data()
    bucket = np.array([zlib.crc32(b.tobytes() + bytes([1])) % 10 for b in boards])
    test, train = np.nonzero(bucket == 0)[0], np.nonzero(bucket != 0)[0]
    print(f"{len(y)} positions (train {len(train)}, held-out {len(test)}), trunk {os.path.basename(trunk_path)}", flush=True)

    def feats(ids, aug=None):
        xs = []
        for i in ids:
            b = boards[i]
            if aug is not None:
                t = int(aug.integers(8))
                if t & 1: b = b[::-1, :]
                if t & 2: b = b[:, ::-1]
                if t & 4: b = b.T
                b = np.ascontiguousarray(b)
            xs.append(enc(b, 'O'))
        x = torch.from_numpy(np.stack(xs)).float().to(dev)
        with torch.no_grad():
            return net._trunk(x)

    head = build_head(torch).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=a.lr)
    rng = np.random.default_rng(0)
    yt = torch.from_numpy(y).to(dev)

    def evaluate():
        head.eval(); pr = []
        with torch.no_grad():
            for s in range(0, len(test), 256):
                pr.append(head(feats(test[s:s + 256])).reshape(-1).cpu().numpy())
        head.train()
        pr = np.concatenate(pr)
        return spearman(pr, y[test]), float(np.sqrt(np.mean((pr - y[test]) ** 2)))

    print("before: spearman %.3f rmse %.3f (baseline rmse %.3f)" % (*evaluate(), float(np.std(y[test]))), flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        order = rng.permutation(train)
        for s in range(0, len(order), a.batch):
            ids = order[s:s + a.batch]
            loss = torch.nn.functional.mse_loss(head(feats(ids, rng)).reshape(-1), yt[ids])
            opt.zero_grad(); loss.backward(); opt.step()
        sp, rm = evaluate()
        print(f"epoch {ep}: held-out spearman {sp:.3f} rmse {rm:.3f} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save({"head": head.state_dict(), "trunk": trunk_path, "spearman": sp, "rmse": rm, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
