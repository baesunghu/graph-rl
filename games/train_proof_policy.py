"""Fine-tune 정오 (11x11 v3_ep530) toward moves that verified proofs actually use.

Data: games/results/proof_dataset.npz (proof_dataset.py): black-to-move boards and the move a
verified certificate plays there. Loss per batch (8 board symmetries as augmentation):
  cross-entropy(policy, proof move)
  + kl_w  * KL(teacher policy || student policy)   (teacher = frozen original 정오)
  + val_w * (student value - teacher value)^2
so the network learns proof moves without drifting far from its playing strength.
The original checkpoint is never modified; the result goes to --out.

Usage: python games/train_proof_policy.py [--epochs 3] [--device cuda] [--steps N (smoke test)]
"""
import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = r"C:\Users\My PC\Desktop\final\11x11_v2"
JEONGO = os.path.join(V2, "v3", "model", "v3_ep530.pth")
N = 11


def sym(b, mv, t):
    """apply board symmetry t (0..7) to a board (N,N) and a move index"""
    r, c = divmod(int(mv), N)
    if t & 1: b = b[::-1, :]; r = N - 1 - r
    if t & 2: b = b[:, ::-1]; c = N - 1 - c
    if t & 4: b = b.T; r, c = c, r
    return np.ascontiguousarray(b), r * N + c


def load_net(torch, path, dev):
    sys.path.insert(0, V2); sys.path.insert(1, os.path.join(V2, "v3"))
    cwd = os.getcwd(); os.chdir(V2)
    from alphago_lee import board_to_input_array_from_numeric
    from net_v3 import NetV3
    os.chdir(cwd)
    m = NetV3(); m.load_state_dict(torch.load(path, map_location=dev)); m.to(dev)
    return m, board_to_input_array_from_numeric


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "results", "proof_dataset.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "nets", "jeongo_proof_ft.pth"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl-w", type=float, default=0.5)
    ap.add_argument("--val-w", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=0, help="stop after this many steps (smoke test)")
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    d = np.load(a.data)
    boards, moves = d["boards"], d["moves"].astype(np.int64)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(moves)); cut = len(idx) // 10
    test, train = idx[:cut], idx[cut:]
    student, enc = load_net(torch, JEONGO, dev)
    teacher, _ = load_net(torch, JEONGO, dev); teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    def batch(ids, augment):
        xs, ys = [], []
        for i in ids:
            b, mv = (sym(boards[i], moves[i], int(rng.integers(8))) if augment else (boards[i], moves[i]))
            xs.append(enc(b, 'X')); ys.append(mv)
        return torch.from_numpy(np.stack(xs)).float().to(dev), torch.tensor(ys, device=dev)

    kinds = d["kind"]
    test_b = np.array([i for i in test if kinds[i] == 0])   # black's chosen moves (B records), not forced VCF steps

    def evaluate(net, ids=None):
        ids = test if ids is None else ids
        net.eval(); top1 = top3 = 0
        with torch.inference_mode():
            for s in range(0, len(ids), 256):
                x, y = batch(ids[s:s + 256], False)
                lp, _ = net(x)
                t3 = lp.topk(3, dim=1).indices
                top1 += (t3[:, 0] == y).sum().item(); top3 += (t3 == y[:, None]).any(1).sum().item()
        net.train()
        return top1 / len(ids), top3 / len(ids)

    b1, b3 = evaluate(teacher); bb1, bb3 = evaluate(teacher, test_b)
    print(f"device {dev} | train {len(train)} / held-out {len(test)} (B records {len(test_b)}) | before: "
          f"all top-1 {b1:.3f} top-3 {b3:.3f} | B records top-1 {bb1:.3f} top-3 {bb3:.3f}", flush=True)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    student.train(); step = 0; t0 = time.time()
    for ep in range(a.epochs):
        order = rng.permutation(train)
        for s in range(0, len(order), a.batch):
            x, y = batch(order[s:s + a.batch], True)
            lp, v = student(x)
            with torch.no_grad():
                tlp, tv = teacher(x)
            ce = F.nll_loss(lp, y)
            kl = F.kl_div(lp, tlp, log_target=True, reduction="batchmean")
            vl = F.mse_loss(v, tv)
            loss = ce + a.kl_w * kl + a.val_w * vl
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if step % 50 == 0:
                print(f"ep {ep} step {step} ce {ce.item():.3f} kl {kl.item():.3f} val {vl.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
            if a.steps and step >= a.steps:
                break
        if a.steps and step >= a.steps:
            break
        e1, e3 = evaluate(student); f1, f3 = evaluate(student, test_b)
        print(f"after epoch {ep}: all top-1 {e1:.3f} top-3 {e3:.3f} | B records top-1 {f1:.3f} top-3 {f3:.3f}", flush=True)
    e1, e3 = evaluate(student); f1, f3 = evaluate(student, test_b)
    print(f"final: all top-1 {b1:.3f} -> {e1:.3f}, top-3 {b3:.3f} -> {e3:.3f} | "
          f"B records top-1 {bb1:.3f} -> {f1:.3f}, top-3 {bb3:.3f} -> {f3:.3f}", flush=True)
    if not a.steps:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        torch.save(student.state_dict(), a.out)
        print("saved", a.out)


if __name__ == "__main__":
    main()
