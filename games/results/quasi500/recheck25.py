import json, re, sys
sys.path.insert(0, ".")
from rapfi_multipv import ask
G = open("results/runs/game_rapfi_B500M_W200M_20261214_224418.txt").read().split()
base = G[:24] + ["8,4"]
for rep in ["7,3", "6,2", "7,4", "2,6", "5,3", "1,7", "8,3"]:
    mv = [tuple(map(int, x.split(","))) for x in base + [rep]]
    try: r = ask(mv, 50_000_000, 1, 4)
    except Exception as ex: print(rep, "fail", ex, flush=True); continue
    m = re.search(r"Eval (\S+)", r["summary"] or ""); e = m.group(1) if m else None
    open("results/quasi500/recheck25.jsonl", "a").write(json.dumps({"moves": " ".join(base + [rep]), "reply": rep, "eval": e, "best": r["best"], "sec": r["sec"]}) + "\n")
    print(f"W26 {rep:5s} black eval {e}  best {r['best']}  ({r['sec']}s)", flush=True)
print("ALLDONE", flush=True)
