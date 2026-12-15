import json, re, sys
sys.path.insert(0, ".")
from rapfi_multipv import ask
base = open("results/quasi500/spine_line.txt").read().split()[:30] + ["5,9"]
for rep in ["6,6", "7,7", "8,8", "9,3", "9,9", "8,10", "4,10"]:
    mv = [tuple(map(int, x.split(","))) for x in base + [rep]]
    try: r = ask(mv, 50_000_000, 1, 4)
    except Exception as ex: print(rep, "fail", ex, flush=True); continue
    m = re.search(r"Eval (\S+)", r["summary"] or ""); e = m.group(1) if m else None
    rec = {"moves": " ".join(base + [rep]), "reply": rep, "eval": e, "best": r["best"], "sec": r["sec"]}
    open("results/quasi500/recheck31.jsonl", "a").write(json.dumps(rec) + "\n")
    print(f"W32 {rep:5s} black eval {e}  best {r['best']}  ({r['sec']}s)", flush=True)
print("ALLDONE", flush=True)
