import csv, json, re
from pathlib import Path
from collections import defaultdict

STOP = set("a an the is are was were be been being to of in on for with by at from as and or but not this that these those it its".split())

def toks(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2]

def f1(pred, ref):
    p, r = set(toks(pred)), set(toks(ref))
    if not p and not r: return 1.0
    if not p or not r: return 0.0
    tp = len(p & r)
    prec, rec = tp / len(p), tp / len(r)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)

rows = list(csv.DictReader(open("results/comparison.csv", encoding="utf-8")))
by_model, out = defaultdict(list), []
for r in rows:
    if r["error"]:
        continue
    s = f1(r["answer"], r["reference"])
    by_model[r["model"]].append(s)
    out.append({**r, "keyword_f1": round(s, 3)})

with open("results/scores.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    w.writeheader(); w.writerows(out)

summary = {m: {"n": len(v), "avg_keyword_f1": round(sum(v) / len(v), 3)} for m, v in by_model.items()}
Path("results/summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
