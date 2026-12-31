import csv, statistics
from pathlib import Path
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results/scores.csv", encoding="utf-8")))
models = {}
for r in rows:
    if r["error"]:
        continue
    d = models.setdefault(r["model"], {"lat": [], "tps": [], "f1": []})
    d["lat"].append(float(r["latency_s"]))
    if r["tokens_per_sec"]:
        d["tps"].append(float(r["tokens_per_sec"]))
    d["f1"].append(float(r["keyword_f1"]))

names = list(models.keys())
Path("results").mkdir(exist_ok=True)
COLORS = ["#4285F4", "#FF6B35", "#2E8B57"]

def bar(vals, errs, ylabel, title, fname):
    plt.figure(figsize=(8, 5))
    plt.bar(names, vals, yerr=errs, capsize=6, color=COLORS[:len(names)])
    plt.ylabel(ylabel); plt.title(title)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout(); plt.savefig(f"results/{fname}", dpi=150); plt.close()

lat = [statistics.mean(models[n]["lat"]) for n in names]
lat_e = [statistics.pstdev(models[n]["lat"]) for n in names]
bar(lat, lat_e, "Average latency (s)", "Average latency per model (lower is better)", "latency_chart.png")

tps = [statistics.mean(models[n]["tps"]) if models[n]["tps"] else 0 for n in names]
tps_e = [statistics.pstdev(models[n]["tps"]) if models[n]["tps"] else 0 for n in names]
bar(tps, tps_e, "Avg tokens/sec", "Average throughput per model (higher is better)", "throughput_chart.png")

f1 = [statistics.mean(models[n]["f1"]) for n in names]
f1_e = [statistics.pstdev(models[n]["f1"]) for n in names]
bar(f1, f1_e, "Avg keyword F1", "Answer quality vs reference (higher is better)", "accuracy_chart.png")

print("Saved 3 charts to results/")
