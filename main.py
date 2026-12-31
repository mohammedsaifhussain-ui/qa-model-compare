import subprocess, sys
for s in ["app.py", "evaluation.py", "charts.py"]:
    print(f"\n=== Running {s} ===")
    subprocess.run([sys.executable, s], check=True)
print("\nPipeline complete. See results/ folder.")
