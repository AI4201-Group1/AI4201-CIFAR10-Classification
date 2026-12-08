"""
One-command finalisation (run from anywhere):   python tools/finalize.py

1. Waits until the ResNet-18-from-scratch ablation has finished all 8 epochs
   (results/logs/history_resnet18_scratch.json -> completed_epochs == 8).
2. Rebuilds AI4201_Project.ipynb (incl. ablation narrative) and executes it in place (~20 min on CPU;
   this re-measures CPU latency with the CPU otherwise idle and regenerates every figure/table in results/).
3. Fills the README results placeholders.
4. Renders the PDFs (docs/build_docs.py fills the remaining {{...}} cells of the report).
5. Rebuilds docs/D8_Presentation.pptx (needs Node.js; uses tools/node_modules/pptxgenjs).
Close other heavy programs while it runs so the latency numbers are clean.
"""
import csv
import json
import os
import re
import subprocess
import sys
import time

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)
HIST = os.path.join(ROOT, "results", "logs", "history_resnet18_scratch.json")


def step(msg):
    print(f"\n=== {time.strftime('%H:%M:%S')}  {msg}", flush=True)


def run(cmd, **kw):
    print("   $", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT, **kw)


step("1/5 Waiting for the ablation to finish (checks every 60 s)")
while True:
    try:
        done = json.load(open(HIST)).get("completed_epochs", 0)
    except (FileNotFoundError, json.JSONDecodeError):
        done = 0
    if done >= 8:
        break
    print(f"   ablation epochs completed: {done}/8", flush=True)
    time.sleep(60)
time.sleep(5)  # let the training process exit and release the CPU

step("2/5 Building and executing the notebook (~20 min)")
run([sys.executable, os.path.join(TOOLS, "build_nb.py")])
run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
     "--ExecutePreprocessor.timeout=-1", "AI4201_Project.ipynb"], env={**os.environ, "PYTHONIOENCODING": "utf-8"})

step("3/5 Filling README results")
M = json.load(open(os.path.join(ROOT, "results", "tables", "final_metrics.json")))
with open(os.path.join(ROOT, "results", "tables", "model_comparison.csv"), encoding="utf-8") as f:
    rows = list(csv.reader(f))
keep = [0, 6, 7, 8]  # model, best val, test acc [CI], test F1 [CI]
table = "| " + " | ".join(rows[0][i] for i in keep) + " |\n|" + "---|" * len(keep) + "\n"
table += "\n".join("| " + " | ".join(r[i] for i in keep) + " |" for r in rows[1:])
readme_p = os.path.join(ROOT, "README.md")
readme = open(readme_p, encoding="utf-8").read()
f = M["resnet18"]
readme = (readme.replace("RESULT_CI_ACC", f"{f['test_acc_ci'][0]:.2f}–{f['test_acc_ci'][1]:.2f}")
                .replace("RESULT_CI_F1", f"{f['test_f1_ci'][0]:.2f}–{f['test_f1_ci'][1]:.2f}")
                .replace("RESULTS_TABLE", table))
open(readme_p, "w", encoding="utf-8").write(readme)

step("4/5 Rendering PDFs")
run([sys.executable, os.path.join(ROOT, "docs", "build_docs.py")])

step("5/5 Rebuilding the presentation")
try:
    env = {**os.environ, "NODE_PATH": os.path.join(TOOLS, "node_modules")}
    if not os.path.isdir(env["NODE_PATH"]):
        run(["npm", "install", "pptxgenjs", "--prefix", TOOLS], shell=(os.name == "nt"))
    run(["node", os.path.join(TOOLS, "build_deck.js")], env=env)
except Exception as e:  # deck is optional for the rest
    print("   !! deck build failed:", e, "-> install Node.js, then: node tools/build_deck.js")

step("Final check for unfilled placeholders")
left = []
for p in ["README.md", "docs/D7_Final_Technical_Report.md", "AI4201_Project.ipynb"]:
    t = open(os.path.join(ROOT, p), encoding="utf-8").read()
    left += [(p, m) for m in set(re.findall(r"\{\{\w+\}\}|RESULTS_TABLE|RESULT_CI_\w+|_PLACEHOLDER|\{ABL_\w+\}", t))]
print("   none - all done" if not left else f"   still unfilled: {left}")
print(f"\nFinal model test acc {f['test_acc']:.2f} %, macro-F1 {f['test_f1']:.2f} %"
      + (f"; ablation (scratch) test acc {M['resnet18_scratch']['test_acc']:.2f} %" if "resnet18_scratch" in M else ""))
