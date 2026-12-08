"""Builds AI4201_Project.ipynb from tools/nb_cells.py + tools/narrative.py (fills ablation numbers if available)."""
import json
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "AI4201_Project.ipynb")

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

exec(open(os.path.join(HERE, "nb_cells.py"), encoding="utf-8").read())
exec(open(os.path.join(HERE, "narrative.py"), encoding="utf-8").read())

hp = os.path.join(ROOT, "results", "logs", "history_resnet18_scratch.json")
h = json.load(open(hp)) if os.path.exists(hp) else None
if h and h.get("completed_epochs") == 8:
    v = h["best_val_acc"]
    ep1 = h["val_acc"][0]
    if v > 83.52:
        verdict = (f"**architecture helped** ({v:.2f} % val vs 83.52 %), **pre-training helped further** "
                   f"({93.64-v:+.2f} pp val for Exp 4; scratch reaches only {ep1:.1f} % after epoch 1 vs 82.2 %)")
        concl = (f": the ablation shows the residual architecture alone reaches {v:.2f} % validation accuracy and "
                 f"ImageNet pre-training adds a further {93.64-v:.2f} points, mainly by converging much faster")
    else:
        verdict = (f"**architecture alone gave no gain** in 8 epochs ({v:.2f} % val vs 83.52 %); **pre-training explains "
                   f"the whole improvement** ({93.64-v:+.2f} pp val; scratch reaches only {ep1:.1f} % after epoch 1 vs 82.2 %)")
        concl = (f": the ablation shows the same ResNet-18 trained from scratch reaches only {v:.2f} % validation accuracy "
                 f"in the same 8-epoch budget, no better than the custom CNN, so the gain comes from ImageNet pre-training, "
                 f"mainly through much faster convergence")
    tok = {"ABL_VAL_DELTA": f"{v-83.52:+.2f}", "ABL_TEST_DELTA": "see §9.1 (McNemar table)",
           "ABL_VERDICT": verdict, "ABL_CONCL": concl}
else:
    tok = {"ABL_VAL_DELTA": "n/a", "ABL_TEST_DELTA": "n/a",
           "ABL_VERDICT": "run `experiments/ablation_resnet18_scratch.py`", "ABL_CONCL": ""}
for k, val in tok.items():
    DIAG = DIAG.replace("{" + k + "}", val)
    REFL = REFL.replace("{" + k + "}", val)
for c in cells:
    if c.cell_type == "markdown":
        c.source = c.source.replace("DIAGNOSIS_TEXT_PLACEHOLDER", DIAG.strip()).replace("REFLECTION_PLACEHOLDER", REFL.strip())

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
