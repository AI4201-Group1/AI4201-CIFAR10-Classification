"""
Builds the PDF deliverables from Markdown (run from the project root after the notebook):
    python docs/build_docs.py
1. Fills {{placeholders}} in D7_Final_Technical_Report.src.md from results/ -> D7_Final_Technical_Report.md
2. Renders D1, D2, D7 and the peer-assessment form to PDF via pandoc (HTML) + headless Chrome/Edge.
Requires: pandoc, and Google Chrome or Microsoft Edge.
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys

DOCS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DOCS)
TAB = os.path.join(ROOT, "results", "tables")
LOG = os.path.join(ROOT, "results", "logs")


def read_csv(name):
    with open(os.path.join(TAB, name), encoding="utf-8") as f:
        return list(csv.reader(f))


def fill_report():
    M = json.load(open(os.path.join(TAB, "final_metrics.json")))
    H = json.load(open(os.path.join(LOG, "training_history.json")))
    p = os.path.join(LOG, "history_resnet18_scratch.json")
    if os.path.exists(p):
        H["resnet18_scratch"] = json.load(open(p))
    v = {}
    for k in ("baseline", "main_no_aug", "custom_improved", "resnet18", "resnet18_scratch"):
        if k in M:
            v[f"lat_{k}"] = f"{M[k]['latency_ms_b1']:.1f}"
    s = "resnet18_scratch"
    if s in M:
        m, h = M[s], H[s]
        va = h["val_acc"]; b = max(range(len(va)), key=lambda i: va[i])
        vl = h["val_loss"]
        rises = sum(vl[i + 1] > vl[i] for i in range(len(vl) - 1))
        gap = h["train_acc"][-1] - va[-1]
        v.update({
            "time_resnet18_scratch": f"{h['total_time_s']/60:.1f}", "val_resnet18_scratch": f"{h['best_val_acc']:.2f}",
            "test_resnet18_scratch": f"{m['test_acc']:.2f} [{m['test_acc_ci'][0]:.2f}, {m['test_acc_ci'][1]:.2f}]",
            "f1_resnet18_scratch": f"{m['test_f1']:.2f}", "dedup_resnet18_scratch": f"{m['test_acc_dedup']:.2f}",
            "trainacc_resnet18_scratch": f"{h['train_acc'][-1]:.2f}", "bestep_resnet18_scratch": str(b + 1),
            "gap_resnet18_scratch": f"{gap:.1f}", "rises_resnet18_scratch": str(rises),
        })
        pre, cust = M["resnet18"], M["custom_improved"]
        d_pre = pre["test_acc"] - m["test_acc"]; d_arch = m["test_acc"] - cust["test_acc"]
        total = pre["test_acc"] - cust["test_acc"]
        v["diag_resnet18_scratch"] = ("Same recipe, random init: converges more slowly; "
                                      + ("still improving at the last epoch" if b == len(va) - 1 else "plateaued"))
        mc = {r[0]: r for r in read_csv("mcnemar_tests.csv")[1:]}
        p_pre = next((r[4] for k_, r in mc.items() if k_.startswith("Exp 4") and "Exp 5" in k_), "n/a")
        p_arch = next((r[4] for k_, r in mc.items() if k_.startswith("Exp 5")), "n/a")
        arch_sig = d_arch > 0 and p_arch != "n/a" and float(p_arch) < 0.05
        if not arch_sig:
            v["ablation_text"] = (
            f"It reaches {h['best_val_acc']:.2f} % validation and **{m['test_acc']:.2f} % test accuracy**: "
            f"{d_arch:+.2f} points against the improved custom CNN (McNemar p = {p_arch}) and {d_pre:.2f} points below the "
            f"pretrained model (p = {p_pre}). Within the same 8-epoch CPU budget the deeper residual architecture alone "
            f"therefore gives **no reliable gain** over the custom CNN, so essentially the whole {total:.2f}-point "
            f"improvement of Exp 4 over Exp 3 is due to **ImageNet pre-training**. After one epoch the scratch model has "
            f"{va[0]:.1f} % validation accuracy against 82.2 % for the pretrained one: pre-training mainly buys "
            f"*convergence speed*. With a longer schedule an 11 M-parameter ResNet trained from scratch would be expected "
            f"to overtake the 2.7 M-parameter custom CNN, so this conclusion is specific to the compute budget. "
            f"**Verdict: pre-training helped; the architecture alone did not, at this budget.**")
        else:
          v["ablation_text"] = (
            f"It reaches {h['best_val_acc']:.2f} % validation and **{m['test_acc']:.2f} % test accuracy**: "
            f"{d_arch:+.2f} points over the improved custom CNN (McNemar p = {p_arch}) but {d_pre:.2f} points below the "
            f"pretrained model (p = {p_pre}). Of the {total:.2f}-point gain of Exp 4 over Exp 3, about "
            f"**{100*d_arch/total:.0f} % is due to the residual architecture and {100*d_pre/total:.0f} % to ImageNet "
            f"pre-training**. After one epoch the scratch model has {va[0]:.1f} % validation accuracy against 82.2 % "
            f"for the pretrained one: pre-training mainly buys *convergence speed*, which is decisive under an 8-epoch "
            f"CPU budget. **Verdict: both components helped.**")
        rob = {r[0]: r for r in read_csv("robustness.csv")}
        hdr = rob["condition"]
        if s in hdr:
            j = hdr.index(s)
            vals = [rob[c][j] for c in ["clean", "Gaussian noise σ=0.04", "Gaussian noise σ=0.08", "Blur σ=0.8",
                                        "Blur σ=1.5", "Under-exposed ×0.5", "Over-exposed ×1.6", "Low contrast ×0.4"]]
            v["rob_scratch_row"] = "| ResNet-18 scratch | " + " | ".join(f"{float(x):.1f}" for x in vals) + " |\n"
        else:
            v["rob_scratch_row"] = ""
    mcs = read_csv("mcnemar_tests.csv")[1:]
    v["mcnemar_list"] = "; ".join(f"{r[0]}: {r[1]} vs {r[2]} discordant, Δ = {r[3]} pp, p = {r[4]}" for r in mcs) + "."

    src = open(os.path.join(DOCS, "D7_Final_Technical_Report.src.md"), encoding="utf-8").read()
    out = re.sub(r"\{\{(\w+)\}\}", lambda mm: v.get(mm.group(1), mm.group(0)), src)
    missing = re.findall(r"\{\{(\w+)\}\}", out)
    if missing:
        print("WARNING unfilled placeholders:", sorted(set(missing)))
    open(os.path.join(DOCS, "D7_Final_Technical_Report.md"), "w", encoding="utf-8").write(out)
    return missing


CSS = r"""
@page { size: A4; margin: 17mm 16mm 17mm 16mm; @bottom-center { content: counter(page); } }
body { font-family: Calibri, 'Segoe UI', Arial, sans-serif; font-size: 10.8pt; line-height: 1.4; color: #1a1f2e; max-width: none; margin: 0; }
h1 { font-family: Cambria, Georgia, serif; font-size: 15pt; color: #14213d; margin: 14px 0 5px; page-break-after: avoid; }
h2 { font-family: Cambria, Georgia, serif; font-size: 12pt; color: #14213d; margin: 10px 0 4px; page-break-after: avoid; }
p { margin: 4px 0 6px; text-align: justify; }
table { border-collapse: collapse; margin: 6px auto 8px; font-size: 8.6pt; page-break-inside: avoid; }
th { background: #14213d; color: #fff; padding: 3px 5px; text-align: left; }
td { border-bottom: 1px solid #d5dae3; padding: 2.5px 5px; vertical-align: top; }
tr:nth-child(even) td { background: #f4f6fa; }
figure { margin: 6px 0 8px; text-align: center; page-break-inside: avoid; }
figure img, p > img { max-width: 100%; }
figcaption, .caption p { font-size: 8.8pt; color: #4a5266; text-align: center; margin-top: 2px; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 9pt; background: #f1f3f7; padding: 0 2px; }
pre { background: #f1f3f7; padding: 6px; font-size: 8.6pt; white-space: pre-wrap; }
.titlepage { text-align: center; page-break-after: always; padding-top: 70px; }
.titlepage h1 { font-size: 22pt; margin: 30px 20px; border: none; }
.titlepage p { text-align: center; }
.titlepage table { font-size: 10.5pt; margin: 30px auto; }
.appendix { page-break-before: always; }
header#title-block-header { display: none; }
.doc-title { text-align: center; }
math { font-size: 105%; }
"""


def render(md_name, pdf_name, title_block=False):
    html = os.path.join(DOCS, "_build", pdf_name.replace(".pdf", ".html"))
    os.makedirs(os.path.dirname(html), exist_ok=True)
    css = os.path.join(DOCS, "_build", "style.css")
    open(css, "w", encoding="utf-8").write(CSS + ("" if not title_block else
        "header#title-block-header{display:block;text-align:center;} header#title-block-header .title{font-family:Cambria;font-size:18pt;color:#14213d;margin:0} header#title-block-header .subtitle{font-size:12pt;color:#4a5266;margin:2px 0 10px}"))
    subprocess.run(["pandoc", os.path.join(DOCS, md_name), "-s", "--math-method=mathml", "--embed-resources",
                    "--resource-path", DOCS, "-c", css, "-o", html,
                    "--metadata", "lang=en"], check=True, cwd=DOCS)
    browser = next((b for b in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                                shutil.which("chrome") or "", shutil.which("chromium") or ""] if b and os.path.exists(b)), None)
    if not browser:
        sys.exit("Chrome/Edge not found")
    out = os.path.join(DOCS, pdf_name)
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out}", "file:///" + html.replace("\\", "/")], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("wrote", out)


if __name__ == "__main__":
    fill_report()
    render("D7_Final_Technical_Report.md", "D7_Final_Technical_Report.pdf")
    render("D1_Project_Proposal.md", "D1_Project_Proposal.pdf", title_block=True)
    render("D2_Dataset_Card.md", "D2_Dataset_Card.pdf", title_block=True)
    render("D9_Confidential_Peer_Assessment_Form.md", "D9_Confidential_Peer_Assessment_Form.pdf", title_block=True)
