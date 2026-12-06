"""results/*.csv -> LaTeX tables (booktabs) for the papers, in results/tables/. Best value per column in bold."""

import json
from pathlib import Path

import pandas as pd

from . import features as F
from . import models as M

LABELS = {m.name: m.label for m in M.ALL}
# short names so every table fits one IEEE column (paper 3, "Models", explains them once)
SHORT = {"random": "Random", "popular": "Popular", "popular_type": "Popular/type", "logreg": "LogReg",
         "forest": "RF", "boosting": "GB", "mlp": "MLP"}
GROUP_ORDER = ["C", "E", "D", "G", "B"]


def _name(model):
    return SHORT.get(model, LABELS.get(model, model))


def _pct(m, s=None):
    return f"{100 * m:.1f}" + (f" $\\pm$ {100 * s:.1f}" if s is not None and s == s else "")


def _num(m, s=None):
    return f"{m:.3f}" + (f" $\\pm$ {s:.3f}" if s is not None and s == s else "")


def _bold_best(cells, values):
    best = max(v for v in values if v == v)
    return [f"\\textbf{{{c}}}" if v == best else c for c, v in zip(cells, values)]


def _tabular(cols, header, rows, caption, label, wide=False):
    env = "table*" if wide else "table"
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    width = r"\textwidth" if wide else r"\columnwidth"        # never wider than the column (IEEE two-column)
    return (f"\\begin{{{env}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\footnotesize\n"
            f"\\setlength{{\\tabcolsep}}{{3.5pt}}\n"
            f"\\resizebox{{\\ifdim\\width>{width}{width}\\else\\width\\fi}}{{!}}{{%\n"
            f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n"
            f"\\end{{tabular}}}}\n\\end{{{env}}}\n")


def main_table(main, summary, task):
    t = summary["tasks"][task]
    d = main[main["task"] == task]
    if t["kind"] == "choice":
        mets = [("top1", "Top-1 acc. (\\%)", _pct), ("mrr", "MRR", _num)]
    else:
        mets = [("auc", "AUC", _num), ("bal_acc", "Bal. acc. (\\%)", _pct), ("f1_macro", "Macro-F1", _num)]
    cols = [[f(r[f"{m}_mean"], r[f"{m}_std"]) for _, r in d.iterrows()] for m, _, f in mets]
    vals = [[r[f"{m}_mean"] for _, r in d.iterrows()] for m, _, _ in mets]
    cols = [_bold_best(c, v) for c, v in zip(cols, vals)]
    rows = []
    for i, (_, r) in enumerate(d.iterrows()):
        ci = f"[{_pct(r['ci_lo'])}, {_pct(r['ci_hi'])}]" if t["kind"] == "choice" else f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]"
        extra = []
        if t["kind"] == "choice":
            p = r.get("p_vs_popular")
            extra = ["--" if r["model"] == "popular" or p != p else f"{100 * r['vs_popular']:+.1f} ({p:.2f})".replace("-", "$-$")]
        rows.append([_name(r["model"]), *[c[i] for c in cols], ci, *extra])
    header = "Model & " + " & ".join(h for _, h, _ in mets) + " & 95\\% CI" + \
             (" & $\\Delta$ pop. (p)" if t["kind"] == "choice" else "")
    chance = d["chance_mean"].iloc[0] if "chance_mean" in d else None
    cap = (f"{t['title']}: {t['units']} {'choice sets' if t['kind'] == 'choice' else 'switches'} from "
           f"{t['participants']} participants. Mean $\\pm$ std over {len(summary['seeds'])} seeds of "
           f"participant-grouped 5-fold cross-validation (nested 3-fold tuning); CI by participant bootstrap.")
    if chance is not None and chance == chance:      # NaN for binary tasks: chance AUC is 0.5 by definition
        cap += f" Chance = {100 * chance:.1f}\\%."
    if t["kind"] == "choice":
        cap += " $\\Delta$ pop.: points vs.\\ the most popular look (one-sided p)."
    return _tabular("l" + "c" * (len(mets) + 1 + (t["kind"] == "choice")), header, rows, cap, f"tab:{task.lower()}-main")


def ablation_table(abl, summary, task, model):
    t = summary["tasks"][task]
    m = "top1" if t["kind"] == "choice" else "auc"
    d = abl[(abl["task"] == task) & (abl["model"] == model)]
    fmt = _pct if m == "top1" else _num
    cells = [fmt(r[f"{m}_mean"], r[f"{m}_std"]) for _, r in d.iterrows()]
    cells = _bold_best(cells, d[f"{m}_mean"].tolist())
    rows = []
    for (_, r), c in zip(d.iterrows(), cells):
        gs = r["features"].split("+")
        rows.append(["\\checkmark" if g in gs else "$\\times$" for g in GROUP_ORDER] + [c])
    header = " & ".join(["Ctx", "Emo", "Emo$_{\\Delta}$", "Gaze", "Beh"]) + \
             (" & Top-1 (\\%)" if m == "top1" else " & AUC")
    cap = (f"Ablation of feature groups for {task} ({LABELS[model].lower().replace('(mlp)', '(MLP)')}). Ctx: context; Emo: emotion as measured; "
           f"Emo$_{{\\Delta}}$: emotion relative to the participant's rest baseline; Beh: behaviour.")
    return _tabular("ccccc|c", header, rows, cap, f"tab:{task.lower()}-ablation-{model}")


def fusion_table(fusion, summary):
    rows = []
    for task in summary["tasks"]:
        t = summary["tasks"][task]
        m = "top1" if t["kind"] == "choice" else "auc"
        fmt = _pct if m == "top1" else _num
        d = fusion[fusion["task"] == task]
        for model, g in d.groupby("model", sort=False):
            cells = [fmt(r[f"{m}_mean"], r[f"{m}_std"]) for _, r in g.iterrows()]
            cells = _bold_best(cells, g[f"{m}_mean"].tolist())
            for (_, r), c in zip(g.iterrows(), cells):
                rows.append([task, _name(model), r["fusion"], c + (" (\\%)" if m == "top1" else " (AUC)")])
    return _tabular("lllc", "Task & Model & Fusion & Score", rows,
                    "Early fusion (one model on all signals) vs late fusion (one model per signal, scores averaged "
                    "or weighted by each signal's inner-CV quality). Signals: context, baseline-corrected emotion, "
                    "gaze, behaviour.", "tab:fusion")


def by_type_table(bt, n_seeds):
    rows = []
    for task, d in bt.groupby("task", sort=False):
        best = [m for m in d["model"].unique() if m != "popular"][0]
        piv = d.pivot_table(index="query_type", columns="model", values="accuracy")
        n = d[d["model"] == best].set_index("query_type")["n"] / n_seeds
        for q in piv.index:
            a, b = piv.loc[q, best], piv.loc[q, "popular"]
            cells = _bold_best([f"{100 * a:.1f}", f"{100 * b:.1f}"], [a, b])
            rows.append([task, q, str(int(round(n[q]))), _name(best), *cells])
    return _tabular("llclcc", "Task & Question type & n & Best model & Model & Popular", rows,
                    r"Accuracy (\%) per question type, best learned model vs.\ most popular look (seeds pooled).",
                    "tab:by-type")


def tables(out):
    out = Path(out)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    main = pd.read_csv(out / "main.csv")
    abl = pd.read_csv(out / "ablation.csv")
    fusion = pd.read_csv(out / "fusion.csv")
    bt = pd.read_csv(out / "by_query_type.csv")
    tdir = out / "tables"
    tdir.mkdir(exist_ok=True)
    for task in summary["tasks"]:
        (tdir / f"{task}_main.tex").write_text(main_table(main, summary, task), encoding="utf-8")
        for model in abl[abl["task"] == task]["model"].unique():
            (tdir / f"{task}_ablation_{model}.tex").write_text(ablation_table(abl, summary, task, model), encoding="utf-8")
    (tdir / "fusion.tex").write_text(fusion_table(fusion, summary), encoding="utf-8")
    (tdir / "by_type.tex").write_text(by_type_table(bt, len(summary["seeds"])), encoding="utf-8")
    return sorted(tdir.glob("*.tex"))
