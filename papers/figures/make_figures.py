"""Every chart in the three papers, drawn from dataset/ and results/ as vector PDF.

    python papers/figures/make_figures.py            # -> papers/figures/*.pdf

One palette everywhere (validated categorical palette, light mode, white page): blue = learned models / our method,
grey = baselines, orange = the second group in a pair. Sizes are IEEE column width (3.5 in) or page width (7.16 in).
A figure whose inputs are missing (e.g. the live test before it has run) is skipped with a note.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA, RES, OUT = ROOT / "dataset", ROOT / "results", Path(__file__).resolve().parent

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GREY, GREY_L, INK, MUTED = "#8a8f96", "#c9cdd2", "#191919", "#666666"
COL, PAGE = 3.5, 7.16
LOOKS = ["text", "visual", "steps", "example", "summary", "simple"]
LOOK_LABEL = {"text": "Paragraphs", "visual": "Visual", "steps": "Steps", "example": "Example", "summary": "Summary",
              "simple": "Simple"}
MODEL_LABEL = {"random": "Random", "popular": "Popular", "popular_type": "Popular/type", "logreg": "Log. reg.",
               "forest": "Rand. forest", "boosting": "Grad. boost.", "mlp": "MLP", "llm_context": "LLM (context)",
               "llm_signals": "LLM (signals)"}
BASELINES = {"random", "popular", "popular_type"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": GREY, "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e8eb",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"  {name}.pdf")


def _csv(path):
    return pd.read_csv(path) if path.exists() else None


# ================================================================================================ paper 1
def demographics():
    p = pd.read_csv(DATA / "participants.csv")
    fig, ax = plt.subplots(1, 3, figsize=(PAGE, 1.7), gridspec_kw={"width_ratios": [1.1, 1.4, 1.1]})
    ages = pd.to_numeric(p["age"], errors="coerce").dropna()
    bins = np.arange(ages.min() - 0.5, ages.max() + 1.5)
    ax[0].hist(ages, bins=bins, color=BLUE, edgecolor="white", linewidth=1)
    ax[0].set(xlabel="Age (years)", ylabel="Participants", title=f"Age (median {ages.median():.0f})")
    prog = p["programme"].fillna("not given").value_counts()
    ax[1].barh(prog.index[::-1], prog.values[::-1], color=BLUE, height=0.6)
    ax[1].set(xlabel="Participants", title="Programme")
    ax[1].grid(axis="y", visible=False)
    order = ["Not at all", "A little", "Somewhat", "Quite", "Very"]
    conf = p["study_confidence"].fillna("not given").value_counts()
    conf = conf.reindex([o for o in order if o in conf.index] + [o for o in conf.index if o not in order])
    ax[2].bar(range(len(conf)), conf.values, color=BLUE, width=0.6)
    ax[2].set_xticks(range(len(conf)), conf.index, rotation=25, ha="right")
    ax[2].set(ylabel="Participants", title="Confidence when studying")
    ax[2].grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.2)
    save(fig, "p1_demographics")


def adaptations_overview():
    ad = pd.read_csv(DATA / "adaptations.csv")
    it = pd.read_csv(DATA / "interactions.csv")
    fig, ax = plt.subplots(1, 2, figsize=(PAGE, 1.9), gridspec_kw={"width_ratios": [1, 1.3]})
    auto = ad[ad["trigger"] == "auto"]["response"].value_counts().reindex(["keep", "none", "back"]).fillna(0)
    labels = {"keep": "Kept", "none": "No answer (kept)", "back": "Went back"}
    left = 0
    for k, c in zip(auto.index, [BLUE, GREY_L, ORANGE]):
        ax[0].barh([0], [auto[k]], left=left, color=c, height=0.5, edgecolor="white", linewidth=2, label=labels[k])
        ax[0].text(left + auto[k] / 2, 0, f"{int(auto[k])}", ha="center", va="center", color="white" if c != GREY_L else INK, fontsize=7)
        left += auto[k]
    n_manual = int((ad["trigger"] == "manual").sum())
    ax[0].barh([1], [n_manual], color=AQUA, height=0.5)
    ax[0].text(n_manual / 2, 1, f"{n_manual}", ha="center", va="center", color="white", fontsize=7)
    ax[0].set_yticks([0, 1], ["Automatic\n(webcam)", "Manual\n(student)"])
    ax[0].set(xlabel="Look changes", title=f"{len(ad)} look changes")
    ax[0].grid(axis="y", visible=False)
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3, handlelength=1)
    first = it.groupby("start_look").size().reindex(LOOKS).fillna(0)
    pref_col = "preferred_look" if "preferred_look" in it else None
    pref = it[pref_col].value_counts().reindex(LOOKS).fillna(0) if pref_col else first * 0
    x = np.arange(len(LOOKS))
    ax[1].bar(x - 0.19, first, width=0.36, color=GREY_L, label="Shown first (counterbalanced)")
    ax[1].bar(x + 0.19, pref, width=0.36, color=BLUE, label="Named most helpful")
    ax[1].set_xticks(x, [LOOK_LABEL[k] for k in LOOKS])
    ax[1].set(ylabel="Answers", title="Looks: shown first vs. preferred")
    ax[1].grid(axis="x", visible=False)
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout(w_pad=2)
    save(fig, "p1_adaptations")


def emotion_around_switch():
    tl = pd.read_csv(DATA / "timeline.csv.gz", usecols=["participant", "t_rel", "phase", "face", "valence",
                                                         "p_anger", "p_contempt", "p_disgust", "p_fear", "p_sad"])
    ad = pd.read_csv(DATA / "adaptations.csv")
    tl["neg"] = tl[["p_anger", "p_contempt", "p_disgust", "p_fear", "p_sad"]].sum(axis=1)
    base = tl[(tl["phase"] == "baseline") & (tl["face"] > 0)].groupby("participant")[["valence", "neg"]].mean()
    grid = np.round(np.arange(-10, 10.01, 0.5), 1)
    curves = {}
    for name, sub in (("Automatic, kept", ad[(ad.trigger == "auto") & ad.response.isin(["keep", "none"])]),
                      ("Automatic, went back", ad[(ad.trigger == "auto") & (ad.response == "back")]),
                      ("Manual request", ad[ad.trigger == "manual"])):
        rows = []
        for pid, g in sub.groupby("participant"):
            if pid not in base.index:
                continue
            t = tl[(tl.participant == pid) & (tl.face > 0)]
            for t0 in g["t"]:
                w = t[(t.t_rel >= t0 - 10.5) & (t.t_rel <= t0 + 10.5)]
                if len(w) < 50:
                    continue
                b = np.round((w.t_rel - t0) * 2) / 2
                rows.append((w.groupby(b)["neg"].mean() - base.loc[pid, "neg"]).reindex(grid))
        m = pd.concat(rows, axis=1).rolling(3, center=True, min_periods=1).mean()     # 1.5 s smoothing
        curves[name] = (m.mean(axis=1), 1.96 * m.std(axis=1) / np.sqrt(m.notna().sum(axis=1)), m.shape[1])
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    for (name, (mu, ci, n)), c in zip(curves.items(), [BLUE, ORANGE, AQUA]):
        ax.plot(grid, mu, color=c, lw=1.5, label=f"{name} (n={n})")
        ax.fill_between(grid, mu - ci, mu + ci, color=c, alpha=0.15, lw=0)
    ax.axvline(0, color=GREY, lw=0.8, ls="--")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.axvspan(-4, 0, color=GREY_L, alpha=0.25, lw=0)
    ax.text(-2, ax.get_ylim()[1], "trigger\nwindow", ha="center", va="top", fontsize=6.5, color=MUTED)
    ax.set(xlabel="Seconds from the look change", ylabel="Negative prob.\n(vs. own calm face)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=6.5)
    save(fig, "p1_emotion_switch")


def rest_bias():
    s = json.loads((RES / "summary.json").read_text())["emotion_bias"]
    tl = pd.read_csv(DATA / "timeline.csv.gz", usecols=["participant", "phase", "face", "valence"])
    rest = tl[(tl.phase == "baseline") & (tl.face > 0)].groupby("participant")["valence"].mean()
    fig, ax = plt.subplots(1, 2, figsize=(PAGE, 1.6), gridspec_kw={"width_ratios": [1.2, 1]})
    ax[0].hist(rest, bins=16, color=BLUE, edgecolor="white", linewidth=1)
    ax[0].axvline(-0.15, color=ORANGE, lw=1.2, ls="--")
    ax[0].text(-0.13, ax[0].get_ylim()[1] * 0.92, "study threshold\n(valence < -0.15 = negative)", fontsize=6.5,
               color=INK, va="top")
    ax[0].set(xlabel="Mean valence while resting (per participant)", ylabel="Participants",
              title=f"{(rest < -0.15).mean() * 100:.0f}% of participants look 'negative' while calm")
    share = pd.Series(s["rest_dominant_class_share"]).sort_values()
    colors = [ORANGE if k in ("anger", "contempt", "disgust", "fear", "sad") else GREY for k in share.index]
    ax[1].barh(share.index, share.values * 100, color=colors, height=0.6)
    ax[1].set(xlabel="% of resting samples (top class)", title="Top class at rest (orange = counted negative)")
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout(w_pad=2)
    save(fig, "p1_rest_bias")


def quality():
    p = pd.read_csv(DATA / "participants.csv").sort_values("face_fraction_reading")
    fig, ax = plt.subplots(figsize=(PAGE, 1.6))
    x = np.arange(len(p))
    ax.scatter(x, p["face_fraction_reading"] * 100, s=12, color=BLUE, label="Face found (reading time)", zorder=3)
    ax.scatter(x, p["gaze_valid_reading"] * 100, s=12, color=ORANGE, marker="s", label="Gaze valid (reading time)", zorder=3)
    weak = p["calibration"].astype(str).str.lower().ne("success")
    ax.scatter(x[weak.to_numpy()], np.full(weak.sum(), 2), marker="^", s=14, color=VIOLET, label="Weak gaze calibration")
    ax.set_xticks(x, p["participant"], rotation=90, fontsize=5.5)
    ax.set(ylabel="%", ylim=(0, 104))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", ncol=3)
    save(fig, "p1_quality")


# ================================================================================================ paper 2
def trigger():
    s = json.loads((RES / "trigger.json").read_text())
    a, c = s["absolute"], s["chosen"]
    metrics = [("calm_rate", "Calm windows\n(false alarms)"), ("read_rate", "Reading windows\n(interruptions)"),
               ("manual_hit", "Before a manual\nrequest (hits)")]
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    for off, r, col, lab in ((-0.19, a, GREY, "Absolute (study rule)"), (0.19, c, BLUE, "Relative to own calm face")):
        v = [100 * r[m] for m, _ in metrics]
        ax.bar(x + off, v, width=0.36, color=col, label=lab)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi + 1.5, f"{vi:.0f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, [m[1] for m in metrics])
    ax.set(ylabel="% of 4 s windows that fire", ylim=(0, 72))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    save(fig, "p2_trigger")


def trigger_grid():
    d = pd.read_csv(RES / "trigger.csv")
    rel = d[d.rule == "relative"]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    ax.plot(100 * rel.calm_rate, 100 * rel.manual_hit, "o", ms=3, color=GREY_L, label="Relative rule (grid)")
    ch = json.loads((RES / "trigger.json").read_text())["chosen"]
    ab = d[d.rule == "absolute"].iloc[0]
    ax.plot(100 * ab.calm_rate, 100 * ab.manual_hit, "s", ms=6, color=ORANGE, label="Absolute (study rule)")
    ax.plot(100 * ch["calm_rate"], 100 * ch["manual_hit"], "o", ms=7, color=BLUE, label="Chosen relative rule")
    ax.axvline(5, color=GREY, lw=0.7, ls="--")
    ax.text(5.5, 5, "5% false-alarm cap", fontsize=6.5, color=MUTED)
    ax.set(xlabel="Fires in calm windows (%)", ylabel="Fires before manual requests (%)")
    ax.legend(loc="lower right")
    save(fig, "p2_trigger_grid")


# ================================================================================================ paper 3
def models():
    m = _csv(RES / "main.csv")
    judge = json.loads((RES / "llm_judge.json").read_text()) if (RES / "llm_judge.json").exists() else {}
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.0))
    for ax, (task, metric, lab) in zip(axes, [("T1", "top1", "Top-1 accuracy (%)"), ("T2", "auc", "AUC"),
                                              ("T3", "top1", "Top-1 accuracy (%)")]):
        d = m[m.task == task].copy()
        if task == "T3":
            for v in ("context", "signals"):
                if v in judge:
                    d = pd.concat([d, pd.DataFrame([{"model": f"llm_{v}", f"{metric}_mean": judge[v]["top1"],
                                                     f"{metric}_std": 0.0}])], ignore_index=True)
        scale = 100 if metric == "top1" else 1
        y, e = d[f"{metric}_mean"] * scale, d[f"{metric}_std"].fillna(0) * scale
        cols = [GREY if k in BASELINES else (VIOLET if k.startswith("llm") else BLUE) for k in d.model]
        x = np.arange(len(d))
        ax.bar(x, y, yerr=e, color=cols, width=0.65, error_kw={"lw": 0.7, "capsize": 1.5, "ecolor": INK})
        pop = d.loc[d.model == "popular", f"{metric}_mean"]
        if len(pop):
            ax.axhline(pop.iloc[0] * scale, color=ORANGE, lw=0.9, ls="--")
        ax.set_xticks(x, [MODEL_LABEL.get(k, k) for k in d.model], rotation=45, ha="right")
        ax.set(ylabel=lab, title=f"{task}", ylim=(0.35 if metric == "auc" else 0, None))
        ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(color=GREY, label="Baseline"), Patch(color=BLUE, label="Learned model"),
               Line2D([], [], color=ORANGE, ls="--", label="Most popular look")]
    if judge:
        handles.insert(2, Patch(color=VIOLET, label="LLM as judge (zero-shot)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=len(handles))
    fig.tight_layout(w_pad=1.5)
    save(fig, "p3_models")


def confusion():
    s = json.loads((RES / "summary.json").read_text())["tasks"]
    fig, axes = plt.subplots(1, 2, figsize=(COL * 1.25, 1.85))
    for ax, task in zip(axes, ["T1", "T3"]):
        cm = pd.read_csv(RES / f"confusion_{task}.csv", index_col=0).reindex(index=LOOKS, columns=LOOKS).fillna(0)
        norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
        ax.imshow(norm.to_numpy(), cmap="Blues", vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                v = int(cm.iat[i, j])
                ax.text(j, i, v, ha="center", va="center", fontsize=6, color="white" if norm.iat[i, j] > 0.5 else INK)
        short = [LOOK_LABEL[k][:5] for k in LOOKS]
        ax.set_xticks(range(6), short, rotation=45, ha="right", fontsize=6)
        ax.set_yticks(range(6), short, fontsize=6)
        ax.set(xlabel="Predicted", title=f"{task} ({MODEL_LABEL.get(s[task]['best_model'], s[task]['best_model'])})")
        ax.grid(False)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Named most helpful")
    fig.tight_layout(w_pad=0.8)
    save(fig, "p3_confusion")


def importance():
    d = _csv(RES / "importance.csv")
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.1))
    gcol = {"C": GREY, "E": ORANGE, "D": ORANGE, "G": AQUA, "B": BLUE}
    for ax, task in zip(axes, ["T1", "T2", "T3"]):
        t = d[d.task == task].groupby("group")[["drop_mean"]].sum()
        t = t.reindex([g for g in "CEDGB" if g in t.index])
        names = {"C": "Context", "E": "Emotion (raw)", "D": "Emotion (vs. calm)", "G": "Gaze", "B": "Behaviour"}
        ax.barh([names[g] for g in t.index][::-1], t["drop_mean"].to_numpy()[::-1] * 100,
                color=[gcol[g] for g in t.index][::-1], height=0.6)
        ax.axvline(0, color=GREY, lw=0.6)
        model = d[d.task == task]["model"].iloc[0] if len(d[d.task == task]) else ""
        ax.set(xlabel="Score drop when shuffled (pts)", title=f"{task} ({MODEL_LABEL.get(model, model)})")
        ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, "p3_importance")


def livetest():
    p = RES / "livetest.json"
    if not p.exists():
        print("  p3_livetest.pdf skipped (run the live test, then python run.py livetest-report)")
        return
    s = json.loads(p.read_text())
    ms = [("quiz_correct", 100, "Quiz correct (%)"), ("satisfaction", 1, "Satisfaction"),
          ("reading_s", 1, "Reading time (s)")]
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 1.7))
    for ax, (k, sc, lab) in zip(axes, ms):
        m = s["measures"][k]
        v = [m["static"] * sc, m["adaptive"] * sc]
        e = [m["static_sd"] * sc, m["adaptive_sd"] * sc]
        ax.bar([0, 1], v, yerr=e, color=[GREY, BLUE], width=0.55, error_kw={"lw": 0.7, "capsize": 2})
        ax.set_xticks([0, 1], ["Static", "Adaptive"])
        d = m["difference"]
        p_txt = "" if d["p_wilcoxon"] is None else f", p={d['p_wilcoxon']:.2f}"
        ax.set(title=f"{lab}{p_txt}")
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"Live test: {s['participants']} participants (paired)", fontsize=8, y=1.04)
    fig.tight_layout(w_pad=1.5)
    save(fig, "p3_livetest")


def system_eval():
    rp, calls = RES / "system_eval_replay.csv", RES / "system_eval_calls.csv"
    if not rp.exists():
        print("  p3_system.pdf skipped (python run.py system-eval)")
        return
    r = pd.read_csv(rp)
    rules = [("collection", "Study rule", GREY), ("live_nowait", "Live, window may predate answer", ORANGE),
             ("live", "Live rule", BLUE)]
    fig, ax = plt.subplots(1, 2, figsize=(PAGE, 1.9), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(3)
    for i, (k, lab, col) in enumerate(rules):
        d = r[r["rule"] == k]["n_auto"].clip(upper=2)
        v = [100 * (d == n).mean() for n in range(3)]
        ax[0].bar(x + (i - 1) * 0.27, v, width=0.25, color=col, label=lab)
    ax[0].set_xticks(x, ["0", "1", "2 (cap)"])
    ax[0].set(xlabel="Automatic switches in one answer", ylabel="% of answers", title="How often the answer changes")
    ax[0].grid(axis="x", visible=False)
    for k, lab, col in rules:
        f = np.sort(r.loc[(r["rule"] == k) & r["first_s"].notna(), "first_s"].to_numpy())
        if len(f):
            ax[1].step(f, np.arange(1, len(f) + 1) / len(f) * 100, where="post", color=col, lw=1.3)
    if calls.exists():
        c = pd.read_csv(calls)
        g = np.sort(c.loc[(c["run"] == "main") & (c["step"] == "switch") & c["ok"], "seconds"].to_numpy())
        if len(g):
            ax[1].step(g, np.arange(1, len(g) + 1) / len(g) * 100, where="post", color=INK, lw=1.1, ls="--",
                       label="Writing the next look (LLM)")
    ax[1].set(xlabel="Seconds after the answer appeared", ylabel="Cumulative %", xlim=(0, 40), ylim=(0, 102),
              title="When the first switch fires vs. time to write a look")
    h0, l0 = ax[0].get_legend_handles_labels()
    h1, l1 = ax[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(w_pad=2.0)
    fig.subplots_adjust(bottom=0.28)
    save(fig, "p3_system")


FIGURES = [demographics, adaptations_overview, emotion_around_switch, rest_bias, quality, trigger, trigger_grid,
           models, confusion, importance, livetest, system_eval]

if __name__ == "__main__":
    for f in FIGURES:
        try:
            f()
        except FileNotFoundError as e:
            print(f"  {f.__name__} skipped: {e.filename} missing")
