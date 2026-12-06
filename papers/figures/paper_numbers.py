"""Every number quoted in the papers, as LaTeX macros (papers/numbers.tex), plus the result tables copied from
results/tables/ into papers/tables/. Re-run after the dataset or results change:

    python papers/figures/paper_numbers.py
"""

import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA, RES, PAPERS = ROOT / "dataset", ROOT / "results", ROOT / "papers"


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}\\%"


def main():
    p = pd.read_csv(DATA / "participants.csv")
    it = pd.read_csv(DATA / "interactions.csv")
    ad = pd.read_csv(DATA / "adaptations.csv")
    auto = ad[ad.trigger == "auto"]
    n = {}
    n["NParticipants"] = len(p)
    n["NLaptops"] = p["laptop"].nunique()
    n["NInteractions"] = len(it)
    n["NAdaptations"] = len(ad)
    n["NAuto"] = len(auto)
    n["NManual"] = int((ad.trigger == "manual").sum())
    n["NKept"] = int(auto.response.isin(["keep"]).sum())
    n["NNoAnswer"] = int((auto.response == "none").sum())
    n["NBack"] = int((auto.response == "back").sum())
    n["KeepRate"] = pct(1 - (auto.response == "back").mean())
    n["AgeMedian"] = f"{pd.to_numeric(p.age, errors='coerce').median():.0f}"
    n["AgeMin"], n["AgeMax"] = (f"{pd.to_numeric(p.age, errors='coerce').min():.0f}",
                                f"{pd.to_numeric(p.age, errors='coerce').max():.0f}")
    n["NCS"] = int((p.programme == "Computer Science / IT").sum())
    n["DurationMedian"] = f"{p.duration_min.median():.0f}"
    n["FaceReading"] = pct(p.face_fraction_reading.mean())
    n["GazeReading"] = pct(p.gaze_valid_reading.mean())
    n["NWeakCalib"] = int((p.calibration != "success").sum())
    n["QuizCorrect"] = pct(pd.to_numeric(it.quiz_correct, errors="coerce").mean())
    n["Satisfaction"] = f"{pd.to_numeric(it.satisfaction, errors='coerce').mean():.2f}"
    pref = it.preferred_look.value_counts()
    n["TopLook"], n["TopLookN"] = pref.index[0], int(pref.iloc[0])
    n["DateFirst"], n["DateLast"] = str(p.date.min()), str(p.date.max())
    n["TimelineRows"] = f"{len(pd.read_csv(DATA / 'timeline.csv.gz', usecols=['t_rel'])):,}".replace(",", "{,}")

    s = json.loads((RES / "summary.json").read_text())
    b = s["emotion_bias"]
    n["RestValence"] = f"{b['rest_valence_mean']:.2f}"
    n["RestNeg"] = f"{b['rest_negative_prob_mean']:.2f}"
    n["ReadNegRaw"] = pct(b["reading_negative_share_raw"], 0)
    n["ReadNegCorr"] = pct(b["reading_negative_share_baseline_corrected"], 0)
    n["NSeeds"] = len(s["seeds"])
    for k, t in s["tasks"].items():
        n[f"{k}Rows"], n[f"{k}Units"], n[f"{k}People"] = t["rows"], t["units"], t["participants"]
    n["TTwoKeepRate"] = pct(s["tasks"]["T2"]["label_rate"])

    m = pd.read_csv(RES / "main.csv")
    for task, metric in (("T1", "top1"), ("T2", "auc"), ("T3", "top1")):
        d = m[m.task == task].set_index("model")
        best = s["tasks"][task]["best_model"]
        f = (lambda v: pct(v)) if metric == "top1" else (lambda v: f"{v:.3f}")
        n[f"{task}Best"] = f(d.loc[best, f"{metric}_mean"])
        n[f"{task}BestName"] = best
        n[f"{task}Popular"] = f(d.loc["popular", f"{metric}_mean"])
        n[f"{task}Random"] = f(d.loc["random", f"{metric}_mean"])
        if "p_vs_popular" in d and pd.notna(d.loc[best, "p_vs_popular"]):
            n[f"{task}BestP"] = f"{d.loc[best, 'p_vs_popular']:.3f}"
    abl = pd.read_csv(RES / "ablation.csv")
    c_only = abl[(abl.task == "T1") & (abl.model == "logreg") & (abl.features == "C")]
    if len(c_only):
        n["TOneContextOnly"] = pct(c_only.top1_mean.iloc[0])

    tr = json.loads((RES / "trigger.json").read_text())
    for k, r in (("Abs", tr["absolute"]), ("Rel", tr["chosen"])):
        n[f"Trig{k}Calm"] = pct(r["calm_rate"])
        n[f"Trig{k}Read"] = pct(r["read_rate"])
        n[f"Trig{k}Hit"] = pct(r["manual_hit"])
    n["TrigRelV"] = f"{-tr['chosen']['relative_valence_below']:.2f}"
    n["TrigRelP"] = f"{tr['chosen']['relative_negative_above']:.2f}"

    j = RES / "llm_judge.json"
    jd = json.loads(j.read_text()) if j.exists() else {}
    n["JudgeDone"] = "1" if jd else "0"
    for v in ("context", "signals"):
        n[f"Judge{v.capitalize()}"] = pct(jd[v]["top1"]) if v in jd else "n/a"
        n[f"Judge{v.capitalize()}Chance"] = pct(jd[v]["chance"]) if v in jd else "n/a"
    n["JudgeModel"] = next((jd[v]["model"] for v in ("signals", "context") if v in jd), "n/a").replace("_", r"\_")
    lt = RES / "livetest.json"
    L = json.loads(lt.read_text()) if lt.exists() else {}
    n["LiveDone"] = "1" if L.get("participants") else "0"
    n["LivePeople"] = L.get("participants", 0)
    for k, name in (("quiz_correct", "Quiz"), ("satisfaction", "Sat"), ("reading_s", "Time"), ("n_back", "Back")):
        m = (L.get("measures") or {}).get(k)
        sc = 100 if k == "quiz_correct" else 1
        n[f"Live{name}Adaptive"] = f"{m['adaptive'] * sc:.1f}" if m else "n/a"
        n[f"Live{name}Static"] = f"{m['static'] * sc:.1f}" if m else "n/a"
        p_ = (m or {}).get("difference", {}).get("p_wilcoxon")
        n[f"Live{name}P"] = f"{p_:.3f}" if p_ is not None else "n/a"

    se = RES / "system_eval.json"
    S = json.loads(se.read_text()) if se.exists() else {}
    n["SysDone"] = "1" if S.get("replay") else "0"
    if S.get("replay"):
        R = S["replay"]
        for key, name in (("collection", "Study"), ("live_nowait", "Nowait"), ("live", "Live")):
            x = R[key]
            n[f"Sys{name}PerAnswer"] = f"{x['per_answer']:.2f}"
            n[f"Sys{name}PerMin"] = f"{x['per_min']:.2f}"
            n[f"Sys{name}Any"] = pct(x["share_any"], 0)
            n[f"Sys{name}Cap"] = pct(x["share_max"], 0)
            n[f"Sys{name}First"] = f"{x['first_s_median']:.1f}"
            n[f"Sys{name}Early"] = pct(x["first_within_1s"], 0)
            n[f"Sys{name}Switches"] = x["switches"]
        n["SysAnswers"] = R["collection"]["answers"]
        n["SysLogged"] = R["collection"]["logged"]
        n["SysMatchOne"] = pct(R["collection"]["match_1s"], 0)
        n["SysMatchThree"] = pct(R["collection"]["match_3s"], 0)
        n["SysMatchFive"] = pct(R["collection"]["match_5s"], 0)
        n["SysCountAgree"] = pct(R["collection"]["count_agree"], 0)
        n["SysPrefetchHit"] = pct(R["live"]["prefetch_hit"], 0)
        n["SysHolds"] = f"{R['live']['holds_per_answer']:.2f}"
        n["SysExplored"] = R["live"]["explored"]
        n["SysReduction"] = f"{R['collection']['per_answer'] / R['live']['per_answer']:.1f}"
        tm = R["timing_ms"]
        n["SysDecideMs"] = f"{tm['decide_ms']['p95']:.1f}"
        n["SysScoreMs"] = f"{tm['score_ms']['median']:.1f}"
    G = S.get("generation") or {}
    n["SysGenDone"] = "1" if G else "0"
    if G:
        m, f = G["main"], G["fallback"]
        n["SysQuestions"] = G["questions"]
        n["SysGenCalls"], n["SysGenOK"] = m["calls"], m["ok"]
        n["SysGenValid"] = pct(m["ok_rate"], 0)
        n["SysGenRepaired"] = m["repaired"]
        n["SysGenMedian"] = f"{m['seconds_median']:.1f}"
        n["SysGenNinety"] = f"{m['seconds_p90']:.1f}"
        n["SysGenFirstMedian"] = f"{G['first']['seconds_median']:.1f}"
        n["SysGenSwitchMedian"] = f"{G['switch']['seconds_median']:.1f}"
        n["SysGenCost"] = f"{m['cost_usd']:.2f}"
        n["SysGenCostLook"] = f"{1000 * m['cost_per_look']:.1f}"
        n["SysGenModel"] = next(iter(m["models"]), "n/a").replace("_", r"\_")
        n["SysFallbackN"], n["SysFallbackOK"] = f["calls"], f["ok"]
        n["SysFallbackMedian"] = f"{f['seconds_median']:.1f}" if f["seconds_median"] is not None else "n/a"
        n["SysFallbackModel"] = next((k for k in f["models"] if k), "n/a").replace("_", r"\_")
        n["SysPrefetchReady"] = pct(G.get("prefetch_ready", float("nan")), 0)
        rd = S.get("render") or {}
        n["SysRendered"] = rd.get("looks", 0)
        n["SysRenderProblems"] = rd.get("with_problems", 0)

    out = ["% written by papers/figures/paper_numbers.py -- do not edit by hand"]
    for k, v in n.items():
        for d, w in (("1", "One"), ("2", "Two"), ("3", "Three")):
            k = k.replace(d, w)
        key = "".join(ch for ch in k if ch.isalpha())
        out.append(f"\\newcommand{{\\{key}}}{{{v}}}")
    (PAPERS / "numbers.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    (PAPERS / "tables").mkdir(exist_ok=True)
    for f in (RES / "tables").glob("*.tex"):
        shutil.copy(f, PAPERS / "tables" / f.name)
    for task, t in s["tasks"].items():                 # stable name for the best model's ablation table
        for name in (t["best_model"], "logreg"):
            f = RES / "tables" / f"{task}_ablation_{name}.tex"
            if f.exists():
                tex = re.sub(r"\\label\{[^}]*\}", lambda _m, k=task.lower(): "\\label{tab:abl-" + k + "}",
                             f.read_text(encoding="utf-8"))
                (PAPERS / "tables" / f"ablation_{task}.tex").write_text(tex, encoding="utf-8")
                break
    print(f"papers/numbers.tex: {len(n)} numbers; papers/tables/: {len(list((RES / 'tables').glob('*.tex')))} tables")


if __name__ == "__main__":
    main()
