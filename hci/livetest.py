"""Live comparative test: the trained adaptive Arrow vs. a static Arrow, within subject.

    python run.py livetest-prepare                 # writes content/queries/l1..l4.yaml with the LLM (once, ~$0.10)
    python run.py preview                          # the team reviews every look + quiz, then sets status: reviewed
    python run.py session --participant P101 --livetest
    python run.py livetest-report                  # -> results/livetest.csv, results/livetest.json

Design: 4 new questions (not in the training data). Each person gets 2 adaptive (webcam trigger relative to their
calm face from the rest step + the trained look scorer picks the look) and 2 static (no automatic change; "Show this
differently" still works). Which questions are adaptive and their order are counterbalanced by participant number
(counterbalance.conditions / assign). Everyone sees exactly the same pre-written looks, so only the policy differs.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import config, content, paths

QUESTIONS = [
    {"id": "l1", "type": "concept", "subject": "Programming",
     "query": "What is recursion, and how does a recursive function know when to stop?"},
    {"id": "l2", "type": "comparison", "subject": "Operating systems",
     "query": "What is the difference between a process and a thread?"},
    {"id": "l3", "type": "calculation", "subject": "Algorithms",
     "query": "How do I work out the Big-O running time of a loop inside another loop?"},
    {"id": "l4", "type": "cause-effect", "subject": "Learning science",
     "query": "Why does spaced repetition help you remember more than cramming the night before?"},
]

QUIZ_SYSTEM = """Write ONE multiple-choice question that checks whether a university student understood the answer
to their question. It must be answerable from the answer alone, test understanding (not wording), and have exactly 4
short options with one clearly correct. Reply with JSON only: {"question": "...", "options": ["..", "..", "..", ".."],
"answer": "<the correct option, copied exactly>"}"""


def prepare(writer, questions=QUESTIONS, overwrite=False, log=print):
    """Write every look and a quiz for each live-test question; files are marked draft for the team to review."""
    cfg = config.load()
    done = []
    for q in questions:
        path = content.CONTENT / f"{q['id']}.yaml"
        if path.exists() and not overwrite:
            log(f"  {q['id']}: exists (use --overwrite to rewrite)")
            done.append(q["id"])
            continue
        looks, models, cost = {}, set(), 0.0
        for look in cfg.looks:
            res = writer.write(q["query"], look)
            looks[look], cost = res.blocks, cost + res.cost_usd
            models.add(f"{res.provider} {res.model}")
            log(f"  {q['id']} {look:8s} {res.provider} {res.seconds:.1f}s")
        reference = json.dumps(looks.get("text") or next(iter(looks.values())), ensure_ascii=False)[:5000]
        text, res = writer._ask(QUIZ_SYSTEM, f"Question: {q['query']}\n\nAnswer the student read:\n{reference}")
        quiz = _quiz(text, q["id"])
        cost += res.cost_usd
        doc = {**{k: q[k] for k in ("id", "type", "subject", "query")},
               "provenance": {"generated_by": ", ".join(sorted(models)) + " via hci/livetest.py (Arrow's live prompt)",
                              "generated_on": pd.Timestamp.now().strftime("%Y-%m-%d"), "cost_usd": round(cost, 4),
                              "reviewed_by": None, "status": "draft"},
               "quiz": quiz, "looks": looks}
        path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
        content.validate(q["id"], cfg.looks)
        log(f"  {q['id']}: saved {paths.rel(path)} (${cost:.4f})")
        done.append(q["id"])
    return done


def _quiz(text, qid):
    d = json.loads(text[text.find("{"):text.rfind("}") + 1])
    if d.get("answer") not in (d.get("options") or []) or len(d["options"]) != 4:
        raise ValueError(f"{qid}: the generated quiz is malformed: {d}")
    return {"question": d["question"], "options": d["options"], "answer": d["answer"]}


# ---------------------------------------------------------------------------------------------- report
def _sessions(root):
    for folder in sorted(Path(root).glob("P*")):
        info, sess = folder / "livetest.json", folder / "session.json"
        if not (info.exists() and sess.exists() and (folder / "interactions.csv").exists()):
            continue
        s = json.loads(sess.read_text(encoding="utf-8"))
        if s.get("status") != "complete":
            continue
        yield folder, json.loads(info.read_text(encoding="utf-8")), s


def _paired(diff, n=5000, seed=0):
    diff = np.asarray(diff, dtype=float)
    diff = diff[~np.isnan(diff)]
    if len(diff) < 2:
        return {"mean": float(diff.mean()) if len(diff) else None, "ci": [None, None], "p_wilcoxon": None, "n": len(diff)}
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(1)
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    except Exception:            # noqa: BLE001 - scipy missing or degenerate input
        p = None
    return {"mean": float(diff.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_wilcoxon": p, "n": int(len(diff))}


MEASURES = {"quiz_correct": "Quiz correct", "satisfaction": "Satisfaction (1-5)", "reading_s": "Reading time (s)",
            "n_looks": "Looks seen", "n_auto": "Automatic changes", "n_manual": "Manual changes",
            "n_back": "Went back"}


def report(root=None, out="results"):
    root = Path(root or paths.DATA / "livetest")
    rows = []
    for folder, info, sess in _sessions(root):
        it = pd.read_csv(folder / "interactions.csv")
        it = it.sort_values("attempt").groupby("query_id").tail(1)
        it["condition"] = it["query_id"].map(info["conditions"])
        it["model_sha1"] = (info.get("model") or {}).get("sha1", "")
        it["calibrated"] = info.get("baseline") is not None
        rows.append(it)
    if not rows:
        return {"participants": 0, "note": f"no complete live-test sessions in {paths.rel(root)}"}
    df = pd.concat(rows, ignore_index=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    keep = ["participant", "position", "query_id", "query_type", "condition", "start_look", "looks_seen", "final_look",
            *MEASURES, "preferred_look", "model_sha1", "calibrated"]
    df[[c for c in keep if c in df]].to_csv(out / "livetest.csv", index=False)
    for m in MEASURES:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    per = df.groupby(["participant", "condition"])[list(MEASURES)].mean().unstack("condition")
    summary = {"participants": int(df["participant"].nunique()), "answers": int(len(df)),
               "models": sorted(set(df["model_sha1"])), "measures": {}}
    for m, label in MEASURES.items():
        a = per[(m, "adaptive")] if (m, "adaptive") in per else pd.Series(dtype=float)
        s = per[(m, "static")] if (m, "static") in per else pd.Series(dtype=float)
        summary["measures"][m] = {"label": label, "adaptive": float(a.mean()), "static": float(s.mean()),
                                  "adaptive_sd": float(a.std()), "static_sd": float(s.std()),
                                  "difference": _paired((a - s).to_numpy())}
    (out / "livetest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
