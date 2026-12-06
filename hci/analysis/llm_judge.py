"""LLM-as-judge baseline for T3: given what the sensors saw while each look was on screen, which look did the student
name as most helpful? Same 273 choice sets and same top-1 metric as the trained models (no training: zero-shot).

    python run.py judge --limit 20        # dry run on 20 sets (prints the cost so far)
    python run.py judge                   # all sets -> results/llm_judge.csv, results/llm_judge.json

Two variants, so the paper can tell what the LLM gets from the signals:
  context   query type + the looks seen, in order (no sensor numbers)
  signals   + per look: time on it, revisits, whether it was the last look, face change from the calm baseline,
            gaze share on charts / tables / text
Replies are cached in results/llm_judge_cache.jsonl, so a rerun costs nothing.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..agent.llm import LLMUnavailable, LookWriter
from . import features as F
from .compare import bootstrap

OUT = Path("results")
SYSTEM = """You are helping evaluate an adaptive learning interface. A university student asked a study question and
read the answer in several "looks" (presentation styles). Afterwards the student named the ONE look that helped
them most. From the description, predict which look that was.
Looks: {looks}
Reply with JSON only: {{"look": "<look id>", "ranking": ["<most likely>", "..."]}}"""


def _pct(x):
    return "n/a" if pd.isna(x) else f"{100 * x:.0f}%"


def describe(rows, variant):
    """One choice set (rows = its candidate looks) as plain text."""
    rows = rows.sort_values("B:order")
    lines = [f"Question type: {rows['query_type'].iloc[0]}.",
             f"Looks seen, in order: {', '.join(rows['candidate'])}."]
    if variant == "signals":
        lines.append("Per look (face values are changes from the student's own calm face; negative valence = less "
                     "pleasant; 'negative' = anger/contempt/disgust/fear/sad probability):")
        for _, r in rows.iterrows():
            lines.append(
                f"- {r['candidate']}: {r['B:dwell_s']:.0f} s on screen ({_pct(r['B:dwell_share'])} of the time), "
                f"visited {int(r['B:visits'])}x{', LAST look shown' if r['B:is_final'] else ''}; "
                f"valence {r['D:valence']:+.2f}, negative {r['D:neg']:+.2f}, arousal {r['D:arousal']:+.2f}; "
                f"gaze on charts {_pct(r['G:visual'])}, tables {_pct(r['G:table'])}, text {_pct(r['G:text'])}; "
                f"scrolls/min {60 * r['B:scroll_rate']:.1f}.")
    return "\n".join(lines)


def _pick(text, candidates):
    try:
        d = json.loads(text[text.find("{"):text.rfind("}") + 1])
        order = [d.get("look")] + list(d.get("ranking") or [])
    except (ValueError, AttributeError):
        order = [w.strip(' ."\'') for w in text.split()]
    for o in order:
        if o in candidates:
            return o
    return None


def run(variants=("context", "signals"), limit=None, out=OUT, log=print, writer=None):
    cfg = config.load()
    writer = writer or LookWriter(cfg.study["looks"], cfg.study.get("llm"))
    writer.providers = [p for p in writer.providers if p.name != "offline"]       # the judge must be a real model
    looks = ", ".join(f"{k} = {v['label']} ({v['hint']})" for k, v in cfg.study["looks"].items())
    system = SYSTEM.format(looks=looks)
    t3 = F.t3(F.Data())
    sets = list(t3.groupby("set_id", sort=True))
    if limit:
        sets = sets[:limit]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "llm_judge_cache.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            cache[(c["set_id"], c["variant"])] = c
    rows = []
    with cache_path.open("a", encoding="utf-8") as fh:
        for variant in variants:
            for i, (sid, g) in enumerate(sets):
                cands = list(g["candidate"])
                truth = g.loc[g["label"] == 1, "candidate"].iloc[0]
                c = cache.get((sid, variant))
                if c is None:
                    try:
                        text, res = writer._ask(system, describe(g, variant))
                    except LLMUnavailable as e:
                        log(f"  stopped at {sid}: {e}")
                        break
                    c = {"set_id": sid, "variant": variant, "reply": text, "provider": res.provider,
                         "model": res.model, "cost_usd": res.cost_usd}
                    fh.write(json.dumps(c) + "\n")
                    fh.flush()
                pred = _pick(c["reply"], cands)
                rows.append({"set_id": sid, "group": g["group"].iloc[0], "query_type": g["query_type"].iloc[0],
                             "variant": variant, "n_candidates": len(cands), "true": truth, "pred": pred,
                             "hit": float(pred == truth), "model": c["model"]})
                if (i + 1) % 25 == 0:
                    log(f"  {variant}: {i + 1}/{len(sets)}  spent ${writer.budget.spent():.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "llm_judge.csv", index=False)
    summary = {}
    for variant, d in df.groupby("variant"):
        lo, hi = bootstrap(d)
        summary[variant] = {"top1": float(d["hit"].mean()), "ci": [lo, hi], "sets": int(len(d)),
                            "chance": float(np.mean(1 / d["n_candidates"])), "model": d["model"].iloc[0],
                            "unparsed": int(d["pred"].isna().sum())}
    summary["spent_usd"] = writer.budget.spent()
    (out / "llm_judge.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
