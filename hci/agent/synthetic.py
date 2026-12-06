"""Fake participants with a known hidden preference, for testing training and inference before real data exists.

NOT study data. The hidden rule: a confused / unhappy student is helped by a structured look that depends on the
question type (calculation -> worked example, plan -> step by step, comparison -> summary table, concept ->
visual, cause-effect -> simple); a calm student is helped most by the look they started in. A model trained on
this data should recover that rule (see tests/test_agent.py). Files use exactly the study's columns.
"""

import random

from .. import counterbalance
from ..storage import EMOTION_CLASSES, SNAPSHOT, SessionStore

HELPS_WHEN_NEGATIVE = {"calculation": "example", "plan": "steps", "comparison": "summary", "concept": "visual",
                       "cause-effect": "simple"}
QUERIES = {"q1": "comparison", "q2": "concept", "q3": "cause-effect", "q4": "plan", "q5": "calculation"}
LOOKS = ["text", "visual", "steps", "example", "summary", "simple"]


def _snapshot(rng, negative):
    if negative:
        w = {"anger": 0.8, "sad": 1.0, "fear": 0.4, "disgust": 0.2, "contempt": 0.2, "neutral": 0.3, "happy": 0.05,
             "surprise": 0.1}
    else:
        w = {"anger": 0.05, "sad": 0.08, "fear": 0.04, "disgust": 0.02, "contempt": 0.03, "neutral": 1.0,
             "happy": 0.4, "surprise": 0.15}
    p = {c: w[c] * rng.uniform(0.6, 1.4) for c in EMOTION_CLASSES}
    s = sum(p.values())
    p = {c: v / s for c, v in p.items()}
    neg = sum(p[c] for c in ("anger", "contempt", "disgust", "fear", "sad"))
    return {"samples": 40, "face_fraction": 1.0, "negative_fraction": round(min(1, neg * 1.3), 3),
            "valence": round(0.6 * p["happy"] - 0.8 * neg + rng.gauss(0, 0.05), 4),
            "arousal": round(0.3 + 0.4 * (p["anger"] + p["fear"] + p["surprise"]), 4),
            "dominant": max(p, key=p.get), **{f"p_{c}": round(v, 4) for c, v in p.items()}}


def _helps(look, qtype, negative, start):
    if negative:
        return 0.9 if look == HELPS_WHEN_NEGATIVE[qtype] else 0.15
    return 0.85 if look == start else 0.35


def make_participant(folder, pid, rng):
    store = SessionStore(folder)
    plan = counterbalance.assign(pid, list(QUERIES), LOOKS)
    t = 100.0
    for pos, qid in enumerate(plan["order"], 1):
        qtype, start = QUERIES[qid], plan["start_looks"][qid]
        negative = rng.random() < 0.65
        seen, rows, current = [start], [], start
        for k in range(rng.choice([1, 2, 2, 3])):
            t += rng.uniform(8, 20)
            snap = _snapshot(rng, negative)
            trigger = "auto" if negative and k < 2 else "manual"
            pool = [lk for lk in LOOKS if lk not in seen]
            to = rng.choice(pool)
            helped = rng.random() < _helps(to, qtype, negative, start)
            response = "chosen" if trigger == "manual" else ("keep" if helped else "back")
            rows.append({"participant": pid, "query_id": qid, "query_type": qtype, "attempt": 1,
                         "adaptation_id": f"A{len(rows) + 1:03d}{pos}", "t": f"{t:.4f}", "trigger": trigger,
                         "from_look": current, "to_look": to, "n_auto_before": sum(r["trigger"] == "auto" for r in rows),
                         "response": response, "response_t": "", "response_s": round(rng.uniform(1, 6), 2),
                         "time_on_new_look_s": round(rng.uniform(1, 3) if not helped else rng.uniform(8, 30), 2),
                         **{f"before_{k2}": snap[k2] for k2 in SNAPSHOT}})
            seen.append(to)
            current = current if response == "back" else to
        utility = {lk: _helps(lk, qtype, negative, start) + rng.gauss(0, 0.1) for lk in seen}
        preferred = max(utility, key=utility.get)
        sat = max(1, min(7, round(2 + 5 * utility[preferred] + rng.gauss(0, 0.7))))
        for r in rows:
            r.update(final_look=current, satisfaction=sat, preferred_look=preferred, quiz_correct=int(rng.random() < 0.7))
            store.write("adaptations", r)
        store.write("interactions", {
            "participant": pid, "position": pos, "query_id": qid, "query_type": qtype, "attempt": 1,
            "start_look": start, "looks_seen": ">".join(seen), "final_look": current, "n_looks": len(seen),
            "satisfaction": sat, "preferred_look": preferred})
    store.close()
    return folder


def make(root, n=9, seed=0):
    rng = random.Random(seed)
    return [make_participant(root / f"P{i:02d}", f"P{i:02d}", rng) for i in range(1, n + 1)]
