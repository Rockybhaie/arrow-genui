"""Three modelling tables built from the clean dataset (dataset/).

T1  look recommendation (decision time). For every query where the student saw 2+ looks and named the one that
    helped most: the state the system had when it first changed the look (emotion in the 4 s before, the look on
    screen, how the student read it so far, query type) x every look they saw. Label 1 for the named look.
    This is what a live policy can know: it is used to choose the next look.
T2  keep or undo (decision time). Every automatic switch the student answered: emotion before, from/to look, reading
    behaviour before the switch. Label 1 = kept, 0 = went back.
T3  implicit preference (after the fact). For the same queries as T1, every look they saw described by what happened
    WHILE it was on screen: dwell time, emotion, gaze on charts/tables/text, scrolling, whether they ended on it.
    Answers "do these signals reveal which look helped?" (emotion as implicit feedback), not a live policy.

Feature columns carry a prefix that names their group; the ablations and fusion use the groups:
    C: context (query type, candidate look, look on screen, position, candidate x query type)
    E: emotion as measured (valence, arousal, negative share, 8 class probabilities)
    D: emotion relative to the student's own rest baseline (E minus their mean during the 15-30 s rest)
    G: gaze (share of valid gaze on visual / table / text / structured blocks / buttons)
    B: behaviour (dwell, scrolling, mouse, clicks, visit order, ended on it)
"""

import numpy as np
import pandas as pd

from .. import dataset
from ..storage import EMOTION_CLASSES

LOOKS = ["text", "visual", "steps", "example", "summary", "simple"]
QUERY_TYPES = ["comparison", "concept", "cause-effect", "plan", "calculation"]
NEGATIVE = ["anger", "contempt", "disgust", "fear", "sad"]
EMO = ["valence", "arousal", *[f"p_{c}" for c in EMOTION_CLASSES]]
GAZE_GROUPS = {
    "visual": ("chart", "diagram"),
    "table": ("table",),
    "text": ("paragraph", "bullets", "heading"),
    "structured": ("steps", "cards", "example", "formula", "callout"),
}
GROUPS = ["C", "E", "D", "G", "B"]
GROUP_NAMES = {"C": "context", "E": "emotion", "D": "emotion (baseline-corrected)", "G": "gaze", "B": "behaviour"}
WINDOW = 4.0


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def gaze_group(block):
    block = str(block)
    if block.startswith("ui:"):
        return "ui"
    if not block.startswith("block:"):
        return "off"
    kind = block.rsplit(":", 1)[-1]
    for g, kinds in GAZE_GROUPS.items():
        if kind.startswith(kinds):
            return g
    return "text"


class Data:
    """The dataset tables, loaded once, with per-participant rest baselines."""

    def __init__(self, root=dataset.OUT):
        self.participants = dataset.load("participants.csv", root)
        self.interactions = dataset.load("interactions.csv", root)
        self.adaptations = dataset.load("adaptations.csv", root)
        for c in ("t", "n_auto_before", "satisfaction"):
            self.adaptations[c] = _num(self.adaptations[c])
        tl = pd.read_csv(f"{root}/timeline.csv.gz", low_memory=False)
        tl["query_id"] = tl["query_id"].fillna("")
        tl["look"] = tl["look"].fillna("")
        tl["ggroup"] = np.where(_num(tl["gaze_valid"]).fillna(0) > 0.5, tl["gaze_block"].map(gaze_group), "")
        tl["has_face"] = _num(tl["face"]).fillna(0) > 0.5
        tl["neg"] = tl[[f"p_{c}" for c in NEGATIVE]].sum(axis=1, min_count=1)
        self.timeline = tl
        base = tl[(tl["phase"] == "baseline") & tl["has_face"]]
        self.baseline = base.groupby("participant")[[*EMO, "neg"]].mean()
        self.reading = {k: g for k, g in tl[tl["phase"] == "query"].groupby(["participant", "query_id"])}
        self.position = {(r["participant"], r["query_id"]): int(r["position"]) for r in self.interactions.to_dict("records")}

    # --------------------------------------------------------------- segment summaries
    def emotion(self, rows, pid, raw=None):
        """E (as measured) and D (minus rest baseline) for a slice of the timeline, or for a given raw snapshot."""
        if raw is None:
            f = rows[rows["has_face"]]
            raw = {k: float(f[k].mean()) if len(f) else np.nan for k in [*EMO, "neg"]}
        base = self.baseline.loc[pid] if pid in self.baseline.index else None
        out = {}
        for k in [*EMO, "neg"]:
            v = raw.get(k, np.nan)
            out[f"E:{k}"] = v
            out[f"D:{k}"] = v - base[k] if base is not None and v == v else np.nan
        return out

    @staticmethod
    def gaze(rows):
        valid = rows[rows["ggroup"] != ""]
        n = len(valid)
        out = {f"G:{g}": (valid["ggroup"] == g).sum() / n if n else np.nan for g in [*GAZE_GROUPS, "ui"]}
        out["G:valid"] = n / len(rows) if len(rows) else np.nan
        return out

    @staticmethod
    def behaviour(rows):
        secs = len(rows) * 0.1
        return {"B:dwell_s": secs,
                "B:scroll_rate": _num(rows["scrolls"]).fillna(0).sum() / secs if secs else 0.0,
                "B:click_rate": _num(rows["clicks"]).fillna(0).sum() / secs if secs else 0.0,
                "B:mouse_rate": _num(rows["mouse_dist"]).fillna(0).sum() / secs if secs else 0.0}

    def query_rows(self, pid, qid):
        return self.reading.get((pid, qid), self.timeline.iloc[:0])


def _context(query_type, candidate, current, position, prefix="cand"):
    c = {f"C:type={q}": float(query_type == q) for q in QUERY_TYPES}
    c.update({f"C:{prefix}={lk}": float(candidate == lk) for lk in LOOKS})
    c.update({f"C:cur={lk}": float(current == lk) for lk in LOOKS})
    c.update({f"C:{prefix}={lk}*type={q}": float(candidate == lk and query_type == q) for lk in LOOKS for q in QUERY_TYPES})
    c["C:stay"] = float(candidate == current)
    c["C:position"] = position
    return c


def _interact(feats, candidate, keys=("valence", "arousal", "neg")):
    """Candidate x emotion terms (so a linear model can learn 'when negative, steps helps')."""
    out = {}
    for grp in ("E", "D"):
        for k in keys:
            v = feats.get(f"{grp}:{k}", np.nan)
            out.update({f"{grp}:cand={lk}*{k}": (v if candidate == lk else 0.0) for lk in LOOKS})
    return out


def seen_looks(row):
    return list(dict.fromkeys(x for x in str(row["looks_seen"]).split(">") if x))


def choice_sets(d):
    i = d.interactions.copy()
    i["seen"] = i.apply(seen_looks, axis=1)
    return i[(i["seen"].str.len() >= 2) & (i["preferred_look"] != "")]


def emotion_features(raw, base):
    """E and D groups from a raw emotion snapshot {valence, arousal, p_*} and a rest baseline (same keys + neg)."""
    raw = {k: _f(raw.get(k)) for k in EMO}
    raw["neg"] = sum(raw[f"p_{c}"] for c in NEGATIVE) if all(raw[f"p_{c}"] == raw[f"p_{c}"] for c in NEGATIVE) else np.nan
    out = {}
    for k in [*EMO, "neg"]:
        v = raw[k]
        b = _f((base or {}).get(k))
        out[f"E:{k}"] = v
        out[f"D:{k}"] = v - b if v == v and b == b else np.nan
    return out


def decision_row(query_type, candidate, current, position, emotion_raw, baseline, behaviour, gaze=None):
    """One T1 feature row: used for training AND by the live policy, so both see exactly the same features."""
    state = emotion_features(emotion_raw, baseline)
    state.update(gaze or {f"G:{g}": np.nan for g in [*GAZE_GROUPS, "ui", "valid"]})
    state.update({f"B:{k}": _f(v) for k, v in (behaviour or {}).items()})
    f = _context(query_type, candidate, current, position)
    f.update(state)
    f.update(_interact(state, candidate))
    return f


def _f(v):
    try:
        x = float(v)
        return x
    except (TypeError, ValueError):
        return np.nan


def t1(d):
    """Look recommendation at decision time."""
    rows = []
    for r in choice_sets(d).to_dict("records"):
        pid, qid = r["participant"], r["query_id"]
        ad = d.adaptations[(d.adaptations["participant"] == pid) & (d.adaptations["query_id"] == qid)]
        if ad.empty:
            continue
        first = ad.sort_values("t").iloc[0]
        t_first, current = float(first["t"]), first["from_look"]
        raw = {k: first.get(f"before_{k}") for k in EMO}
        base = d.baseline.loc[pid].to_dict() if pid in d.baseline.index else {}
        q = d.query_rows(pid, qid)
        before = q[(q["t_rel"] < t_first) & (q["look"] == current)]
        gaze = d.gaze(before)
        beh = {k.split(":", 1)[1]: v for k, v in d.behaviour(before).items()}
        for cand in r["seen"]:
            f = {"group": pid, "set_id": f"{pid}:{qid}", "query_type": r["query_type"], "candidate": cand,
                 "label": int(cand == r["preferred_look"])}
            f.update(decision_row(r["query_type"], cand, current, r["position"], raw, base, beh, gaze))
            rows.append(f)
    return pd.DataFrame(rows)


def t2(d):
    """Keep (1) or go back (0) after an automatic switch."""
    ad = d.adaptations[(d.adaptations["trigger"] == "auto") & d.adaptations["response"].isin(["keep", "back"])]
    rows = []
    for r in ad.to_dict("records"):
        pid, qid, t = r["participant"], r["query_id"], float(r["t"])
        raw = {k: _num(pd.Series([r.get(f"before_{k}")])).iloc[0] for k in EMO}
        raw["neg"] = sum(raw[f"p_{c}"] for c in NEGATIVE)
        f = {"group": pid, "set_id": r["adaptation_id"] + ":" + pid, "query_type": r["query_type"],
             "candidate": r["to_look"], "label": int(r["response"] == "keep")}
        f.update(_context(r["query_type"], r["to_look"], r["from_look"], d.position.get((pid, qid), 0), "to"))
        f["C:n_auto_before"] = r["n_auto_before"]
        f.update(d.emotion(None, pid, raw))
        q = d.query_rows(pid, qid)
        on_from = q[(q["t_rel"] < t) & (q["look"] == r["from_look"])]
        recent = q[(q["t_rel"] >= t - WINDOW) & (q["t_rel"] < t)]
        f.update(d.gaze(recent))
        f.update(d.behaviour(on_from))
        rows.append(f)
    return pd.DataFrame(rows)


def t3(d):
    """Implicit preference: signals recorded while each seen look was on screen."""
    rows = []
    for r in choice_sets(d).to_dict("records"):
        pid, qid = r["participant"], r["query_id"]
        q = d.query_rows(pid, qid)
        shown = q[q["look"] != ""]
        total = len(shown) or 1
        visits = (shown["look"] != shown["look"].shift()).groupby(shown["look"]).sum()
        order = list(dict.fromkeys(shown["look"]))
        for cand in r["seen"]:
            on = shown[shown["look"] == cand]
            f = {"group": pid, "set_id": f"{pid}:{qid}", "query_type": r["query_type"], "candidate": cand,
                 "label": int(cand == r["preferred_look"])}
            f.update(_context(r["query_type"], cand, r["start_look"], r["position"]))
            f.update(d.emotion(on, pid))
            f.update(d.gaze(on))
            f.update(d.behaviour(on))
            f["B:dwell_share"] = len(on) / total
            f["B:visits"] = float(visits.get(cand, 0))
            f["B:order"] = float(order.index(cand)) if cand in order else np.nan
            f["B:is_final"] = float(cand == r["final_look"])
            rows.append(f)
    return pd.DataFrame(rows)


TASKS = {
    "T1": dict(build=t1, kind="choice", title="Look recommendation (decision time)"),
    "T2": dict(build=t2, kind="binary", title="Keep or go back after an automatic switch"),
    "T3": dict(build=t3, kind="choice", title="Implicit preference (signals while each look was shown)"),
}


def columns(df, groups):
    return [c for c in df.columns if ":" in c and c.split(":", 1)[0] in groups and c[0] in GROUPS and c[1] == ":"]
