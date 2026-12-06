"""One feature vector per (state, candidate look). Training and live inference both call `vector()`.

State = the emotion snapshot of the last few seconds (hci.adapt.snapshot: valence, arousal, negative fraction,
8 class probabilities) + the page context (query type, the look on screen, how many switches so far).
Candidate = a look the agent could show next; candidate == current look means "stay".

The model learns P(the student is helped | state, candidate). Interaction terms (candidate x emotion,
candidate x query type) let it learn things like "when negative, `steps` helps on calculation questions".
"""

import numpy as np

from ..storage import EMOTION_CLASSES

LOOKS = ["text", "visual", "steps", "example", "summary", "simple"]
QUERY_TYPES = ["comparison", "concept", "cause-effect", "plan", "calculation", "other"]
EMOTION_NUMERIC = ["valence", "arousal", "negative_fraction", "face_fraction", *[f"p_{c}" for c in EMOTION_CLASSES]]
INTERACT = ["valence", "arousal", "negative_fraction"]


def _f(v, default=0.0):
    try:
        x = float(v)
        return default if x != x else x          # NaN -> default
    except (TypeError, ValueError):
        return default


def names(looks=LOOKS):
    out = list(EMOTION_NUMERIC)
    out += ["stay", "switches_so_far"]
    out += [f"cand={lk}" for lk in looks]
    out += [f"from={lk}" for lk in looks]
    out += [f"type={q}" for q in QUERY_TYPES]
    out += [f"cand={lk}*{e}" for lk in looks for e in INTERACT]
    out += [f"cand={lk}*type={q}" for lk in looks for q in QUERY_TYPES]
    return out


def vector(state, candidate, looks=LOOKS):
    """state: dict with the snapshot keys + `query_type`, `current`, `switches` (see policy.State)."""
    qtype = state.get("query_type") if state.get("query_type") in QUERY_TYPES else "other"
    current = state.get("current", "")
    emo = [_f(state.get(k)) for k in EMOTION_NUMERIC]
    if _f(state.get("face_fraction")) == 0:      # no face: neutral prior instead of zeros everywhere
        emo[EMOTION_NUMERIC.index("p_neutral")] = 1.0
    v = emo
    v += [float(candidate == current), min(_f(state.get("switches")), 4.0) / 4.0]
    v += [float(candidate == lk) for lk in looks]
    v += [float(current == lk) for lk in looks]
    v += [float(qtype == q) for q in QUERY_TYPES]
    e = {k: _f(state.get(k)) for k in INTERACT}
    v += [float(candidate == lk) * e[k] for lk in looks for k in INTERACT]
    v += [float(candidate == lk and qtype == q) for lk in looks for q in QUERY_TYPES]
    return np.asarray(v, dtype=float)


def matrix(rows, looks=LOOKS):
    """rows: [(state, candidate)] -> 2-D array."""
    return np.vstack([vector(s, c, looks) for s, c in rows]) if rows else np.zeros((0, len(names(looks))))
