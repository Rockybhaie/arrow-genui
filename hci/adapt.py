"""When an answer switches look by itself, and which look it switches to.

The rule only reads the emotion stream (emotion.csv rows), so it works with any emotion source that
writes the same columns. Everything it decides is logged with the emotion snapshot that caused it:
that snapshot -> look change -> the participant's reaction is the training data for the later agent.
"""

import random
from collections import Counter


def rows_as_dicts(columns, rows):
    return [dict(zip(columns, r)) for r in rows]


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def is_negative(sample, cfg):
    """A face sample counts as negative when valence is low or the negative classes are likely.

    With cfg["baseline"] (the student's own calm-face means, {"valence", "neg"}) the test is relative to that
    baseline instead: valence fell by more than `relative_valence_below`, or the negative-class probability rose by
    more than `relative_negative_above`. This matters: the emotion model reads many resting faces as negative
    (study data: mean resting valence -0.42), so absolute thresholds fire on calm students.
    """
    if str(sample.get("face")) not in ("1", "True", "true"):
        return False
    v = _f(sample.get("valence"))
    p = sum(_f(sample.get(f"p_{c}")) or 0.0 for c in cfg["negative_classes"])
    base = cfg.get("baseline")
    if base:
        if v is not None and base.get("valence") is not None and v - base["valence"] < cfg.get("relative_valence_below", -0.30):
            return True
        return base.get("neg") is not None and p - base["neg"] > cfg.get("relative_negative_above", 0.15)
    if v is not None and v < cfg["valence_below"]:
        return True
    return p > cfg["negative_prob_above"]


def snapshot(samples, cfg):
    """Summary of a window of emotion samples (stored with every look change)."""
    faces = [s for s in samples if str(s.get("face")) in ("1", "True", "true")]
    out = {"samples": len(samples), "face_fraction": round(len(faces) / len(samples), 3) if samples else 0.0,
           "negative_fraction": round(sum(is_negative(s, cfg) for s in faces) / len(faces), 3) if faces else 0.0,
           "valence": "", "arousal": "", "dominant": ""}
    if faces:
        for key in ("valence", "arousal"):
            vals = [x for x in (_f(s.get(key)) for s in faces) if x is not None]
            out[key] = round(sum(vals) / len(vals), 4) if vals else ""
        out["dominant"] = Counter(s.get("emotion") for s in faces).most_common(1)[0][0]
        probs = {}
        for s in faces:
            for k, v in s.items():
                if k.startswith("p_") and _f(v) is not None:
                    probs[k] = probs.get(k, 0.0) + _f(v)
        out.update({k: round(v / len(faces), 4) for k, v in sorted(probs.items())})
    return out


class QueryAdapter:
    """Adaptation state for one query (one answer being read)."""

    def __init__(self, cfg, looks, start_look, rng=None, chooser=None):
        """cfg["static"] = never switch by itself (live-test control condition; manual changes still work).
        chooser(adapter, snapshot) -> look: replaces the random choice (live test: the trained look scorer)."""
        self.cfg = cfg
        self.chooser = chooser
        self.looks = list(looks)
        self.current = start_look
        self.seen = [start_look]
        self.n_auto = 0
        self.last_switch = None
        self.shown_at = None        # when the current look appeared (set by the caller / switched())
        self.rng = rng or random.Random()

    def window_state(self, samples, t):
        """(fires, snapshot) for the samples of the last `window` seconds before t.

        With cfg["window_after_look"] only samples from after the current look appeared count, so the earliest
        switch comes one full window after the answer is shown (the face must react to the answer, not to waiting
        for it). The original study did not have this rule; the system evaluation's replay showed that without it a
        quarter of live switches would fire at the first poll."""
        w = self.cfg["window"]
        start = t - w
        if self.cfg.get("window_after_look") and self.shown_at is not None:
            start = max(start, self.shown_at)
        recent = [s for s in samples if start <= _f(s.get("t")) <= t]
        snap = snapshot(recent, self.cfg)
        if len(recent) < 2:
            return False, snap
        span = _f(recent[-1]["t"]) - _f(recent[0]["t"])
        covered = span >= 0.8 * w and snap["face_fraction"] >= 0.8
        return covered and snap["negative_fraction"] >= self.cfg["min_fraction"], snap

    def should_switch(self, samples, t):
        """The look to switch to now, or None. `t` is the master clock."""
        if self.cfg.get("static") or self.n_auto >= self.cfg["max_auto_per_query"]:
            return None, None
        if self.last_switch is not None and t - self.last_switch < self.cfg["cooldown"]:
            return None, None
        fires, snap = self.window_state(samples, t)
        if not fires:
            return None, snap
        return self.next_look(snap), snap

    def next_look(self, snap=None):
        if self.chooser is not None:
            return self.chooser(self, snap or {})
        unseen = [lk for lk in self.looks if lk not in self.seen]
        pool = unseen or [lk for lk in self.looks if lk != self.current]
        if self.cfg.get("policy", "random_unseen") != "random_unseen":
            raise ValueError(f"unknown adaptation policy {self.cfg.get('policy')}")
        return self.rng.choice(pool)

    def switched(self, to, t, auto):
        self.current = to
        self.shown_at = t
        if to not in self.seen:
            self.seen.append(to)
        self.last_switch = t
        if auto:
            self.n_auto += 1
