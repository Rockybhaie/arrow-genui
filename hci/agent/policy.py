"""Inference: given the live emotion window and a page's state, decide whether to change the look and to what.

  WHEN  the study's trigger (hci.adapt): sustained negative face for `window` s, cooldown, max switches per page.
        Kept identical to the study so live behaviour matches the conditions the training data came from.
  WHICH RulePolicy    random look not seen yet (exactly what the study did; the baseline)
        LearnedPolicy scores every look with the trained model, including the current one ("stay"):
                      - switch to the best unseen look if it beats staying by `margin`
                      - otherwise hold (the model thinks the current look is still the best bet)
                      - with probability `explore`, take a random unseen look instead, so live use keeps
                        producing unbiased data for retraining

Output of one decision (sent to the page as JSON):
  {"switch": true, "to": "steps", "from": "text", "scores": {"steps": 0.71, "text": 0.42, ...},
   "reason": "model", "emotion": {valence, arousal, negative_fraction, dominant, ...}}
"""

import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .. import adapt, paths
from .model import DEFAULT_PATH, LookScorer


@dataclass
class Decision:
    switch: bool
    to: str = ""
    frm: str = ""
    reason: str = ""
    scores: dict = field(default_factory=dict)
    emotion: dict = field(default_factory=dict)

    def as_json(self):
        d = asdict(self)
        d["from"] = d.pop("frm")
        return d


def state_of(snapshot, adapter, query_type):
    """Everything a scorer may use: the emotion window, the page, and extras the runtime keeps on the adapter
    (position, the student's calm-face baseline, reading behaviour on the current look)."""
    return {**snapshot, "current": adapter.current, "switches": len(adapter.seen) - 1, "query_type": query_type,
            **(getattr(adapter, "extra", None) or {})}


class RulePolicy:
    name = "rule"

    def __init__(self, cfg, rng=None):
        self.cfg = cfg
        self.rng = rng or random.Random()

    def info(self):
        return {"policy": self.name, "model": None}

    def rank(self, snapshot, adapter, query_type):
        """Order for the 'Show this differently' picker (no model: the configured order)."""
        return {lk: None for lk in adapter.looks if lk != adapter.current}

    def choose(self, snapshot, adapter, query_type, proposed):
        return Decision(True, proposed, adapter.current, "rule: random unseen look")

    def decide(self, samples, t, adapter, query_type):
        to, snap = adapter.should_switch(samples, t)
        snap = snap or {}
        if to is None:
            return Decision(False, emotion=snap, reason="no trigger")
        d = self.choose(snap, adapter, query_type, to)
        d.emotion = snap
        return d


class LearnedPolicy(RulePolicy):
    name = "model"

    def __init__(self, cfg, scorer, margin=0.05, explore=0.1, rng=None):
        super().__init__(cfg, rng)
        self.scorer = scorer
        self.margin = margin
        self.explore = explore

    def info(self):
        m = self.scorer.meta
        return {"policy": self.name, "model": str(self.scorer.path.name), "trained": m.get("trained"),
                "estimator": m.get("label", "logistic regression"), "groups": m.get("groups"),
                "examples": m.get("rows") or m.get("metrics", {}).get("examples"), "margin": self.margin,
                "explore": self.explore}

    def rank(self, snapshot, adapter, query_type):
        scores = self.scorer.score(state_of(snapshot, adapter, query_type), adapter.looks)
        return dict(sorted(((k, v) for k, v in scores.items() if k != adapter.current), key=lambda kv: -kv[1]))

    def choose(self, snapshot, adapter, query_type, proposed):
        scores = self.scorer.score(state_of(snapshot, adapter, query_type), adapter.looks)
        unseen = [lk for lk in adapter.looks if lk not in adapter.seen]
        pool = unseen or [lk for lk in adapter.looks if lk != adapter.current]
        if self.rng.random() < self.explore:
            return Decision(True, proposed, adapter.current, "explore: random unseen look", scores)
        best = max(pool, key=lambda lk: scores[lk])
        if scores[best] - scores[adapter.current] < self.margin:
            return Decision(False, "", adapter.current, "model: current look still best", scores)
        return Decision(True, best, adapter.current, "model", scores)


def load(cfg, agent_cfg, name="auto", rng=None):
    """name: auto (model if trained, else rule) | rule | model. Returns (policy, note)."""
    path = Path(agent_cfg.get("model") or DEFAULT_PATH)
    if not path.is_absolute():
        path = paths.ROOT / path
    if name == "rule":
        return RulePolicy(cfg, rng), "rule policy (study baseline)"
    try:
        from .scorer import T1Scorer, is_t1
        scorer = T1Scorer(path) if is_t1(path) else LookScorer(path)
    except FileNotFoundError:
        if name == "model":
            raise
        return RulePolicy(cfg, rng), f"no trained model at {paths.rel(path)}: using the rule policy"
    return (LearnedPolicy(cfg, scorer, agent_cfg.get("margin", 0.05), agent_cfg.get("explore", 0.1), rng),
            f"trained model {paths.rel(path)}")


def new_adapter(cfg, looks, start, rng=None):
    return adapt.QueryAdapter(cfg, looks, start, rng)
