"""The look-scoring model trained by `python run.py train-live` on the clean dataset (task T1 of the comparison),
used live by LearnedPolicy. It scores each candidate look with exactly the features of hci.analysis.features
(decision_row), so training and live use cannot drift apart.

Live state (built by the runtime, see policy.state_of):
  query_type, current, position          page context
  valence, arousal, p_<class>             the emotion window (adapt.snapshot)
  baseline                                the student's own calm-face means (from the 10 s camera check), or {}
  behaviour                               dwell_s / scroll_rate / click_rate / mouse_rate on the current look
"""

import datetime as dt
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .. import paths
from ..analysis import features as F
from ..analysis import models as M

DEFAULT = paths.ROOT / "models" / "genui_policy.joblib"
KIND = "t1-v2"


def is_t1(path):
    try:
        return joblib.load(path).get("kind") == KIND
    except Exception:          # noqa: BLE001 - any unreadable / other-format file: not ours
        return False


class T1Scorer:
    def __init__(self, path=DEFAULT):
        blob = joblib.load(path)
        if blob.get("kind") != KIND:
            raise ValueError(f"{path} is not a {KIND} model")
        self.model, self.columns, self.meta, self.path = blob["model"], blob["columns"], blob["meta"], Path(path)

    def rows(self, state, candidates):
        emo = {k: state.get(k) for k in F.EMO}
        return pd.DataFrame([F.decision_row(state.get("query_type", "other"), c, state.get("current", ""),
                                            state.get("position", 1), emo, state.get("baseline") or {},
                                            state.get("behaviour") or {}) for c in candidates])

    def score(self, state, candidates):
        df = self.rows(state, candidates).reindex(columns=self.columns)
        meta = pd.DataFrame({"candidate": list(candidates), "query_type": state.get("query_type", "other")})
        s = self.model.score(df.to_numpy(dtype=float), meta)
        return {c: round(float(v), 4) for c, v in zip(candidates, s)}

    def prior(self, candidates):
        """Scores with no emotion and no reading yet (used to pick the first look for a new question)."""
        return self.score({"query_type": "other", "current": "", "position": 1}, candidates)


def train(model_name="logreg", params=None, groups=None, out=DEFAULT, metrics=None):
    from ..analysis import compare
    groups = groups or compare.LIVE_GROUPS
    data = F.Data()
    df = F.t1(data)
    cols = F.columns(df, groups)
    cls = M.BY_NAME[model_name]
    if params is None:
        params = compare.select(cls, df, cols, "choice", np.arange(len(df)), 0)
    model = cls(seed=0, **params).fit(df[cols].to_numpy(dtype=float), df["label"].to_numpy(),
                                      df[["candidate", "query_type"]])
    meta = {"kind": KIND, "trained": dt.datetime.now().isoformat(timespec="seconds"), "model": model_name,
            "label": cls.label, "params": params, "groups": groups, "rows": int(len(df)),
            "choice_sets": int(df["set_id"].nunique()), "participants": int(df["group"].nunique()),
            "metrics": metrics or {}}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"kind": KIND, "model": model, "columns": cols, "meta": meta}, out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
