"""The look-scoring model: P(helped | emotion state, page context, candidate look).

A regularised logistic regression on soft labels (each example becomes a "helped" row weighted by its reward
and a "not helped" row weighted by 1 - reward). It is deliberately small: 45 interactions from 9 people
cannot support anything bigger, it trains in milliseconds, and its weights can be read and reported.
Swap in a bigger model here once the ~125-student data exists; nothing else has to change.
"""

import datetime as dt
import json
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import paths
from . import features

DEFAULT_PATH = paths.ROOT / "models" / "genui_policy.joblib"
VERSION = 1


def _soft(df):
    X = features.matrix(list(zip(df["state"], df["candidate"])))
    r = df["reward"].to_numpy(dtype=float)
    w = df["weight"].to_numpy(dtype=float)
    X2 = np.vstack([X, X])
    y2 = np.r_[np.ones(len(X)), np.zeros(len(X))]
    w2 = np.r_[w * r, w * (1 - r)]
    keep = w2 > 0
    return X2[keep], y2[keep], w2[keep]


def fit(df, C=0.05):
    X, y, w = _soft(df)
    if len(set(y)) < 2:
        raise ValueError("training data has only one outcome (every change was kept, or every one rejected)")
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    pipe.fit(X, y, logisticregression__sample_weight=w)
    return pipe


def predict(pipe, df):
    return pipe.predict_proba(features.matrix(list(zip(df["state"], df["candidate"]))))[:, 1]


def _top1(df, p):
    """On 'which look helped most' choice sets: how often the highest-scored look is the one the student named."""
    pref = df.assign(p=p)[df["kind"] == "preferred"]
    hits = []
    for _, g in pref.groupby("choice_set"):
        if g["reward"].max() == 1:
            hits.append(float(g.loc[g["p"].idxmax(), "reward"] == 1))
    return (float(np.mean(hits)), len(hits)) if hits else (None, 0)


def evaluate(df, C=0.05, seed=0):
    """Leave-participants-out cross-validation against two baselines (random look; most popular look)."""
    groups = df["group"].astype(str).to_numpy()
    n_groups = len(set(groups))
    if n_groups < 2:
        return {"note": "need at least 2 participants for cross-validation"}
    folds = GroupKFold(n_splits=min(5, n_groups))
    model_p = np.full(len(df), np.nan)
    pop_p = np.full(len(df), np.nan)
    for tr, te in folds.split(df, groups=groups):
        train, test = df.iloc[tr], df.iloc[te]
        try:
            model_p[te] = predict(fit(train, C), test)
        except ValueError:
            model_p[te] = train["reward"].mean()
        popular = train[train["reward"] >= 0.5]["candidate"].value_counts(normalize=True)
        pop_p[te] = test["candidate"].map(popular).fillna(0).to_numpy()

    y = (df["reward"] >= 0.5).astype(int).to_numpy()
    w = df["weight"].to_numpy()
    const = np.full(len(df), np.average(df["reward"], weights=w))
    out = {"examples": int(len(df)), "participants": n_groups, "folds": folds.get_n_splits()}
    if len(set(y)) == 2:
        out["log_loss_model"] = round(float(log_loss(y, np.clip(model_p, 1e-4, 1 - 1e-4), sample_weight=w)), 4)
        out["log_loss_constant"] = round(float(log_loss(y, const, sample_weight=w)), 4)
    rng = random.Random(seed)
    rand_p = np.array([rng.random() for _ in range(len(df))])
    for name, p in (("model", model_p), ("popular_look", pop_p), ("random_look", rand_p)):
        acc, n = _top1(df, p)
        out[f"top1_preferred_{name}"] = None if acc is None else round(acc, 3)
        out["choice_sets"] = n
    return out


def train(df, path=DEFAULT_PATH, C=0.05, source=""):
    metrics = evaluate(df, C)
    pipe = fit(df, C)
    names = features.names()
    coefs = pipe.named_steps["logisticregression"].coef_[0]
    top = sorted(zip(names, coefs), key=lambda x: -abs(x[1]))[:15]
    meta = {"version": VERSION, "trained": dt.datetime.now().isoformat(timespec="seconds"), "source": source,
            "looks": features.LOOKS, "query_types": features.QUERY_TYPES, "n_features": len(names), "C": C,
            "examples_by_kind": df["kind"].value_counts().to_dict(), "metrics": metrics,
            "strongest_weights": [[n, round(float(c), 3)] for n, c in top]}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "meta": meta}, path)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class LookScorer:
    """The trained model at inference time."""

    def __init__(self, path=DEFAULT_PATH):
        blob = joblib.load(path)
        self.pipe, self.meta, self.path = blob["pipeline"], blob["meta"], Path(path)
        if self.meta.get("version") != VERSION:
            raise ValueError(f"{path} was trained with model version {self.meta.get('version')}, need {VERSION}")

    def score(self, state, candidates):
        """{look: P(helped)} for every candidate (the current look = 'stay')."""
        X = features.matrix([(state, c) for c in candidates])
        return {c: round(float(p), 4) for c, p in zip(candidates, self.pipe.predict_proba(X)[:, 1])}
