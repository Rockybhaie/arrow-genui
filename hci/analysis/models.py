"""The compared models. Every model has fit(X, y, meta) and score(X, meta) -> one score per row (higher = more
likely the look the student preferred / more likely kept). `meta` carries candidate and query type for the baselines.
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Random:
    name, label, grid = "random", "Random", [{}]

    def __init__(self, seed=0, **_):
        self.rng = np.random.default_rng(seed)

    def fit(self, X, y, meta):
        return self

    def score(self, X, meta):
        return self.rng.random(len(meta))


class Popular:
    """How often a look was the preferred one when it was shown (training data only); query type optional."""
    name, label, grid = "popular", "Most popular look", [{}]
    by_type = False

    def __init__(self, seed=0, **_):
        pass

    def fit(self, X, y, meta):
        df = meta.assign(y=y)
        self.prior = float(np.mean(y))
        self.rate = df.groupby("candidate")["y"].mean().to_dict()
        self.rate_t = df.groupby(["query_type", "candidate"])["y"].agg(["mean", "size"]).to_dict("index")
        return self

    def score(self, X, meta):
        out = []
        for c, q in zip(meta["candidate"], meta["query_type"]):
            base = self.rate.get(c, self.prior)
            if self.by_type and (q, c) in self.rate_t:
                m = self.rate_t[(q, c)]
                base = (m["mean"] * m["size"] + base * 5) / (m["size"] + 5)        # shrink to the overall rate
            out.append(base)
        return np.asarray(out, dtype=float)


class PopularByType(Popular):
    name, label, by_type = "popular_type", "Most popular look per query type", True


class _Sk:
    """A scikit-learn classifier with an imputer in front (and a scaler for the linear / neural models)."""
    scale = False

    def __init__(self, seed=0, **params):
        self.seed, self.params = seed, params

    def make(self):
        raise NotImplementedError

    def fit(self, X, y, meta):
        steps = [SimpleImputer(strategy="median")]
        if self.scale:
            steps.append(StandardScaler())
        self.constant = None
        if len(set(y)) < 2:
            self.constant = float(np.mean(y))
            return self
        self.pipe = make_pipeline(*steps, self.make())
        with warnings.catch_warnings():                     # small MLPs on ~800 rows: a few folds stop at max_iter
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.pipe.fit(X, y)
        return self

    def score(self, X, meta):
        if self.constant is not None:
            return np.full(len(X), self.constant)
        return self.pipe.predict_proba(X)[:, 1]


class Logistic(_Sk):
    name, label, scale = "logreg", "Logistic regression", True
    grid = [{"C": c} for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)]

    def make(self):
        return LogisticRegression(C=self.params.get("C", 0.1), max_iter=5000, class_weight="balanced")


class Forest(_Sk):
    name, label = "forest", "Random forest"
    grid = [{"max_depth": d, "min_samples_leaf": m} for d in (3, 6) for m in (3, 10)]

    def make(self):
        return RandomForestClassifier(n_estimators=150, max_depth=self.params.get("max_depth"),
                                      min_samples_leaf=self.params.get("min_samples_leaf", 5), max_features="sqrt",
                                      class_weight="balanced", random_state=self.seed, n_jobs=1)


class Boosting(_Sk):
    name, label = "boosting", "Gradient boosting"
    grid = [{"learning_rate": lr, "max_depth": d} for lr in (0.03, 0.1) for d in (2, 3)]

    def make(self):
        return HistGradientBoostingClassifier(learning_rate=self.params.get("learning_rate", 0.05),
                                              max_depth=self.params.get("max_depth", 3), max_iter=150,
                                              l2_regularization=1.0, min_samples_leaf=10,
                                              class_weight="balanced", random_state=self.seed)


class MLP(_Sk):
    name, label, scale = "mlp", "Neural network (MLP)", True
    grid = [{"alpha": a} for a in (0.01, 0.1, 1.0, 3.0)]

    def make(self):
        return MLPClassifier(hidden_layer_sizes=(32,), alpha=self.params.get("alpha", 1.0), max_iter=1000,
                             random_state=self.seed)


BASELINES = [Random, Popular, PopularByType]
LEARNED = [Logistic, Forest, Boosting, MLP]
ALL = BASELINES + LEARNED
BY_NAME = {m.name: m for m in ALL}
