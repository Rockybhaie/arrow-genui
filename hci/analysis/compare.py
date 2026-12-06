"""Model comparison on the clean dataset: participant-grouped nested cross-validation, repeated over seeds.

    python run.py compare                 # everything below, writes results/
    python run.py compare --quick         # 2 seeds, fewer ablations (a few minutes) for a dry run

Protocol (the same for every model, so the numbers are comparable)
  * outer loop: participants split into 5 folds; a participant's rows are never in train and test at once
  * inner loop: on the training participants only, 3 grouped folds pick the hyper-parameters from a small grid
  * repeated with 5 seeds (different participant-to-fold assignments); tables report mean ± std over seeds
  * 95 % confidence intervals: participants resampled 2000 times (bootstrap) on the seed-averaged results
  * "vs popular": paired bootstrap over participants of (model - most popular look); p = share of resamples <= 0

Experiments
  main      every model x every task on all feature groups
  ablation  feature groups added one at a time (context, emotion, baseline-corrected emotion, gaze, behaviour)
  fusion    early fusion (one model on all groups) vs late fusion (one model per group, scores averaged / weighted)
  by_type   best model vs most popular look, per query type
  confusion predicted vs preferred look for the best model
  importance permutation importance of single features (best model, held-out folds)
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from .. import paths
from . import features as F
from . import models as M

OUT = paths.ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]
K_OUTER, K_INNER = 5, 3
FULL = ["C", "E", "D", "G", "B"]
ABLATION = [["C"], ["C", "E"], ["C", "D"], ["C", "G"], ["C", "B"], ["C", "D", "G"], ["C", "D", "B"],
            ["C", "D", "G", "B"], ["C", "E", "D", "G", "B"]]
ABLATION_T3_EXTRA = [["E"], ["D"], ["G"], ["B"], ["E", "D"], ["D", "G", "B"]]
LIVE_GROUPS = ["C", "E", "D", "B"]          # what the live Arrow app can measure without gaze calibration


def fs_name(groups):
    return "+".join(groups)


# ------------------------------------------------------------------------------------------------ splitting
def group_folds(groups, k, seed):
    uniq = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


# ------------------------------------------------------------------------------------------------ metrics
def choice_hits(meta, scores, seed=0):
    """Per choice set: 1 if the top-scored look is the preferred one; reciprocal rank of the preferred look."""
    rng = np.random.default_rng(seed + 991)
    s = np.asarray(scores, dtype=float) + rng.random(len(scores)) * 1e-9          # random tie-break
    df = meta[["set_id", "group", "candidate", "label", "query_type"]].assign(s=s)
    out = []
    for sid, g in df.groupby("set_id", sort=False):
        g = g.sort_values("s", ascending=False)
        rank = int(np.argmax(g["label"].to_numpy() == 1)) + 1
        out.append({"set_id": sid, "group": g["group"].iloc[0], "query_type": g["query_type"].iloc[0],
                    "hit": float(rank == 1), "rr": 1.0 / rank, "k": len(g), "pred": g["candidate"].iloc[0],
                    "true": g.loc[g["label"] == 1, "candidate"].iloc[0]})
    return pd.DataFrame(out)


def metrics(kind, meta, scores, seed=0, threshold=0.5):
    if kind == "choice":
        h = choice_hits(meta, scores, seed)
        return {"top1": h["hit"].mean(), "mrr": h["rr"].mean(), "chance": (1 / h["k"]).mean()}, h
    y = meta["label"].to_numpy()
    pred = (np.asarray(scores) >= threshold).astype(int)
    auc = roc_auc_score(y, scores) if len(set(y)) == 2 and np.ptp(scores) > 0 else 0.5
    unit = meta[["set_id", "group", "query_type", "label"]].assign(score=scores, pred=pred,
                                                                     hit=(pred == y).astype(float))
    return {"auc": auc, "bal_acc": balanced_accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
            "acc": float((pred == y).mean())}, unit


PRIMARY = {"choice": "top1", "binary": "auc"}
INNER_METRIC = {"choice": "mrr", "binary": "auc"}


# ------------------------------------------------------------------------------------------------ fitting
def _fit_score(cls, params, seed, df, cols, tr, te):
    m = cls(seed=seed, **params)
    X = df[cols].to_numpy(dtype=float) if cols else np.zeros((len(df), 1))
    meta = df[["candidate", "query_type"]]
    m.fit(X[tr], df["label"].to_numpy()[tr], meta.iloc[tr])
    return m.score(X[te], meta.iloc[te])


def _threshold(kind, cls, y_train):
    """Binary task: models with class weights are calibrated around 0.5; frequency baselines around the base rate."""
    if kind != "binary":
        return 0.5
    return 0.5 if issubclass(cls, M._Sk) else float(np.mean(y_train))


def select(cls, df, cols, kind, idx, seed, with_score=False):
    """Inner grouped CV grid search on the rows `idx`. Returns the best params (and its inner score if asked)."""
    if len(cls.grid) == 1 and not with_score:
        return cls.grid[0]
    sub = df.iloc[idx].reset_index(drop=True)
    best, best_v = cls.grid[0], -np.inf
    for params in cls.grid:
        vals = []
        for tr, te in group_folds(sub["group"].to_numpy(), K_INNER, seed + 100):
            s = _fit_score(cls, params, seed, sub, cols, tr, te)
            m, _ = metrics(kind, sub.iloc[te].reset_index(drop=True), s, seed)
            vals.append(m[INNER_METRIC[kind]])
        v = float(np.mean(vals))
        if v > best_v:
            best, best_v = params, v
    return (best, best_v) if with_score else best


def cv_scores(cls, df, cols, kind, seed, inner=None):
    """Out-of-fold scores for every row (outer 5 grouped folds, inner grid search).
    If `inner` is a list, the (test rows, inner-CV score of the chosen params) of each outer fold are appended to it."""
    scores = np.full(len(df), np.nan)
    chosen, thresholds = [], np.full(len(df), 0.5)
    for tr, te in group_folds(df["group"].to_numpy(), K_OUTER, seed):
        if inner is None:
            params = select(cls, df, cols, kind, tr, seed)
        else:
            params, v = select(cls, df, cols, kind, tr, seed, with_score=True)
            inner.append((te, v))
        chosen.append(params)
        scores[te] = _fit_score(cls, params, seed, df, cols, tr, te)
        thresholds[te] = _threshold(kind, cls, df["label"].to_numpy()[tr])
    return scores, chosen, thresholds


def run_one(task, kind, df, model_name, groups, seed):
    cls = M.BY_NAME[model_name]
    cols = F.columns(df, groups)
    t = time.time()
    scores, chosen, thr = cv_scores(cls, df, cols, kind, seed)
    m, unit = metrics(kind, df, scores, seed, threshold=thr if kind == "binary" else 0.5)
    if kind == "binary":
        y = df["label"].to_numpy()
        pred = (scores >= thr).astype(int)
        m.update(bal_acc=balanced_accuracy_score(y, pred), f1_macro=f1_score(y, pred, average="macro"),
                 acc=float((pred == y).mean()))
        unit = unit.assign(pred=pred, hit=(pred == y).astype(float), score=scores)
    return {"task": task, "model": model_name, "features": fs_name(groups), "seed": seed, **m,
            "params": json.dumps(chosen), "seconds": round(time.time() - t, 2)}, unit.assign(seed=seed)


def late_fusion(task, kind, df, model_name, groups, seed):
    """One model per feature group (each with the context group, so it can tell the candidates apart), combined two
    ways from the same fits: a plain average, and an average weighted by each sub-model's inner-CV quality on the
    training folds of each outer fold (no peeking at the test fold). Returns two result rows."""
    cls = M.BY_NAME[model_name]
    parts = [g for g in groups if g != "C"] or ["C"]
    subs, fold_w = [], []
    for g in parts:
        cols = F.columns(df, ["C", g] if g != "C" else ["C"])
        inner = []
        s, _, _ = cv_scores(cls, df, cols, kind, seed, inner=inner)
        subs.append(pd.Series(s).rank(pct=True).to_numpy())        # put the sub-models on one scale
        w = np.ones(len(df))
        for te, v in inner:
            w[te] = max(v - (0.5 if kind == "binary" else 0.0), 1e-3)
        fold_w.append(w)
    S, W = np.vstack(subs), np.vstack(fold_w)
    rows = []
    for name, scores, weights in (("late (average)", S.mean(0), np.ones(len(parts))),
                                  ("late (weighted)", (S * W).sum(0) / W.sum(0), W.mean(1))):
        m, _ = metrics(kind, df, scores, seed, threshold=0.5)
        rows.append({"task": task, "model": model_name, "fusion": name, "features": fs_name(groups), "seed": seed,
                     **m, "weights": json.dumps(dict(zip(parts, np.round(weights, 3).tolist())))})
    return rows


# ------------------------------------------------------------------------------------------------ statistics
def bootstrap(units, n=2000, seed=0):
    """95 % CI of the mean hit over participants (units: one row per set, already averaged over seeds)."""
    by = units.groupby("group")["hit"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(by), size=(n, len(by)))
    s, c = by["sum"].to_numpy()[idx].sum(1), by["count"].to_numpy()[idx].sum(1)
    v = s / c
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def paired(units_a, units_b, n=2000, seed=0):
    """Paired bootstrap over participants of mean(a) - mean(b). Returns (difference, p one-sided a <= b)."""
    a = units_a.groupby("group")["hit"].agg(["sum", "count"])
    b = units_b.groupby("group")["hit"].agg(["sum", "count"]).reindex(a.index)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    da = a["sum"].to_numpy()[idx].sum(1) / a["count"].to_numpy()[idx].sum(1)
    db = b["sum"].to_numpy()[idx].sum(1) / b["count"].to_numpy()[idx].sum(1)
    diff = a["sum"].sum() / a["count"].sum() - b["sum"].sum() / b["count"].sum()
    return float(diff), float(np.mean(da - db <= 0))


def auc_units(unit_frames):
    """Binary task: per-row seed-averaged score -> AUC bootstrap is done on rows grouped by participant."""
    u = pd.concat(unit_frames).groupby(["set_id", "group", "label"], as_index=False)["score"].mean()
    return u


def auc_ci(u, n=2000, seed=0):
    groups = u["group"].unique()
    rng = np.random.default_rng(seed)
    by = {g: d for g, d in u.groupby("group")}
    vals = []
    for _ in range(n):
        pick = rng.choice(groups, len(groups))
        d = pd.concat([by[g] for g in pick])
        if d["label"].nunique() == 2:
            vals.append(roc_auc_score(d["label"], d["score"]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ------------------------------------------------------------------------------------------------ main
def summarise(rows, kind):
    df = pd.DataFrame(rows)
    keys = [k for k in ("task", "model", "fusion", "features") if k in df]
    mets = ["top1", "mrr", "chance"] if kind == "choice" else ["auc", "bal_acc", "f1_macro", "acc"]
    agg = df.groupby(keys, sort=False)[mets].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def run(out=OUT, seeds=SEEDS, quick=False, n_jobs=-1, log=print):
    out = Path(out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = F.Data()
    tables = {k: v["build"](data) for k, v in F.TASKS.items()}
    for k, df in tables.items():
        df.to_csv(out / "predictions" / f"{k}_features.csv.gz", index=False)
    summary = {"tasks": {}, "seeds": list(seeds), "outer_folds": K_OUTER, "inner_folds": K_INNER}
    for k, df in tables.items():
        summary["tasks"][k] = {"title": F.TASKS[k]["title"], "kind": F.TASKS[k]["kind"], "rows": int(len(df)),
                               "units": int(df["set_id"].nunique()), "participants": int(df["group"].nunique()),
                               "label_rate": round(float(df["label"].mean()), 3)}
    log(f"tables built in {time.time() - t0:.0f}s: " + ", ".join(f"{k} {len(v)} rows" for k, v in tables.items()))

    # ---- main: every model on all groups
    jobs = [(k, F.TASKS[k]["kind"], tables[k], m.name, FULL, s) for k in tables for m in M.ALL for s in seeds]
    res = Parallel(n_jobs=n_jobs)(delayed(run_one)(*j) for j in jobs)
    main_rows = [r for r, _ in res]
    units = {}
    for (r, u) in res:
        units.setdefault((r["task"], r["model"]), []).append(u)
    log(f"main done ({time.time() - t0:.0f}s)")

    main = []
    for k in tables:
        kind = F.TASKS[k]["kind"]
        s = summarise([r for r in main_rows if r["task"] == k], kind)
        pop = None
        if kind == "choice":
            pop = pd.concat(units[(k, "popular")]).groupby(["set_id", "group"], as_index=False)["hit"].mean()
        for i, row in s.iterrows():
            u_all = units[(k, row["model"])]
            if kind == "choice":
                u = pd.concat(u_all).groupby(["set_id", "group"], as_index=False)["hit"].mean()
                lo, hi = bootstrap(u)
                diff, p = paired(u, pop) if row["model"] != "popular" else (0.0, np.nan)
                s.loc[i, ["ci_lo", "ci_hi", "vs_popular", "p_vs_popular"]] = [lo, hi, diff, p]
            else:
                lo, hi = auc_ci(auc_units(u_all))
                s.loc[i, ["ci_lo", "ci_hi"]] = [lo, hi]
        main.append(s)
        best = s[s["model"].isin([m.name for m in M.LEARNED])].sort_values(f"{PRIMARY[kind]}_mean").iloc[-1]["model"]
        summary["tasks"][k]["best_model"] = best
        pd.concat(units[(k, best)]).to_csv(out / "predictions" / f"{k}_{best}_oof.csv.gz", index=False)
        pd.concat(units[(k, "popular")]).to_csv(out / "predictions" / f"{k}_popular_oof.csv.gz", index=False)
    main = pd.concat(main, ignore_index=True)
    main.to_csv(out / "main.csv", index=False)
    pd.DataFrame(main_rows).to_csv(out / "main_by_seed.csv", index=False)

    # ---- ablation: feature groups, with logistic regression and the best model of each task
    abl_jobs = []
    for k in tables:
        sets = ABLATION + (ABLATION_T3_EXTRA if k == "T3" else [])
        if quick:
            sets = [["C"], ["C", "D"], FULL]
        for mname in sorted({"logreg", summary["tasks"][k]["best_model"]}):
            for g in sets:
                for s in seeds:
                    abl_jobs.append((k, F.TASKS[k]["kind"], tables[k], mname, g, s))
    res = Parallel(n_jobs=n_jobs)(delayed(run_one)(*j) for j in abl_jobs)
    abl = pd.concat([summarise([r for r, _ in res if r["task"] == k], F.TASKS[k]["kind"]) for k in tables],
                    ignore_index=True)
    abl.to_csv(out / "ablation.csv", index=False)
    log(f"ablation done ({time.time() - t0:.0f}s)")

    # ---- fusion: early vs late (average / weighted), on context + baseline-corrected emotion + gaze + behaviour
    groups = ["C", "D", "G", "B"]
    fus_jobs, early = [], []
    for k in tables:
        kind = F.TASKS[k]["kind"]
        for mname in sorted({"logreg", summary["tasks"][k]["best_model"]}):
            for s in seeds:
                early.append((k, kind, tables[k], mname, groups, s))
                fus_jobs.append((k, kind, tables[k], mname, groups, s))
    early_res = Parallel(n_jobs=n_jobs)(delayed(run_one)(*j) for j in early)
    late_res = Parallel(n_jobs=n_jobs)(delayed(late_fusion)(*j) for j in fus_jobs)
    fus_rows = [{**r, "fusion": "early"} for r, _ in early_res] + [r for rows in late_res for r in rows]
    fusion = pd.concat([summarise([r for r in fus_rows if r["task"] == k], F.TASKS[k]["kind"]) for k in tables],
                       ignore_index=True)
    fusion.to_csv(out / "fusion.csv", index=False)
    log(f"fusion done ({time.time() - t0:.0f}s)")

    # ---- per query type, confusion, importance
    bt, conf = [], []
    for k in tables:
        kind = F.TASKS[k]["kind"]
        best = summary["tasks"][k]["best_model"]
        for mname in (best, "popular"):
            u = pd.concat(units[(k, mname)])
            g = u.groupby("query_type")["hit"].agg(["mean", "count"]).reset_index()
            bt.append(g.assign(task=k, model=mname))
        u = pd.concat(units[(k, best)])
        u0 = u[u["seed"] == seeds[0]]
        if kind == "choice":
            cm = pd.crosstab(u0["true"], u0["pred"]).reindex(index=F.LOOKS, columns=F.LOOKS, fill_value=0)
        else:
            cm = pd.crosstab(u0["label"], u0["pred"]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        cm.to_csv(out / f"confusion_{k}.csv")
    pd.concat(bt, ignore_index=True).rename(columns={"mean": "accuracy", "count": "n"}).to_csv(
        out / "by_query_type.csv", index=False)
    imp = Parallel(n_jobs=n_jobs)(delayed(importance)(k, F.TASKS[k]["kind"], tables[k],
                                                      summary["tasks"][k]["best_model"], seeds[0]) for k in tables)
    pd.concat(imp, ignore_index=True).to_csv(out / "importance.csv", index=False)
    log(f"breakdowns done ({time.time() - t0:.0f}s)")

    summary["minutes"] = round((time.time() - t0) / 60, 1)
    summary["emotion_bias"] = emotion_bias(data)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    from . import report
    report.tables(out)
    return summary


def importance(task, kind, df, model_name, seed, repeats=5):
    """Held-out permutation importance: drop in the primary metric when one feature is shuffled."""
    cls = M.BY_NAME[model_name]
    cols = F.columns(df, FULL)
    X = df[cols].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    drops = {c: [] for c in cols}
    for tr, te in group_folds(df["group"].to_numpy(), K_OUTER, seed):
        params = select(cls, df, cols, kind, tr, seed)
        m = cls(seed=seed, **params)
        meta = df[["candidate", "query_type"]]
        m.fit(X[tr], df["label"].to_numpy()[tr], meta.iloc[tr])
        test = df.iloc[te].reset_index(drop=True)
        base, _ = metrics(kind, test, m.score(X[te], meta.iloc[te]), seed)
        for j, c in enumerate(cols):
            if c.split(":", 1)[1].startswith(("type=", "cand=", "cur=", "to=")) and "*" in c:
                continue
            vals = []
            for _ in range(repeats):
                Xp = X[te].copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                mm, _ = metrics(kind, test, m.score(Xp, meta.iloc[te]), seed)
                vals.append(base[PRIMARY[kind]] - mm[PRIMARY[kind]])
            drops[c].append(float(np.mean(vals)))
    rows = [{"task": task, "model": model_name, "feature": c, "group": c[0], "drop_mean": np.mean(v), "drop_std": np.std(v)}
            for c, v in drops.items() if v]
    return pd.DataFrame(rows).sort_values("drop_mean", ascending=False)


def emotion_bias(data):
    """How 'negative' resting faces look to the emotion model, and how often the study's trigger rule would fire
    on raw vs baseline-corrected emotion (share of 100 ms reading bins that count as negative)."""
    tl = data.timeline
    rest = tl[(tl["phase"] == "baseline") & tl["has_face"]]
    read = tl[(tl["phase"] == "query") & tl["has_face"]].copy()
    base = data.baseline.reindex(read["participant"]).reset_index(drop=True)
    read = read.reset_index(drop=True)
    neg_raw = (read["valence"] < -0.15) | (read["neg"] > 0.5)
    neg_cor = ((read["valence"] - base["valence"]) < -0.15) | ((read["neg"] - base["neg"]) > 0.5)
    dom = rest[[f"p_{c}" for c in F.EMOTION_CLASSES]].idxmax(axis=1).str[2:].value_counts(normalize=True)
    return {"rest_valence_mean": round(float(rest["valence"].mean()), 3),
            "rest_negative_prob_mean": round(float(rest["neg"].mean()), 3),
            "rest_dominant_class_share": {k: round(float(v), 3) for k, v in dom.items()},
            "reading_negative_share_raw": round(float(neg_raw.mean()), 3),
            "reading_negative_share_baseline_corrected": round(float(neg_cor.mean()), 3)}
