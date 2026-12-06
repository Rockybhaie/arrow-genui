"""Tune the live trigger: absolute thresholds (the study rule) vs thresholds relative to the student's own calm face.

    python run.py tune-trigger          -> results/trigger.csv, results/trigger.json

For every participant, the "camera check" is simulated with the first CALIB_S seconds of the rest phase; the rest of
the rest phase is held out as known-calm time. Each rule is replayed on the 10 Hz timeline with the live settings
(4 s window, >= 75 % negative samples, >= 80 % face) every 0.5 s, and scored on:
  calm_rate    share of held-out calm windows that would fire (false alarms; lower is better)
  read_rate    share of reading windows, away from any look change, that would fire (how often it interrupts)
  manual_hit   share of the 409 moments a student asked for another look themselves where the window just before
               would have fired (the student really wanted a change; higher is better)
The chosen relative rule maximises manual_hit - read_rate with calm_rate <= MAX_CALM.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from .features import NEGATIVE

CALIB_S = 8.0          # live check is 10 s; the 15 s rest leaves >= 5 s held out
WINDOW = 40            # 4 s at 10 Hz
STRIDE = 5             # every 0.5 s (the page polls at 500 ms)
MAX_CALM = 0.05
DV = [-0.05, -0.08, -0.10, -0.12, -0.15, -0.20, -0.25, -0.30]
DP = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def _windows(neg, face, ends, min_fraction, min_face=0.8):
    """Does the rule fire for the 4 s windows ending at sample indices `ends`?"""
    cn, cf = np.concatenate([[0], np.cumsum(neg & face)]), np.concatenate([[0], np.cumsum(face)])
    ends = ends[ends >= WINDOW]
    n, f = cn[ends] - cn[ends - WINDOW], cf[ends] - cf[ends - WINDOW]
    return (f >= min_face * WINDOW) & (n >= min_fraction * np.maximum(f, 1))


def run(dataset="dataset", out="results", log=print):
    adapt = config.load().adaptation
    tl = pd.read_csv(Path(dataset) / "timeline.csv.gz")
    ad = pd.read_csv(Path(dataset) / "adaptations.csv")
    pcols = [f"p_{c}" for c in NEGATIVE]
    people = []
    for pid, g in tl.groupby("participant", sort=False):
        g = g.sort_values("t_rel").reset_index(drop=True)
        face = g["face"].fillna(0).to_numpy() > 0
        v = g["valence"].to_numpy(dtype=float)
        p = g[pcols].sum(axis=1).to_numpy(dtype=float)
        base = (g["phase"] == "baseline").to_numpy()
        tb = g["t_rel"].to_numpy()
        if not base.any():
            continue
        t0 = tb[base][0]
        cal = base & (tb < t0 + CALIB_S) & face
        held = np.where(base & (tb >= t0 + CALIB_S + 4.0))[0]           # windows fully inside held-out calm time
        if cal.sum() < 30 or len(held) < 10:
            continue
        reading = (g["phase"] == "query").to_numpy()
        changes = ad.loc[ad["participant"] == pid, ["t", "trigger"]]
        near = np.zeros(len(g), bool)
        for t in changes["t"]:
            near |= (tb >= t - 10) & (tb <= t + 4)
        read_idx = np.where(reading & ~near)[0]
        manual_idx = np.searchsorted(tb, changes.loc[changes["trigger"] == "manual", "t"].to_numpy()) - 1
        manual_idx = manual_idx[(manual_idx >= WINDOW) & (manual_idx < len(g))]
        people.append(dict(pid=pid, face=face, v=np.nan_to_num(v, nan=0.0), p=np.nan_to_num(p), bv=float(np.nanmean(v[cal])),
                           bp=float(np.nanmean(p[cal])), held=held[::STRIDE], read=read_idx[::STRIDE], manual=manual_idx))
    log(f"  {len(people)} participants with a usable rest phase")

    def score(neg_fn, name, **kw):
        calm, read, hit, nm = [], [], 0, 0
        for P in people:
            neg = neg_fn(P)
            calm.append(_windows(neg, P["face"], P["held"], adapt["min_fraction"]).mean())
            read.append(_windows(neg, P["face"], P["read"], adapt["min_fraction"]).mean())
            hits = _windows(neg, P["face"], P["manual"], adapt["min_fraction"])
            hit, nm = hit + hits.sum(), nm + len(hits)
        return {"rule": name, **kw, "calm_rate": float(np.mean(calm)), "read_rate": float(np.mean(read)),
                "manual_hit": hit / max(nm, 1), "n_manual": nm, "participants": len(people)}

    rows = [score(lambda P: (P["v"] < adapt["valence_below"]) | (P["p"] > adapt["negative_prob_above"]), "absolute",
                  valence_below=adapt["valence_below"], negative_prob_above=adapt["negative_prob_above"])]
    for dv in DV:
        for dp in DP:
            rows.append(score(lambda P, dv=dv, dp=dp: (P["v"] - P["bv"] < dv) | (P["p"] - P["bp"] > dp), "relative",
                              relative_valence_below=dv, relative_negative_above=dp))
    df = pd.DataFrame(rows)
    df["lift"] = df["manual_hit"] - df["read_rate"]
    rel = df[(df["rule"] == "relative") & (df["calm_rate"] <= MAX_CALM)]
    best = (rel if len(rel) else df[df["rule"] == "relative"]).sort_values(["lift", "calm_rate"], ascending=[False, True]).iloc[0]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(out / "trigger.csv", index=False)
    summary = {"absolute": df.iloc[0].to_dict(), "chosen": best.to_dict(), "max_calm": MAX_CALM, "calib_s": CALIB_S}
    (out / "trigger.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return summary
