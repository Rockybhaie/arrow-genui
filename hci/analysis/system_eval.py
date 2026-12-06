"""Automated system evaluation of live Arrow (no participants needed).

    python run.py system-eval              -> results/system_eval.json, system_eval_replay.csv, system_eval_calls.csv
    python run.py system-eval --no-llm     # replay only (free)

What it measures, and what it cannot: these tests show whether the live system behaves as designed on real recorded
signals and real model calls. They do NOT measure learning or satisfaction; that needs a user study (Paper 2, Sec.
"User-study protocol").

1. Replay. Every recorded answer of the 56 participants is replayed through the real decision code
   (hci.adapt.QueryAdapter, polled every 0.5 s as the page does), with the recorded manual look changes applied at
   their recorded times:
     collection   the study rule (absolute thresholds, random unseen look). Its switches are matched against the
                  switches that were actually logged, which checks that the replay reproduces the real system.
     live_nowait  the live rule as tuned, without window_after_look
     live         the live rule (relative to the student's own calm face from the first 10 s of the rest step, as
                  the live camera check) with the trained look scorer choosing the look.
   The live rules run hci.agent.policy.LearnedPolicy itself (hold when the current look still scores best,
   10 % exploration), as the live runtime does. Also: which looks it picks, whether the look prefetched when a look appears is the one picked when the
   trigger fires, and how long one decision takes.
2. Generation. New questions (not in the study) go through the live writer: the first look (the scorer's prior
   favourite) and one switched look written with the reason and the first look as reference, exactly as
   hci.agent.arrow does. Per call: provider, seconds, repair retries, validation, cost. Then OpenAI is made to fail
   (invalid key) for a subset, to measure the Gemini fallback.
3. Rendering. Every generated look is rendered in the real Arrow page (phone 390x844 and laptop 1280x720) and checked
   with the overflow test of tools/ui_check.py.
"""

import json
import random
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .. import adapt, config, paths
from .features import NEGATIVE

OUT = Path("results")
POLL = 0.5
CALIB_S = 10.0                 # the live camera check

QUESTIONS = [   # (type, question) - new questions, none of them in the study or the live test
    ("comparison", "What is the difference between TCP and UDP?"),
    ("comparison", "How is supervised learning different from unsupervised learning?"),
    ("comparison", "What is the difference between a stack and a queue?"),
    ("comparison", "How do mitosis and meiosis differ?"),
    ("comparison", "What is the difference between weather and climate?"),
    ("comparison", "How is a compiler different from an interpreter?"),
    ("concept", "What is a hash table and why are lookups fast?"),
    ("concept", "What is opportunity cost in economics?"),
    ("concept", "What does a p-value actually tell you?"),
    ("concept", "What is an API?"),
    ("concept", "What is photosynthesis?"),
    ("concept", "What is inflation and how is it measured?"),
    ("cause-effect", "Why does the moon have phases?"),
    ("cause-effect", "Why do interest rate rises slow down inflation?"),
    ("cause-effect", "Why does overfitting make a model worse on new data?"),
    ("cause-effect", "Why does ice float on water?"),
    ("cause-effect", "Why do antibiotics not work against viruses?"),
    ("cause-effect", "Why does sleep deprivation hurt concentration?"),
    ("plan", "How should I prepare for a technical job interview in two weeks?"),
    ("plan", "How do I start learning SQL from zero?"),
    ("plan", "How should I structure a 3000-word research essay?"),
    ("plan", "How can I build a weekly study timetable for five courses?"),
    ("plan", "How do I set up version control with Git for a group project?"),
    ("plan", "How should I revise for a statistics exam in one week?"),
    ("calculation", "How do I calculate compound interest on a savings account?"),
    ("calculation", "How do I find the mean, median and standard deviation of a small data set?"),
    ("calculation", "How do I convert a binary number to decimal?"),
    ("calculation", "How do I calculate the probability of getting at least one six in four dice rolls?"),
    ("calculation", "How do I work out my GPA from course grades and credit hours?"),
    ("calculation", "How do I calculate the slope of a line through two points?"),
]


# ---------------------------------------------------------------------------------------------------------- replay
def _samples(g):
    cols = ["t_rel", "face", "valence", "arousal", "emotion"] + [f"p_{c}" for c in
                                                                 ["anger", "contempt", "disgust", "fear", "happy",
                                                                  "neutral", "sad", "surprise"]]
    out = []
    for r in g[cols].itertuples(index=False):
        d = dict(zip(cols, r))
        d["t"] = d.pop("t_rel")
        d["face"] = "1" if d["face"] and d["face"] == d["face"] and float(d["face"]) > 0 else "0"
        out.append(d)
    return out


def _baseline(g):
    base = g[g["phase"] == "baseline"]
    if base.empty:
        return None
    t0 = base["t_rel"].iloc[0]
    cal = base[(base["t_rel"] < t0 + CALIB_S) & (base["face"].fillna(0) > 0)]
    if len(cal) < 30:
        return None
    neg = cal[[f"p_{c}" for c in NEGATIVE]].sum(axis=1)
    return {"valence": float(cal["valence"].mean()), "neg": float(neg.mean())}


def replay(dataset="dataset", scorer=None, log=print):
    cfg = config.load()
    acfg = dict(cfg.adaptation)
    looks = list(cfg.looks)
    ds = Path(dataset)
    tl = pd.read_csv(ds / "timeline.csv.gz")
    it = pd.read_csv(ds / "interactions.csv")
    ad = pd.read_csv(ds / "adaptations.csv")
    if scorer is None:
        from ..agent.scorer import T1Scorer
        scorer = T1Scorer()
    from ..agent.policy import LearnedPolicy
    from ..agent.runtime import HOLD_S
    agent_cfg = cfg.study.get("agent") or {}
    rows, events, timing = [], [], {"window_ms": [], "decide_ms": [], "score_ms": []}

    for pid, g in tl.groupby("participant", sort=False):
        g = g.sort_values("t_rel")
        base = _baseline(g)
        samples = _samples(g)
        ts = np.array([s["t"] for s in samples])
        for _, q in it[it["participant"] == pid].iterrows():
            t0, t1 = float(q["t_answer"]), float(q["t_done"])
            if not (np.isfinite(t0) and np.isfinite(t1)) or t1 <= t0:
                continue
            qa = ad[(ad["participant"] == pid) & (ad["query_id"] == q["query_id"]) & (ad["attempt"] == q["attempt"])]
            manual = [(float(r.t), r.to_look) for r in qa[qa["trigger"] == "manual"].itertuples()]
            backs = [(float(r.response_t), r.from_look) for r in qa[(qa["trigger"] == "auto") & (qa["response"] == "back")]
                     .itertuples() if r.response_t == r.response_t]
            logged_auto = [float(t) - t0 for t in qa.loc[qa["trigger"] == "auto", "t"]]
            seed = zlib.crc32(f"{pid}{q['query_id']}{q['attempt']}".encode())
            for rule in ("collection", "live_nowait", "live"):
                live = rule != "collection"
                if live and base is None:
                    continue
                c = {**acfg, "baseline": base if live else None,
                     "window_after_look": bool(acfg.get("window_after_look")) and rule == "live"}
                a = adapt.QueryAdapter(c, looks, q["start_look"], random.Random(seed))
                # exactly the live app's policy (hci.agent.policy.LearnedPolicy: stay if the current look still
                # scores best by `margin`, explore at random with probability `explore`); the live app does not
                # know the question type ("other") and has no reading behaviour at the first decision
                a.extra = {"position": int(q["position"]), "baseline": base or {}, "behaviour": {}}
                pol = LearnedPolicy(c, scorer, agent_cfg.get("margin", 0.05), agent_cfg.get("explore", 0.1),
                                    random.Random(seed + 1)) if live else None
                # recorded manual changes always happen; recorded "Go back" only belongs to the study rule's switches
                pending = sorted(manual + (backs if not live else []))
                a.shown_at = t0
                look_start, target, hold_until = t0, None, -1.0
                switches, holds, explored = [], 0, 0
                t = t0 + POLL                               # the page's first poll after the answer appears
                while t <= t1:
                    while pending and pending[0][0] <= t:
                        tm, to = pending.pop(0)            # a click restarts the cooldown even if the replayed
                        a.switched(to, tm, auto=False)      # look already equals the clicked one
                        look_start, target = tm, None
                    lo, hi = np.searchsorted(ts, t - c["window"] - 0.05), np.searchsorted(ts, t, side="right")
                    win = samples[lo:hi]
                    if live and target is None:            # what ArrowService prefetches when a look appears
                        snap0 = adapt.snapshot([s for s in win if s["t"] >= look_start - c["window"]], c)
                        ranked = pol.rank(snap0, a, "other")
                        target = next((lk for lk in ranked if lk not in a.seen), None)
                    if t < hold_until:
                        t += POLL
                        continue
                    tw = time.perf_counter()
                    if live:
                        d = pol.decide(win, t, a, "other")
                        timing["score_ms" if d.reason != "no trigger" else "decide_ms"].append(
                            1000 * (time.perf_counter() - tw))
                        to = d.to if d.switch else None
                        if not d.switch and d.reason.startswith("model"):
                            holds += 1
                            hold_until = t + HOLD_S
                        explored += bool(d.switch and d.reason.startswith("explore"))
                    else:
                        to, _ = a.should_switch(win, t)
                        timing["window_ms"].append(1000 * (time.perf_counter() - tw))
                    if to is not None:
                        switches.append(t - t0)
                        events.append({"participant": pid, "query_id": q["query_id"], "rule": rule,
                                       "t": round(t - t0, 2), "from": a.current, "to": to, "prefetched": target,
                                       "prefetch_hit": (to == target) if live else None})
                        a.switched(to, t, auto=True)
                        look_start, target = t, None
                    t += POLL
                off = [min((abs(s - la) for s in switches), default=np.inf) for la in logged_auto]
                rows.append({"participant": pid, "query_id": q["query_id"], "attempt": int(q["attempt"]),
                             "query_type": q["query_type"], "rule": rule, "reading_s": round(t1 - t0, 2),
                             "n_auto": len(switches), "first_s": round(switches[0], 2) if switches else None,
                             "n_logged_auto": len(logged_auto), "n_manual": len(manual), "holds": holds,
                             "explored": explored,
                             **({f"matched_{k}s": sum(o <= k for o in off) for k in (1, 3, 5)} if not live else {})})
        log(f"  replayed {pid}")
    df, ev = pd.DataFrame(rows), pd.DataFrame(events)
    summary = {}
    for rule, d in df.groupby("rule"):
        e = ev[ev["rule"] == rule] if len(ev) else ev
        per_min = d["n_auto"].sum() / (d["reading_s"].sum() / 60)
        summary[rule] = {
            "answers": int(len(d)), "participants": int(d["participant"].nunique()),
            "switches": int(d["n_auto"].sum()), "per_answer": float(d["n_auto"].mean()),
            "per_min": float(per_min), "share_any": float((d["n_auto"] > 0).mean()),
            "share_max": float((d["n_auto"] >= acfg["max_auto_per_query"]).mean()),
            "first_s_median": float(d["first_s"].median()) if d["first_s"].notna().any() else None,
            "first_s_q25": float(d["first_s"].quantile(0.25)) if d["first_s"].notna().any() else None,
            # first switch at the first or second poll: before the student can have read anything
            "first_within_1s": float((d["first_s"] <= 1.0).sum() / max(d["first_s"].notna().sum(), 1)),
            "by_type": d.groupby("query_type")["n_auto"].mean().round(3).to_dict(),
            "to_looks": e["to"].value_counts().to_dict() if len(e) else {},
        }
        if rule == "collection":
            logged = int(d["n_logged_auto"].sum())
            summary[rule].update(logged=logged, count_agree=float((d["n_auto"] == d["n_logged_auto"]).mean()),
                                 **{f"match_{k}s": float(d[f"matched_{k}s"].sum() / max(logged, 1)) for k in (1, 3, 5)})
        else:
            summary[rule].update(prefetch_hit=float(e["prefetch_hit"].mean()) if len(e) else None,
                                 holds_per_answer=float(d["holds"].mean()), explored=int(d["explored"].sum()))
    summary["timing_ms"] = {k: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
                            for k, v in timing.items() if v}
    return summary, df, ev


# ------------------------------------------------------------------------------------------------------ generation
class _CountingWriter:
    """Wraps a LookWriter so every model call (first try + repair) is counted per write."""

    def __init__(self, writer):
        self.w, self.calls = writer, 0
        orig = writer._ask

        def ask(system, user):
            self.calls += 1
            return orig(system, user)
        writer._ask = ask

    def write(self, *a, **k):
        self.calls = 0
        t = time.perf_counter()
        res = self.w.write(*a, **k)
        return res, self.calls, time.perf_counter() - t


def generate(writer, questions=QUESTIONS, fallback_n=8, log=print, main=True):
    from ..agent.arrow import ArrowService
    from ..agent.llm import LLMUnavailable, OpenAI, errors
    from ..agent.scorer import T1Scorer

    cfg = config.load()
    looks = list(cfg.looks)
    prior = T1Scorer().prior(looks)
    first = max(prior, key=prior.get)
    others = [lk for lk in sorted(looks, key=lambda lk: -prior[lk]) if lk != first]
    svc = ArrowService.__new__(ArrowService)          # only its reason() text; no runtime needed
    svc.meta = cfg.study["looks"]
    cw = _CountingWriter(writer)
    calls, rendered = [], []

    def one(qi, qtype, q, look, step, reason="", ref=None, provider_note="", w=cw):
        try:
            res, n, secs = w.write(q, look, reason, ref)
            ok = not errors(res.blocks, look)
            row = {"q": qi, "query_type": qtype, "question": q, "step": step, "look": look, "ok": ok,
                   "provider": res.provider, "model": res.model, "seconds": round(secs, 2), "calls": n,
                   "repaired": n > 1, "fallback": bool(res.attempts), "tokens_out": res.tokens_out,
                   "cost_usd": res.cost_usd, "error": "", "run": provider_note or "main"}
            rendered.append({"id": f"{provider_note or 'main'}-{qi}-{step}", "look": look, "blocks": res.blocks})
            return row, res
        except LLMUnavailable as e:
            return {"q": qi, "query_type": qtype, "question": q, "step": step, "look": look, "ok": False,
                    "provider": "", "model": "", "seconds": None, "calls": w.calls, "repaired": w.calls > 1,
                    "fallback": False, "tokens_out": 0, "cost_usd": 0.0, "error": str(e)[:200],
                    "run": provider_note or "main"}, None

    for i, (qtype, q) in enumerate(questions if main else []):
        row, res = one(i, qtype, q, first, "first")
        calls.append(row)
        if res is not None:
            to = others[i % len(others)]
            reason = svc.reason(first, to, "auto", {"dominant": ["sad", "fear", "anger", ""][i % 4]})
            row2, _ = one(i, qtype, q, to, "switch", reason, res.blocks)
            calls.append(row2)
        log(f"  {i + 1:2d}/{len(questions)} {qtype:12s} {row['provider'] or 'FAILED'} {row['seconds']}s")

    if fallback_n:
        from ..agent.llm import LookWriter

        class _Broken(OpenAI):
            def key(self):
                return "sk-invalid-on-purpose"
        fw = LookWriter(cfg.study["looks"], cfg.study.get("llm"), providers=["gemini"])
        fw.providers.insert(0, _Broken(fw.cfg["openai"], fw.cfg["timeout_s"]))
        fcw = _CountingWriter(fw)
        for i, (qtype, q) in enumerate(questions[::max(1, len(questions) // fallback_n)][:fallback_n]):
            row, _ = one(i, qtype, q, first, "first", provider_note="fallback", w=fcw)
            calls.append(row)
            log(f"  fallback {i + 1}/{fallback_n} {row['provider'] or 'FAILED'} {row['seconds']}s")
    return pd.DataFrame(calls), rendered


def render_check(rendered, sizes=("390x844", "1280x720"), port=8791, log=print):
    """Each generated look inside the real Arrow page; returns {id: [problems]}."""
    import subprocess
    import sys
    sys.path.insert(0, str(paths.ROOT / "tools"))
    from playwright.sync_api import sync_playwright
    from ui_check import CHECK_JS, wait_up

    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([sys.executable, "run.py", "arrow", "--sensors", "mock", "--provider", "offline",
                             "--no-browser", "--no-log", "--port", str(port)], cwd=paths.ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    problems = {}
    try:
        if not wait_up(url):
            raise RuntimeError("Arrow did not start for the render check")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="msedge", headless=True)
            for size in sizes:
                w, h = map(int, size.split("x"))
                page = browser.new_page(viewport={"width": w, "height": h}, reduced_motion="reduce")
                errs = []
                page.on("pageerror", lambda e: errs.append(str(e)))
                page.goto(url + "/arrow/")
                page.wait_for_selector("#veil.hidden", state="attached", timeout=15000)
                page.fill("#input", "What is machine learning?")
                page.keyboard.press("Enter")
                page.wait_for_selector(".ar-toolbar:not(.pending)", timeout=30000)
                for r in rendered:
                    page.evaluate("""async ([blocks, look]) => {
                        const { renderLook } = await import('/genui/render.js');
                        const ans = document.querySelector('.ar-turn:last-child .ar-answer');
                        ans.innerHTML = ''; ans.appendChild(renderLook(blocks, look));
                        document.querySelector('#scroll').scrollTo(0, 0);
                    }""", [r["blocks"], r["look"]])
                    page.wait_for_timeout(120)
                    found = page.evaluate(CHECK_JS)
                    unsupported = page.evaluate("document.querySelector('.ar-turn:last-child .ar-answer').innerText"
                                                ".includes('[unsupported block')")
                    if unsupported:
                        found = found + ["unsupported block"]
                    if found:
                        problems[f"{size} {r['id']} {r['look']}"] = found
                if errs:
                    problems[f"{size} js"] = errs[:5]
                page.close()
                log(f"  rendered {len(rendered)} looks at {size}")
            browser.close()
    finally:
        proc.terminate()
    return problems


# ------------------------------------------------------------------------------------------------------------- run
def run(dataset="dataset", out=OUT, llm=True, log=print, fallback_only=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log("Replaying the recorded sessions through the live decision code …")
    rep, df, ev = replay(dataset, log=lambda *_: None)
    df.to_csv(out / "system_eval_replay.csv", index=False)
    ev.to_csv(out / "system_eval_switches.csv", index=False)
    summary = {"replay": rep}
    path = out / "system_eval.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if llm:
        from ..agent.llm import LookWriter
        cfg = config.load()
        writer = LookWriter(cfg.study["looks"], cfg.study.get("llm"))
        writer.providers = [p for p in writer.providers if p.name != "offline"]
        log("Generating looks for new questions with the live writer …")
        if fallback_only:                  # keep the main run, redo only the forced-fallback part
            old_calls = pd.read_csv(out / "system_eval_calls.csv")
            old_looks = json.loads((out / "system_eval_looks.json").read_text(encoding="utf-8"))
            new_calls, new_looks = generate(writer, log=log, main=False)
            calls = pd.concat([old_calls[old_calls["run"] != "fallback"], new_calls], ignore_index=True)
            rendered = [r for r in old_looks if not r["id"].startswith("fallback")] + new_looks
        else:
            calls, rendered = generate(writer, log=log)
        calls.to_csv(out / "system_eval_calls.csv", index=False)
        (out / "system_eval_looks.json").write_text(json.dumps(rendered, ensure_ascii=False), encoding="utf-8")
        summary["generation"] = gen_summary(calls, df)
        log("Rendering every generated look in the Arrow page …")
        probs = render_check(rendered, log=log)
        summary["render"] = {"looks": len(rendered), "sizes": ["390x844", "1280x720"],
                             "with_problems": len({k.split(" ", 1)[1] for k in probs if not k.endswith(" js")}),
                             "problems": probs}
    else:                                   # keep the last generation run; refresh what depends on the replay
        if (out / "system_eval_calls.csv").exists():
            summary["generation"] = gen_summary(pd.read_csv(out / "system_eval_calls.csv"), df)
        if "render" in old:
            summary["render"] = old["render"]
    path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return summary


def gen_summary(calls, replay_df=None):
    main = calls[calls["run"] == "main"]
    fb = calls[calls["run"] == "fallback"]

    def block(d):
        ok = d[d["ok"]]
        return {"calls": int(len(d)), "ok": int(d["ok"].sum()), "ok_rate": float(d["ok"].mean()) if len(d) else None,
                "repaired": int(d["repaired"].sum()), "seconds_median": float(ok["seconds"].median()) if len(ok) else None,
                "seconds_p90": float(ok["seconds"].quantile(0.9)) if len(ok) else None,
                "cost_usd": float(d["cost_usd"].sum()), "cost_per_look": float(ok["cost_usd"].mean()) if len(ok) else None,
                "providers": d["provider"].value_counts().to_dict(), "models": d["model"].value_counts().to_dict()}
    s = {"questions": int(main["q"].nunique()), "main": block(main),
         "first": block(main[main["step"] == "first"]), "switch": block(main[main["step"] == "switch"]),
         "by_look": main.groupby("look")["ok"].mean().round(3).to_dict(),
         "fallback": block(fb), "fallback_used": float(fb["fallback"].mean()) if len(fb) else None}
    if replay_df is not None:
        # prefetch: the switched look starts writing as soon as the first look is shown; it is ready in time when it
        # takes less than the time until the live trigger fires (all pairs of observed write times x fire times)
        fire = replay_df.loc[(replay_df["rule"] == "live") & replay_df["first_s"].notna(), "first_s"].to_numpy()
        gen = main.loc[(main["step"] == "switch") & main["ok"], "seconds"].to_numpy()
        if len(fire) and len(gen):
            s["prefetch_ready"] = float((gen[None, :] < fire[:, None]).mean())
    return s
