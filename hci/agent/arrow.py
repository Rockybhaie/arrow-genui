"""Arrow, live: ask any question; the answer is written by an LLM (OpenAI, Gemini fallback) one look at a time, and
the webcam + trained policy decide when and how it changes.

    python run.py arrow                      # webcam emotion, trained policy, OpenAI -> Gemini
    python run.py arrow --sensors mock       # simulated face (Ctrl+Shift+F on the page = frown)

Flow for one question
  1. /arrow/ask         first look = the policy's best look before any reading (prior), written by the LLM;
                        the next most likely look is prefetched in the background
  2. /agent/decide      polled by the page; the runtime's trigger (negative face for 4 s, relative to the student's
                        calm baseline) + the policy pick the look; the page then asks /arrow/look for it
  3. /arrow/look        writes that look with the reason injected into the prompt, e.g. "the student looked unsettled
                        for 4 s while reading the paragraphs: re-explain as numbered steps", and the previous look
                        as reference so the facts stay the same
  4. Keep / Go back     /agent/resolve (the student's answer is the feedback logged for retraining)
"""

import threading

from fastapi import Body
from fastapi.responses import JSONResponse

from .llm import LLMUnavailable, LookWriter

FALLBACK_FIRST = "steps"        # the look students named most often as most helpful in the study (78 / 273)


class ArrowService:
    def __init__(self, runtime, writer: LookWriter):
        self.rt, self.writer = runtime, writer
        self.cfg = runtime.cfg
        self.looks = list(self.cfg.looks)
        self.meta = self.cfg.study["looks"]
        self.turns = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def _label(self, look):
        return self.meta.get(look, {}).get("label", look)

    def first_look(self):
        scorer = getattr(self.rt.policy, "scorer", None)
        if scorer is not None and hasattr(scorer, "prior"):
            prior = scorer.prior(self.looks)
            return max(prior, key=prior.get), prior
        return FALLBACK_FIRST, {}

    def _ranking(self, cid):
        r = self.rt.rank(cid)
        scores = r.get("scores") or {}
        return [k for k, _ in sorted(scores.items(), key=lambda kv: -(kv[1] or 0))] if any(scores.values()) else list(scores)

    def reason(self, frm, to, why, emotion=None):
        if why == "manual":
            return f"The student asked to see the answer as '{self._label(to)}' instead of '{self._label(frm)}'."
        e = emotion or {}
        mood = {"anger": "frustrated", "contempt": "unconvinced", "disgust": "put off", "fear": "anxious",
                "sad": "discouraged", "surprise": "surprised"}.get(e.get("dominant", ""), "unsettled or confused")
        return (f"While reading the '{self._label(frm)}' version the student looked {mood} for several seconds, so "
                f"explain it again as '{self._label(to)}' ({self.meta.get(to, {}).get('hint', '')}). Make it clearer "
                f"and easier than before, not longer.")

    def _prefetch_next(self, cid):
        turn = self.turns.get(cid)
        if not turn:
            return
        for look in self._ranking(cid):
            if look not in turn["seen"]:
                self.writer.prefetch(turn["question"], look,
                                     self.reason(turn["current"], look, "auto"), turn["reference"])
                return

    @staticmethod
    def _payload(res):
        return {"provider": res.provider, "model": res.model, "seconds": res.seconds,
                "cost_usd": res.cost_usd, "fallbacks": res.attempts}

    # ------------------------------------------------------------------ API
    def ask(self, question):
        question = " ".join(str(question).split())[:600]
        if not question:
            return JSONResponse({"error": "Type a question first."}, status_code=400)
        start, prior = self.first_look()
        try:
            res = self.writer.write(question, start)
        except LLMUnavailable as e:
            return JSONResponse({"error": str(e)}, status_code=503)
        with self._lock:
            n = len(self.turns) + 1
        reg = self.rt.register(f"Q{n:03d}", "other", self.looks, start, "arrow")
        if not reg.get("ok"):
            return JSONResponse({"error": reg.get("error", "could not start")}, status_code=500)
        cid = reg["cid"]
        with self._lock:
            self.turns[cid] = {"question": question, "seen": [start], "current": start, "reference": res.blocks}
        self._prefetch_next(cid)
        return {"cid": cid, "look": start, "blocks": res.blocks, "prior": prior, **self._payload(res)}

    def look(self, cid, look, why="auto", emotion=None):
        turn = self.turns.get(cid)
        if turn is None or look not in self.looks:
            return JSONResponse({"error": "unknown answer or look"}, status_code=404)
        reason = self.reason(turn["current"], look, why, emotion)
        try:
            res = self.writer.write(turn["question"], look, reason, turn["reference"])
        except LLMUnavailable as e:
            return JSONResponse({"error": str(e)}, status_code=503)
        with self._lock:
            turn["current"] = look
            if look not in turn["seen"]:
                turn["seen"].append(look)
        self._prefetch_next(cid)
        return {"cid": cid, "look": look, "blocks": res.blocks, "reason": reason, **self._payload(res)}

    def back(self, cid, look):
        turn = self.turns.get(cid)
        if turn is not None:
            turn["current"] = look
        return {"ok": True}

    def config(self):
        app = self.cfg.study.get("app", {})
        return {"app": app, "looks": [{"id": k, **v} for k, v in self.meta.items()], "llm": self.writer.status(),
                "policy": self.rt.policy.info(), "sensors": self.rt.sensors_mode,
                "poll_ms": self.rt.adapt_cfg["poll_ms"], "prompt": self.rt.adapt_cfg["prompt"],
                "calibrate_s": int(self.cfg.study.get("arrow", {}).get("calibrate_s", 10))}

    def mount(self, app):
        @app.get("/arrow/config")
        def config():
            return self.config()

        @app.post("/arrow/ask")
        def ask(p: dict = Body(...)):
            return self.ask(p.get("question", ""))

        @app.post("/arrow/look")
        def look(p: dict = Body(...)):
            return self.look(p.get("cid", ""), p.get("look", ""), p.get("why", "auto"), p.get("emotion"))

        @app.post("/arrow/back")
        def back(p: dict = Body(...)):
            return self.back(p.get("cid", ""), p.get("look", ""))
