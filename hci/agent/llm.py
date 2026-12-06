"""Writes answer looks for ANY question, one look at a time: OpenAI first, Gemini if OpenAI fails.

Why one look at a time: the first look appears fast, and when the policy decides to switch, the next look is written
with the reason in the prompt ("the student looked confused for 4 s reading the paragraphs: re-explain as numbered
steps"). The look the policy ranks next is prefetched in the background so a switch is usually instant.

Every look is a list of blocks in the renderer's format (web/genui/render.js) and is checked with
hci.content.validate_block before it reaches the page; an invalid look is asked for once more with the errors.

Keys: OPENAI_API_KEY and GEMINI_API_KEY in .env (gitignored) or the environment. Models come from
config/genui.yaml -> llm; if a configured model does not exist on the account, the first available model from the
preference list is used. Spending is tracked in data/_live/llm_usage.json and stops at llm.budget_usd.
"""

import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .. import content, paths
from ..config import ConfigError
from .generate import BLOCK_GUIDE, secret

USAGE = paths.DATA / "_live" / "llm_usage.json"

DEFAULTS = {
    "order": ["openai", "gemini", "offline"],
    "openai": {"model": "gpt-5-mini", "prefer": ["gpt-5-mini", "gpt-5-nano", "gpt-4.1-mini", "gpt-4o-mini"],
               "price_in": 0.25, "price_out": 2.0, "max_tokens": 6000, "reasoning_effort": "low"},
    "gemini": {"model": "gemini-flash-lite-latest",       # the backup must be fast: ~2 s vs. 30-90 s for Flash
               "prefer": ["gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-2.5-flash"],
               "price_in": 0.30, "price_out": 2.5, "max_tokens": 6000},
    "budget_usd": 2.0,
    "timeout_s": 90,
}

SYSTEM = """You are Arrow, an AI study assistant for university students (18-24). You answer in "looks": the same
answer presented in different ways. Write ONE look now. It must be complete on its own, correct, friendly, and about
120-220 words of text. Never invent statistics: numbers in charts must be true or clearly marked as illustrative.

{guide}

The look to write: {look} = {label} ({hint}).
{style}

Reply with only a JSON object: {{"blocks": [ ...blocks... ]}}. Start with a heading block. No markdown fences."""

STYLE = {
    "text": "Use 3-5 short paragraphs and **bold** key terms. No charts or tables.",
    "visual": "Lead with a diagram or chart (flow, cycle, tree, timeline, bar/line), then 1-2 short paragraphs or a callout.",
    "steps": "Use a steps block with 4-7 numbered steps, each with a short title and one or two sentences.",
    "example": "Use one concrete worked example (example block with setup, steps and result), with real numbers.",
    "summary": "Use a compact table or cards with the key points; at most one short paragraph.",
    "simple": "Plain everyday words, short sentences, and an analogy callout (tone analogy). No jargon.",
}


class LLMUnavailable(Exception):
    pass


@dataclass
class Result:
    blocks: list
    provider: str
    model: str
    seconds: float
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    attempts: list = field(default_factory=list)


def _merge(cfg):
    out = json.loads(json.dumps(DEFAULTS))
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def parse_blocks(text):
    """The blocks from a model reply: {"blocks": [...]}, a bare [...] array, optionally inside ``` fences."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[1] if "\n" in text else text
    obj, arr = text.find("{"), text.find("[")
    if arr >= 0 and (obj < 0 or arr < obj):
        return tidy(json.loads(text[arr:text.rfind("]") + 1]))
    data = json.loads(text[obj:text.rfind("}") + 1])
    return tidy(data.get("blocks", data) if isinstance(data, dict) else data)


_NUM = re.compile(r"^\s*(?:step\s*)?\d+\s*[.):\-–]\s*", re.I)


def tidy(blocks):
    """Drop hand-written numbers ("1. Count the work") from step titles: the renderer numbers steps itself."""
    if not isinstance(blocks, list):
        return blocks
    for b in blocks:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "steps" and isinstance(b.get("items"), list):
            for it in b["items"]:
                if isinstance(it, dict) and isinstance(it.get("title"), str):
                    it["title"] = _NUM.sub("", it["title"]) or it["title"]
        if b.get("type") == "example" and isinstance(b.get("steps"), list):
            b["steps"] = [_NUM.sub("", s) or s if isinstance(s, str) else s for s in b["steps"]]
    return blocks


def errors(blocks, look="look"):
    if not isinstance(blocks, list) or not blocks:
        return [f"{look}: must be a non-empty array of blocks"]
    errs = []
    for i, b in enumerate(blocks):
        try:
            content.validate_block(b, f"block {i + 1}")
        except ConfigError as e:
            errs.append(str(e))
    return errs


class Provider:
    name = ""

    def __init__(self, cfg, timeout):
        self.cfg, self.timeout = cfg, timeout
        self.model = cfg["model"]
        self._resolved = False

    def key(self):
        raise NotImplementedError

    def available(self):
        return bool(self.key())

    def complete(self, system, user):
        """-> (text, tokens_in, tokens_out)"""
        raise NotImplementedError


class OpenAI(Provider):
    name = "openai"
    URL = "https://api.openai.com/v1"

    def key(self):
        return secret("OPENAI_API_KEY")

    def _resolve(self, client, headers):
        if self._resolved:
            return
        self._resolved = True
        try:
            r = client.get(f"{self.URL}/models", headers=headers, timeout=20)
            ids = {m["id"] for m in r.json().get("data", [])} if r.status_code == 200 else set()
        except (httpx.HTTPError, ValueError):
            ids = set()
        if ids and self.model not in ids:
            pick = next((m for m in self.cfg["prefer"] if m in ids), None)
            if pick:
                self.model = pick

    def complete(self, system, user):
        key = self.key()
        if not key:
            raise LLMUnavailable("no OPENAI_API_KEY")
        headers = {"Authorization": f"Bearer {key}"}
        with httpx.Client() as client:
            self._resolve(client, headers)
            body = {"model": self.model, "messages": [{"role": "system", "content": system},
                                                       {"role": "user", "content": user}],
                    "response_format": {"type": "json_object"},
                    "max_completion_tokens": int(self.cfg["max_tokens"])}
            if self.cfg.get("reasoning_effort") and self.model.startswith(("gpt-5", "o")):
                body["reasoning_effort"] = self.cfg["reasoning_effort"]
            for attempt in range(3):
                try:
                    r = client.post(f"{self.URL}/chat/completions", json=body, headers=headers, timeout=self.timeout)
                except httpx.HTTPError as e:
                    raise LLMUnavailable(f"openai unreachable ({type(e).__name__})")
                if r.status_code == 400 and "reasoning_effort" in body and "reasoning" in r.text:
                    body.pop("reasoning_effort")
                    continue
                if r.status_code in (500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
        if r.status_code != 200:                     # 401 bad key, 429 rate limit / no credit, 404 model: fall back
            try:
                msg = r.json().get("error", {}).get("message", "")
            except ValueError:
                msg = r.text[:200]
            raise LLMUnavailable(f"openai error {r.status_code}: {msg[:160]}")
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        if choice.get("finish_reason") == "content_filter":
            raise LLMUnavailable("openai declined this question")
        u = data.get("usage") or {}
        return (choice.get("message") or {}).get("content") or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


class Gemini(Provider):
    name = "gemini"
    URL = "https://generativelanguage.googleapis.com/v1beta"

    def key(self):
        return secret("GEMINI_API_KEY")

    def _resolve(self, client, key):
        if self._resolved:
            return
        self._resolved = True
        try:
            r = client.get(f"{self.URL}/models", headers={"x-goog-api-key": key}, params={"pageSize": 200}, timeout=20)
            ids = {m["name"].split("/", 1)[-1] for m in r.json().get("models", [])
                   if "generateContent" in m.get("supportedGenerationMethods", [])} if r.status_code == 200 else set()
        except (httpx.HTTPError, ValueError):
            ids = set()
        if ids and self.model not in ids:
            pick = next((m for m in self.cfg["prefer"] if m in ids), None)
            if pick:
                self.model = pick

    def complete(self, system, user):
        key = self.key()
        if not key:
            raise LLMUnavailable("no GEMINI_API_KEY")
        with httpx.Client() as client:
            self._resolve(client, key)
            body = {"systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": {"responseMimeType": "application/json",
                                         "maxOutputTokens": int(self.cfg["max_tokens"])}}
            # Google retires models for new accounts while still listing them (404), and on free keys each model has
            # its own quota (429) and load (503): on those, or a timeout, try the next preferred model.
            models = list(dict.fromkeys([self.model] + list(self.cfg.get("prefer", []))))
            r, failures = None, []
            for model in models:
                url = f"{self.URL}/models/{model}:generateContent"
                r = None
                for attempt in range(2):
                    try:
                        r = client.post(url, json=body, headers={"x-goog-api-key": key}, timeout=self.timeout)
                    except httpx.HTTPError as e:
                        failures.append(f"{model}: unreachable ({type(e).__name__})")
                        break
                    if r.status_code in (500, 502, 503, 504) and attempt < 1:
                        time.sleep(2)
                        continue
                    break
                if r is not None and r.status_code not in (404, 429, 500, 502, 503, 504):
                    self.model = model
                    break
                if r is not None:
                    failures.append(f"{model}: {r.status_code}")
                r = None
        if r is None:
            raise LLMUnavailable("gemini unavailable (" + "; ".join(failures)[:200] + ")")
        if r.status_code != 200:
            try:
                msg = r.json().get("error", {}).get("message", "")
            except ValueError:
                msg = r.text[:200]
            raise LLMUnavailable(f"gemini error {r.status_code}: {msg[:160]}")
        data = r.json()
        cands = data.get("candidates") or []
        if (data.get("promptFeedback") or {}).get("blockReason") or not cands or \
                cands[0].get("finishReason") in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "RECITATION"):
            raise LLMUnavailable("gemini declined this question")
        parts = (cands[0].get("content") or {}).get("parts") or []
        u = data.get("usageMetadata") or {}
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return text, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)


class Offline(Provider):
    """Last resort (no key / no internet): the frozen study answer closest to the question, in the requested look.
    Clearly labelled in the app; also used by the tests and for screenshots, so no credit is spent."""
    name = "offline"

    def __init__(self, cfg=None, timeout=0):
        super().__init__({"model": "study answers (offline)", "price_in": 0, "price_out": 0, **(cfg or {})}, timeout)

    def key(self):
        return "offline"

    def complete(self, system, user):
        import re

        import yaml
        look = re.search(r"The look to write: (\w+)", system).group(1)
        question = re.search(r"Student's question: (.*)", user).group(1).lower()
        words = set(re.findall(r"[a-z]{4,}", question))
        best, best_n = None, -1
        for f in sorted((paths.ROOT / "content" / "queries").glob("*.yaml")):
            q = yaml.safe_load(f.read_text(encoding="utf-8"))
            n = len(words & set(re.findall(r"[a-z]{4,}", (q.get("query", "") + " " + q.get("subject", "")).lower())))
            if n > best_n:
                best, best_n = q, n
        blocks = best["looks"].get(look) or next(iter(best["looks"].values()))
        return json.dumps({"blocks": blocks}), 0, 0


PROVIDERS = {"openai": OpenAI, "gemini": Gemini, "offline": Offline}


class Budget:
    def __init__(self, limit, path=USAGE):
        self.limit, self.path = float(limit), Path(path)
        self._lock = threading.Lock()

    def spent(self):
        try:
            return float(json.loads(self.path.read_text(encoding="utf-8")).get("usd", 0.0))
        except (OSError, ValueError):
            return 0.0

    def add(self, usd, provider, tokens_in, tokens_out):
        with self._lock:
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                d = {"usd": 0.0, "calls": 0, "by_provider": {}}
            d["usd"] = round(d["usd"] + usd, 6)
            d["calls"] += 1
            p = d["by_provider"].setdefault(provider, {"usd": 0.0, "in": 0, "out": 0, "calls": 0})
            p["usd"] = round(p["usd"] + usd, 6)
            p["in"] += tokens_in
            p["out"] += tokens_out
            p["calls"] += 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(d, indent=2), encoding="utf-8")

    def check(self):
        if self.spent() >= self.limit:
            raise LLMUnavailable(f"LLM budget reached (${self.limit:.2f}); raise llm.budget_usd in config/genui.yaml")


class LookWriter:
    """Writes, validates, caches and prefetches looks. Thread-safe."""

    def __init__(self, looks_meta, cfg=None, providers=None, budget=None):
        self.looks_meta = looks_meta
        self.cfg = _merge(cfg)
        order = [p for p in (providers or self.cfg["order"]) if p in PROVIDERS]
        self.providers = [PROVIDERS[p](self.cfg.get(p), self.cfg["timeout_s"]) for p in order]
        self.budget = budget or Budget(self.cfg["budget_usd"])
        self._cache, self._inflight = {}, {}
        self._lock = threading.Lock()

    def status(self):
        return {"providers": [{"name": p.name, "model": p.model, "ready": p.available()} for p in self.providers],
                "spent_usd": round(self.budget.spent(), 4), "budget_usd": self.budget.limit}

    def _system(self, look):
        m = self.looks_meta[look]
        return SYSTEM.format(guide=BLOCK_GUIDE, look=look, label=m["label"], hint=m["hint"], style=STYLE.get(look, ""))

    @staticmethod
    def user_prompt(question, look, reason="", reference=None):
        u = f"Student's question: {question.strip()}"
        if reason:
            u += f"\n\nWhy this look now: {reason}"
        if reference:
            u += ("\n\nThe student already saw this version; keep the same facts, but do not repeat its structure:\n"
                  + json.dumps(reference, ensure_ascii=False)[:5000])
        return u

    def _ask(self, system, user):
        tried = []
        for p in self.providers:
            if not p.available():
                tried.append(f"{p.name}: no key")
                continue
            self.budget.check()
            t = time.time()
            try:
                text, tin, tout = p.complete(system, user)
            except LLMUnavailable as e:
                tried.append(f"{p.name}: {e}")
                continue
            cost = (tin * p.cfg["price_in"] + tout * p.cfg["price_out"]) / 1e6
            self.budget.add(cost, p.name, tin, tout)
            return text, Result([], p.name, p.model, round(time.time() - t, 2), tin, tout, round(cost, 6), tried)
        raise LLMUnavailable("no language model available: " + "; ".join(tried))

    def write(self, question, look, reason="", reference=None):
        """One look as validated blocks (cached per question + look)."""
        if look not in self.looks_meta:
            raise LLMUnavailable(f"unknown look {look}")
        key = (question.strip().lower(), look)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            ev = self._inflight.get(key)
            if ev is None:
                ev = self._inflight[key] = threading.Event()
                owner = True
            else:
                owner = False
        if not owner:
            ev.wait(self.cfg["timeout_s"] * 2)
            with self._lock:
                if key in self._cache:
                    return self._cache[key]
            raise LLMUnavailable("the look could not be written")
        try:
            system = self._system(look)
            user = self.user_prompt(question, look, reason, reference)
            text, res = self._ask(system, user)
            try:
                blocks = parse_blocks(text)
            except (ValueError, json.JSONDecodeError):
                blocks = None
            errs = errors(blocks, look)
            if errs:
                retry = user + "\n\nYour last reply was invalid. Fix these problems:\n" + "\n".join(f"- {e}" for e in errs[:6])
                text, res2 = self._ask(system, retry)
                res.tokens_in += res2.tokens_in
                res.tokens_out += res2.tokens_out
                res.cost_usd = round(res.cost_usd + res2.cost_usd, 6)
                res.provider, res.model = res2.provider, res2.model
                try:
                    blocks = parse_blocks(text)
                except (ValueError, json.JSONDecodeError):
                    blocks = None
                if errors(blocks, look):
                    raise LLMUnavailable("the generated look did not pass validation")
            res.blocks = blocks
            with self._lock:
                self._cache[key] = res
            return res
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            ev.set()

    def prefetch(self, question, look, reason="", reference=None):
        key = (question.strip().lower(), look)
        with self._lock:
            if key in self._cache or key in self._inflight:
                return
        threading.Thread(target=self._safe_write, args=(question, look, reason, reference), daemon=True).start()

    def _safe_write(self, *a):
        try:
            self.write(*a)
        except LLMUnavailable:
            pass

    def cached(self, question, look):
        return self._cache.get((question.strip().lower(), look))
