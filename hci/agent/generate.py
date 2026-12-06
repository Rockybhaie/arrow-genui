"""Optional: an LLM writes the looks for a question that has no pre-written versions.

The study content (content/queries/*.yaml) was written once and frozen. On any other page the agent still needs
the same answer in several looks, so it asks an LLM to write them in the block format the renderer draws
(web/genui/render.js). Every block is checked with hci.content.validate_block before it reaches a page; a
look that fails validation is asked for again once, with the errors.

Providers (config/genui.yaml -> agent.generator.provider):
  gemini     Google Gemini REST API (default). Key: GEMINI_API_KEY in the environment or in .env (gitignored).
  anthropic  Claude. `pip install anthropic`; credentials from ANTHROPIC_API_KEY or `ant auth login`.
Without a key the agent still runs; only `data-genui-question` sections are unavailable.
"""

import json
import os
import threading
import time

import httpx

from .. import content, paths
from ..config import ConfigError

BLOCK_GUIDE = """Each look is a JSON array of blocks. Allowed blocks (use only these fields):
- {"type":"heading","text":str}
- {"type":"paragraph","text":str}            (**bold** allowed in any text)
- {"type":"bullets","items":[str,...]}
- {"type":"steps","items":[{"title":str,"text":str},...]}
- {"type":"table","columns":[str,...],"rows":[[str,...],...],"caption":str?}   (every row has len(columns) cells)
- {"type":"chart","kind":"bar","title":str,"categories":[str,...],"values":[number,...],"y_label":str?}
- {"type":"chart","kind":"line"|"scatter","title":str,"series":[{"name":str,"points":[[x,y],...]}],"x_label":str?,"y_label":str?}
- {"type":"callout","tone":"tip"|"note"|"analogy"|"warning","title":str?,"text":str}
- {"type":"example","title":str,"setup":str?,"steps":[str,...],"result":str}
- {"type":"formula","expression":str,"where":[[symbol,meaning],...]?}
- {"type":"cards","items":[{"title":str,"text":str},...]}
- {"type":"diagram","kind":"flow","nodes":[str,...]}                       (2+ nodes)
- {"type":"diagram","kind":"cycle","nodes":[str,...]}                      (3-8 nodes)
- {"type":"diagram","kind":"tree","root":str,"branches":[{"label":str,"leaves":[str,...]},...]}
- {"type":"diagram","kind":"timeline","total":int,"items":[{"label":str,"from":int,"to":int},...]}
Only use numbers in charts that are true or clearly labelled as illustrative."""

SYSTEM = """You write study answers for university students (18-24) in a learning app. The same answer is shown
in different "looks"; a separate system picks the look from the student's facial emotion while they read, so
every look must be complete on its own, correct, and about the same depth (120-220 words of text).

{guide}

Looks to write:
{looks}

Reply with only a JSON object mapping each requested look id to its array of blocks. Start every look with a
heading block. No markdown fences, no commentary."""


class GeneratorUnavailable(Exception):
    pass


def secret(name):
    """An API key from the environment, else from the project's .env file (KEY=value lines; never committed)."""
    if os.environ.get(name):
        return os.environ[name].strip()
    env = paths.ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() == name:
                return v.strip().strip('"').strip("'")
    return None


class Generator:
    def __init__(self, looks_meta, provider="gemini", model="gemini-4-hydrogen", effort="medium"):
        self.looks_meta = looks_meta          # {look_id: {label, hint, ...}} from config/genui.yaml
        self.provider, self.model, self.effort = provider, model, effort
        self._cache = {}
        self._lock = threading.Lock()
        self._client = None

    def _system(self, looks):
        desc = "\n".join(f"- {lk}: {self.looks_meta[lk]['label']} ({self.looks_meta[lk]['hint']})" for lk in looks)
        return SYSTEM.format(guide=BLOCK_GUIDE, looks=desc)

    def _ask(self, system, user):
        if self.provider == "gemini":
            return self._ask_gemini(system, user)
        if self.provider == "anthropic":
            return self._ask_anthropic(system, user)
        raise GeneratorUnavailable(f"unknown generator provider '{self.provider}' (gemini | anthropic)")

    # -- Google Gemini (REST: generativelanguage.googleapis.com) --------------------------------------
    def _ask_gemini(self, system, user):
        key = secret("GEMINI_API_KEY")
        if not key:
            raise GeneratorUnavailable("no Gemini API key: put GEMINI_API_KEY=... in .env or the environment")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"responseMimeType": "application/json", "maxOutputTokens": 16000}}
        for attempt in range(4):                 # 429 / 5xx (e.g. "high demand") are usually brief: back off and retry
            try:
                r = httpx.post(url, json=body, headers={"x-goog-api-key": key}, timeout=180)
            except httpx.HTTPError as e:
                raise GeneratorUnavailable(f"cannot reach the Gemini API ({type(e).__name__})")
            if r.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
                break
            time.sleep(2 * 2 ** attempt)
        if r.status_code != 200:
            try:
                msg = r.json().get("error", {}).get("message", "")
            except ValueError:
                msg = r.text[:200]
            raise GeneratorUnavailable(f"Gemini API error {r.status_code}: {msg}")
        data = r.json()
        if (data.get("promptFeedback") or {}).get("blockReason"):
            raise GeneratorUnavailable("Gemini declined to answer this question")
        cands = data.get("candidates") or []
        if not cands or cands[0].get("finishReason") in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "RECITATION"):
            raise GeneratorUnavailable("Gemini declined to answer this question")
        parts = (cands[0].get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()

    # -- Anthropic Claude ------------------------------------------------------------------------------
    def _ask_anthropic(self, system, user):
        try:
            import anthropic
        except ImportError:
            raise GeneratorUnavailable("pip install anthropic to use the anthropic provider")
        if self._client is None:
            self._client = anthropic.Anthropic()
        try:
            # fallbacks="default": if the request is declined by a safety classifier, the API retries it on
            # a fallback model in the same call instead of returning nothing.
            r = self._client.beta.messages.create(
                model=self.model, max_tokens=16000, system=system,
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                messages=[{"role": "user", "content": user}])
        except anthropic.AuthenticationError:
            raise GeneratorUnavailable("no valid Anthropic credentials (set ANTHROPIC_API_KEY or run `ant auth login`)")
        except anthropic.APIConnectionError:
            raise GeneratorUnavailable("cannot reach the Anthropic API")
        except anthropic.APIStatusError as e:
            raise GeneratorUnavailable(f"Anthropic API error {e.status_code}: {e.message}")
        if r.stop_reason == "refusal":
            raise GeneratorUnavailable("the model declined to answer this question")
        return "".join(b.text for b in r.content if b.type == "text").strip()

    @staticmethod
    def _parse(text):
        if text.startswith("```"):
            text = text.strip("`").split("\n", 1)[1] if "\n" in text else text
        start, end = text.find("{"), text.rfind("}")
        return json.loads(text[start:end + 1])

    @staticmethod
    def _errors(look, blocks):
        if not isinstance(blocks, list) or not blocks:
            return [f"{look}: must be a non-empty array of blocks"]
        errs = []
        for i, b in enumerate(blocks):
            try:
                content.validate_block(b, f"{look} block {i + 1}")
            except ConfigError as e:
                errs.append(str(e))
        return errs

    def generate(self, question, looks, subject="", source_text=""):
        """{look: [blocks]} for every requested look that came out valid."""
        looks = [lk for lk in looks if lk in self.looks_meta]
        key = (question.strip(), subject, source_text[:2000], tuple(looks))
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        system = self._system(looks)
        user = f"Question{f' ({subject})' if subject else ''}: {question.strip()}"
        if source_text:
            user += f"\n\nBase the answer on this page content:\n<content>\n{source_text[:12000]}\n</content>"
        out, errors = {}, {}
        try:
            data = self._parse(self._ask(system, user))
        except (ValueError, json.JSONDecodeError):
            data = {}
        for lk in looks:
            e = self._errors(lk, data.get(lk))
            if e:
                errors[lk] = e
            else:
                out[lk] = data[lk]
        if errors:                                   # one retry for the looks that failed, with the errors
            retry = f"{user}\n\nWrite only these looks: {', '.join(errors)}. Fix these problems:\n" + \
                    "\n".join(f"- {m}" for ms in errors.values() for m in ms[:5])
            try:
                data = self._parse(self._ask(self._system(list(errors)), retry))
            except (ValueError, json.JSONDecodeError):
                data = {}
            for lk in list(errors):
                if not self._errors(lk, data.get(lk)):
                    out[lk] = data[lk]
        if len(out) < 2:
            raise GeneratorUnavailable("the generated answer did not pass validation; try again")
        with self._lock:
            self._cache[key] = out
        return out
