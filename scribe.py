"""The online engine: ElevenLabs Scribe v3 hears a clip instead of Fluid Speech Pro, when a caller asks
for engine=elevenlabs and the service has a key (--elevenlabs-key-file). Its text goes out as it
comes (no cleanup: Scribe punctuates itself, and no_verbatim drops fillers and false starts); the
speaker's word list and the caller's prompt go along as keyterms.

POST https://api.elevenlabs.io/v1/speech-to-text (multipart, xi-api-key header), $0.20 an hour of
audio, keyterms 20 % more. At most 100 keyterms go: past 100 every request is billed as 20 s at
least. A failure raises ScribeError; stopped says whether it will keep failing (the key is wrong,
the plan's hours are used up, the request is refused) rather than a blip (a timeout, a 5xx, 429
too many at once), so the caller can switch back to the local engine for good.
"""

from __future__ import annotations

import logging
import re
import time

import httpx

log = logging.getLogger("claudia-listen.scribe")

URL = "https://api.elevenlabs.io/v1/speech-to-text"
SUBSCRIPTION_URL = "https://api.elevenlabs.io/v1/user/subscription"
USAGE_SECONDS = 120   # the account's credits are asked at most this often (ElevenLabs counts ~1 min late)
MODEL = "scribe_v3"
MAX_KEYTERMS = 100
BAD_KEYTERM = re.compile(r"[<>{}\[\]\\]")


class ScribeError(Exception):
    def __init__(self, message: str, stopped: bool):
        super().__init__(message)
        self.stopped = stopped


def keyterms(words: list[str]) -> list[str]:
    """The words Scribe accepts as keyterms (at most 50 characters and 5 words, none of < > { } [ ] \\),
    each once, the first MAX_KEYTERMS of them."""
    seen, out = set(), []
    for w in words:
        w = " ".join(str(w).split())
        if not w or len(w) > 50 or len(w.split()) > 5 or BAD_KEYTERM.search(w) or w.lower() in seen:
            continue
        seen.add(w.lower())
        out.append(w)
    return out[:MAX_KEYTERMS]


def detail_of(r: httpx.Response) -> str:
    """ElevenLabs' own words for a refusal, short."""
    try:
        d = r.json().get("detail")
        if isinstance(d, dict):
            d = " ".join(str(d.get(k)) for k in ("status", "message") if d.get(k))
        elif isinstance(d, list) and d:
            d = d[0].get("msg") if isinstance(d[0], dict) else d[0]
        text = str(d or r.text)
    except ValueError:
        text = r.text
    return " ".join(text.split())[:200]


def usage_of(sub: dict) -> dict:
    """The account's month from ElevenLabs' subscription answer: its plan, the credits used and the
    month's limit, when they renew (ms since 1970)."""
    reset = sub.get("next_character_count_reset_unix")
    return {"tier": sub.get("tier"), "used": int(sub.get("character_count") or 0),
            "limit": int(sub.get("character_limit") or 0),
            "resetsAt": int(reset) * 1000 if reset else None}


class Scribe:
    def __init__(self, key: str, timeout: float = 30.0):
        self.http = httpx.AsyncClient(headers={"xi-api-key": key}, timeout=timeout)
        self.usage_cache: tuple[float, dict] | None = None

    async def usage(self) -> dict:
        """The account's credits this month (usage_of), asked at most every USAGE_SECONDS; the key
        needs ElevenLabs' User read permission. A failure raises ScribeError."""
        now = time.monotonic()
        if self.usage_cache and now - self.usage_cache[0] < USAGE_SECONDS:
            return self.usage_cache[1]
        try:
            r = await self.http.get(SUBSCRIPTION_URL)
        except httpx.HTTPError as exc:
            raise ScribeError(f"ElevenLabs did not answer ({type(exc).__name__})", stopped=False) from exc
        if r.status_code != 200:
            raise ScribeError(f"ElevenLabs answered {r.status_code}: {detail_of(r)}", stopped=False)
        u = usage_of(r.json())
        self.usage_cache = (now, u)
        return u

    async def hear(self, data: bytes, filename: str, words: list[str]) -> str:
        """The text Scribe heard in the clip (data as sent, any format it reads), words as keyterms."""
        form = {"model_id": MODEL, "no_verbatim": "true", "tag_audio_events": "false",
                "timestamps_granularity": "none"}
        if terms := keyterms(words):
            form["keyterms"] = terms   # a list: one keyterms field each
        try:
            r = await self.http.post(URL, data=form, files={"file": (filename or "clip", data)})
        except httpx.HTTPError as exc:
            raise ScribeError(f"ElevenLabs did not answer ({type(exc).__name__})", stopped=False) from exc
        if r.status_code != 200:
            said = detail_of(r)
            # A used-up plan may come as 429 too: quota in its words means it will keep failing.
            stopped = (400 <= r.status_code < 500 and r.status_code not in (408, 429)) or "quota" in said.lower()
            raise ScribeError(f"ElevenLabs answered {r.status_code}: {said}", stopped=stopped)
        try:
            return " ".join(str(r.json().get("text") or "").split())
        except ValueError as exc:
            raise ScribeError("ElevenLabs sent no JSON", stopped=False) from exc
