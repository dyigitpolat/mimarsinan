"""Chat completions through OpenRouter for compilagent's archetype harnesses, with tokens and cost read from the
provider's answer and written to a ledger, and a spending limit checked before every call.

The archetype harnesses accept a ``generate_fn`` (their test seam); this module supplies one. Every outgoing message
is stripped of absolute paths, so nothing about the machine or its user reaches the provider. HTTP 402 (credit
exhausted) stops every call of the process at once.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

from mimarsinan.common.env import OPENROUTER_API_KEY_VAR, openrouter_api_key

URL = "https://openrouter.ai/api/v1/chat/completions"
_PATH = re.compile(r"(?:/[\w.\-]+)+/([\w.\-]+\.py)")
_HOME = re.compile(r"/home/[\w.\-/]+")


class SpendingLimitReached(RuntimeError):
    """The ledger's total reached the limit: no further model call is made."""


class CreditExhausted(RuntimeError):
    """The provider answered HTTP 402: every model call stops."""


def sanitize(text: str) -> str:
    """Absolute paths shortened to their file name (a library path keeps its package part)."""
    def short(match: re.Match) -> str:
        whole = match.group(0)
        for package in ("timm/", "torchvision/", "torch/"):
            if package in whole:
                return package + whole.split(package, 1)[1]
        return match.group(1)

    return _HOME.sub("<path>", _PATH.sub(short, text))


def read_key(env_file: Optional[Path] = None) -> str:
    key = openrouter_api_key()
    if key or env_file is None:
        return key
    for line in Path(env_file).read_text().splitlines():
        if line.startswith(OPENROUTER_API_KEY_VAR + "="):
            return line.split("=", 1)[1].strip().strip("'\"")
    return ""


@dataclass
class Ledger:
    """One JSON line per model call, appended under a file lock (shared by every episode of a run)."""

    path: Path
    limit_usd: float
    context: Dict[str, Any] = field(default_factory=dict)

    def spent(self) -> float:
        if not self.path.exists():
            return 0.0
        total = 0.0
        for line in self.path.read_text().splitlines():
            if line.strip():
                try:
                    total += float(json.loads(line).get("cost_usd") or 0.0)
                except (ValueError, json.JSONDecodeError):
                    continue
        return total

    def append(self, row: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as out:
            fcntl.flock(out, fcntl.LOCK_EX)
            out.write(json.dumps({**self.context, **row}, sort_keys=True) + "\n")
            out.flush()
            fcntl.flock(out, fcntl.LOCK_UN)


@dataclass
class OpenRouterChat:
    """``generate(history=, system=, temperature=, max_tokens=) -> (text, usage)`` with the harnesses' usage keys."""

    model: str
    ledger: Ledger
    key: str
    max_tokens: int = 8000
    timeout_s: float = 300.0
    retries: int = 6
    calls: List[Dict[str, Any]] = field(default_factory=list)
    _stopped: bool = False

    @property
    def provider_model(self) -> str:
        return self.model.split(":", 1)[1] if self.model.startswith("openrouter:") else self.model

    async def generate(self, *, history: Sequence[Tuple[str, str]], system: Optional[str] = None,
                       temperature: float = 0.7, max_tokens: Optional[int] = None) -> Tuple[str, Dict[str, int]]:
        if self._stopped:
            raise CreditExhausted("an earlier call met HTTP 402: no further model calls")
        if self.ledger.spent() >= self.ledger.limit_usd:
            raise SpendingLimitReached(f"spending limit ${self.ledger.limit_usd:.2f} reached")
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": sanitize(system)})
        messages += [{"role": "assistant" if role == "assistant" else "user", "content": sanitize(text)}
                     for role, text in history]
        body = {"model": self.provider_model, "messages": messages, "temperature": float(temperature),
                "max_tokens": int(max_tokens or self.max_tokens), "usage": {"include": True}}
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                   "X-Title": "repair-harness"}
        started = time.time()
        answer: Dict[str, Any] = {}
        last_error = ""
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            for attempt in range(self.retries + 1):
                try:
                    response = await client.post(URL, headers=headers, json=body)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    await asyncio.sleep(min(60.0, 5.0 * 2 ** attempt))
                    continue
                if response.status_code == 402:
                    self._stopped = True
                    self.ledger.append({"time": _now(), "model": self.model, "event": "HTTP 402", "cost_usd": 0.0})
                    raise CreditExhausted("HTTP 402 from the provider: credit exhausted, every model call stops")
                if response.status_code == 429 or response.status_code >= 500:
                    last_error = f"HTTP {response.status_code}"
                    await asyncio.sleep(min(90.0, 5.0 * 2 ** attempt))
                    continue
                if response.status_code != 200:
                    raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
                answer = response.json()
                if answer.get("error"):
                    last_error = str(answer["error"])[:300]
                    await asyncio.sleep(min(60.0, 5.0 * 2 ** attempt))
                    answer = {}
                    continue
                break
        if not answer:
            raise RuntimeError(f"no answer after {self.retries + 1} attempts: {last_error}")
        usage = answer.get("usage") or {}
        choice = (answer.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        if choice.get("finish_reason") == "length" and text.count("```") % 2 == 1:
            # Cut at the token limit inside the code block: close it, so the checker answers with the cut module's
            # own error (a syntax error at its last line) instead of a reply with no module at all.
            text += "\n```\n"
        row = {"time": _now(), "model": self.model, "provider_model": answer.get("model"),
               "generation_id": answer.get("id"), "tokens_in": int(usage.get("prompt_tokens") or 0),
               "tokens_out": int(usage.get("completion_tokens") or 0), "cost_usd": float(usage.get("cost") or 0.0),
               "wall_s": round(time.time() - started, 2), "finish_reason": choice.get("finish_reason")}
        self.calls.append(row)
        self.ledger.append(row)
        return text, {"request_tokens": row["tokens_in"], "response_tokens": row["tokens_out"],
                      "total_tokens": row["tokens_in"] + row["tokens_out"]}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


__all__ = ["CreditExhausted", "Ledger", "OpenRouterChat", "SpendingLimitReached", "read_key", "sanitize"]
