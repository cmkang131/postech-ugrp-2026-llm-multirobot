"""Counted OpenRouter requests with a persistent dollar reservation budget."""

import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import threading
import time
from decimal import Decimal
import urllib.parse
import uuid
from email.utils import parsedate_to_datetime


class CallLimitError(RuntimeError):
    """A local or shared campaign budget has been exhausted."""


class TransportError(RuntimeError):
    """The request failed; it remains counted and must not be silently retried."""


class ResponseError(ValueError):
    """The gateway or action response did not satisfy the protocol."""


class RateLimitError(TransportError):
    """HTTP 429; counted, unbilled, and retryable within the episode cap."""
    retry_kind = "rate_limit"


class ServerBusyError(TransportError):
    """HTTP 408/5xx/529 from the gateway or its provider: counted, billing unknown (charged at its reservation upper bound), retryable."""
    retry_kind = "http_5xx"


class DuplicateRequestIdError(TransportError):
    """HTTP 400 reporting a duplicate request ID from the gateway or provider: counted, billing unknown (charged at its reservation upper bound), retryable once with a fresh request ID."""
    retry_kind = "duplicate_request_id"


class TransientResponseError(ResponseError):
    """A 200 reply that holds no usable completion (empty content, cut off by the output limit, unreadable body): counted and billed as the gateway reports, retryable a few times."""
    retry_kind = "truncated"


class InfraError(RuntimeError):
    """The LLM service did not deliver after the bounded retries (429, 5xx, timeouts, cut-off or unreadable replies, duplicate request ID, or the key-usage endpoint of the spend guard stayed unreachable).
    The brain records a terminal error in `infra_error`. Budget runs distinguish a model hitting
    its assigned output limit (output_limit) from service failures (rate_limit, http_5xx, network,
    truncated, bad_body, duplicate_request_id, key_usage_unavailable)."""

    def __init__(self, kind, *, http_status=None, attempts=0, waited_s=0.0, gave_up="", detail=None):
        super().__init__("LLM infrastructure error: %s after %d attempts (%.0f s waited)%s" % (kind, attempts, waited_s, ", " + gave_up if gave_up else ""))
        self.kind, self.http_status, self.attempts, self.waited_s, self.gave_up, self.detail = kind, http_status, attempts, waited_s, gave_up, detail


FAILED_ATTEMPT_DECISION = {
    "authority": "worker", "date": "2026-11-21", "basis": "reservation upper bound",
    "reason": "a transient failed attempt whose billing the gateway did not report is charged at its reservation, so the ledger stays resolved and the budget stays bounded",
}

HTTP429_DECISION = {
    "authority": "main", "date": "2026-11-13",
    "reason": "HTTP429 unprocessed request; main confirms no charge",
    "provider_delta_usd": "0.020548816", "known_ledger_usd": "0.0208428128",
}


def validate_http429_reconciliation(entry, settlement):
    """Validate an owner's explicit historical correction, never infer unknown costs."""
    proof = entry.get("http429_evidence", {})
    if (entry.get("event") != "reconcile_http429"
            or entry.get("decision") != HTTP429_DECISION
            or type(entry.get("cost_usd")) not in (int, float)
            or entry["cost_usd"] != 0
            or settlement is None or settlement.get("cost_usd") is not None
            or settlement.get("status") != "transport_error"
            or settlement.get("auth_quota_error") is not True
            or entry.get("original_settlement") != settlement
            or proof != {"attempt_id": entry.get("attempt_id"),
                         "http_status": 429, "status": "transport_error",
                         "event": "finish", "cost_usd": None}):
        raise ValueError("Invalid HTTP429 reconciliation")


HTTP402_ATTEMPT = "cbfe63e0543b44339c84bb6101a6d020"
HTTP402_DECISION = {
    "authority": "user", "date": "2026-11-14", "source": "TASK-ASTRA-8.md",
    "reason": "Explicit zero-cost correction of the historical Task7 HTTP402 attempt",
}


def validate_http402_reconciliation(entry, settlement):
    """Only the Task8-authorized historical failure may be corrected to zero."""
    if (entry.get("event") != "reconcile_http402"
            or entry.get("attempt_id") != HTTP402_ATTEMPT
            or entry.get("decision") != HTTP402_DECISION
            or type(entry.get("cost_usd")) not in (int, float)
            or entry["cost_usd"] != 0
            or settlement is None
            or settlement.get("event") != "settle"
            or settlement.get("attempt_id") != HTTP402_ATTEMPT
            or "cost_usd" not in settlement or settlement["cost_usd"] is not None
            or settlement.get("status") != "transport_error"
            or settlement.get("auth_quota_error") is not True
            or entry.get("original_settlement") != settlement
            or entry.get("http402_evidence") != {
                "attempt_id": HTTP402_ATTEMPT, "http_status": 402,
                "status": "transport_error", "event": "finish", "cost_usd": None}):
        raise ValueError("Invalid HTTP402 reconciliation")


def _money(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def constant(_):
        raise ValueError("non-finite JSON constant")

    def number(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("non-finite JSON number")
        return result

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant,
                      parse_float=number)


def _load_route(model):
    if not isinstance(model, str) or not re.fullmatch(r"[\w.-]+/[\w.:-]+", model):
        raise ValueError("Expected an explicit OpenRouter model ID")
    try:
        key = (Path.home() / ".config/openrouter/api_key").read_text().strip()
        if not key or "\r" in key or "\n" in key:
            raise ValueError()
        return "openrouter.ai", 443, "/api/v1/chat/completions", model, key
    except Exception:
        raise RuntimeError("OpenRouter credential unavailable") from None


# ---- Opt-in local route (2026-11-27): a vLLM server on the same machine (Colab notebook), no OpenRouter. -------------------
# Active only for model ids that start with "local/" (never valid on OpenRouter) and only while UGRP_LOCAL_LLM_BASE names the
# server, e.g. http://127.0.0.1:8000/v1. The OpenRouter code path below is not touched: ids without the prefix behave exactly as before.
# Plain HTTP, no key, no provider block, cost 0, no spend guard, no dollar reservation (max_price 0/0).
LOCAL_PREFIX = "local/"
LOCAL_BASE_ENV = "UGRP_LOCAL_LLM_BASE"
LOCAL_SERVED_ENV = "UGRP_LOCAL_SERVED_MODEL"    # served model name; default is the id after "local/", e.g. qwen3-0.6b
LOCAL_TIMEOUT_ENV = "UGRP_LOCAL_TIMEOUT_S"      # one non-streamed reply may take minutes on a T4 (the OpenRouter timeout is 90 s)
LOCAL_TIMEOUT_DEFAULT_S = 1800.0


def is_local_model(model):
    return isinstance(model, str) and model.startswith(LOCAL_PREFIX)


def _local_route(model):
    """(host, port, path, served_model) of the local server; raises ValueError when it is not configured."""
    base = os.environ.get(LOCAL_BASE_ENV, "").strip()
    if not base:
        raise ValueError("%s needs %s (for example http://127.0.0.1:8000/v1)" % (model, LOCAL_BASE_ENV))
    parts = urllib.parse.urlsplit(base)
    if parts.scheme != "http" or not parts.hostname or parts.username or parts.password:
        raise ValueError("%s must be a plain http://host:port/v1 address" % LOCAL_BASE_ENV)
    served = os.environ.get(LOCAL_SERVED_ENV, "").strip() or model[len(LOCAL_PREFIX):]
    if not re.fullmatch(r"[\w.:/-]+", served):
        raise ValueError("Invalid local served model name")
    return parts.hostname, parts.port or 80, parts.path.rstrip("/") + "/chat/completions", served


def _local_timeout_s():
    try:
        value = float(os.environ.get(LOCAL_TIMEOUT_ENV, LOCAL_TIMEOUT_DEFAULT_S))
    except ValueError:
        raise ValueError("%s must be a number" % LOCAL_TIMEOUT_ENV) from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError("%s must be finite and positive" % LOCAL_TIMEOUT_ENV)
    return value


def _local_reply_parts(message, thinking):
    """(reasoning, content, note) of a vLLM chat message.

    vLLM with --reasoning-parser qwen3 returns the thinking in message.reasoning_content (older versions) or message.reasoning
    (newer ones) and the answer in message.content. Parser versions differ on edge cases, so normalise here: a think block left
    inside content is split off by hand, and a reply cut inside an unclosed think block counts as reasoning with an empty answer
    (never as an answer). With thinking off, an answer the parser put into the reasoning field is taken back as the answer.
    Returns None when content is neither text nor null.
    """
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        return None
    content = content or ""
    reasoning = ""
    for name in ("reasoning_content", "reasoning"):
        if isinstance(message.get(name), str) and message[name]:
            reasoning = message[name]
            break
    note = None
    if not reasoning and ("<think>" in content or "</think>" in content):
        head, closed, tail = content.rpartition("</think>")
        if closed:
            reasoning, content = head.replace("<think>", "", 1), tail
        else:
            reasoning, content = content.partition("<think>")[2], ""
        note = "think_tags_split_by_client"
    elif thinking is False and reasoning and not content.strip():
        reasoning, content, note = "", reasoning, "reasoning_field_taken_as_answer"
    if reasoning and content:
        content = content.lstrip("\n")
    return reasoning, content, note


# ---- Opt-in NVIDIA NIM route (2026-11-27): NVIDIA's hosted OpenAI-compatible API, free credits, cost 0 in our accounting. ------------
# Active only for model ids that start with "nim/" (never valid on OpenRouter): "nim/nvidia/nemotron-3.5-bolt-e4b" is sent as
# model "nvidia/nemotron-3.5-bolt-e4b" to https://integrate.api.nvidia.com/v1/chat/completions with the key from
# ~/.config/nvidia/api_key. The key is read from the file at every request, never kept on the client, never logged or stored.
# Same body and records as the local route (chat_template_kwargs enable_thinking, no provider block, no spend guard, cost 0).
# The free tier limits requests per minute, so every request first takes a slot from a limiter shared by all processes that use
# the same rate directory (see NimRateLimiter). The OpenRouter code path is not touched.
NIM_PREFIX = "nim/"
NIM_HOST, NIM_PORT, NIM_PATH = "integrate.api.nvidia.com", 443, "/v1/chat/completions"
NIM_RPM_ENV = "UGRP_NIM_RPM"                 # requests per minute, all processes together
NIM_RPM_DEFAULT = 35
NIM_RATE_DIR_ENV = "UGRP_NIM_RATE_DIR"       # default: <ugrp-nim>/.nim-rate, next to the brain/ directory
NIM_RATE_ROOT_ENV = "UGRP_NIM_RATE_ROOT"
NIM_RATE_TAGS = {
    "nim/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning": "nano",
    "nim/nvidia/nemotron-3-ultra-550b-a55b": "ultra",
    "nim/nvidia/nemotron-3.5-bolt-e4b": "bolt",
    "nim/nvidia/nemotron-3.5-lightning-30b-a3b": "light",
    "nim/nvidia/nemotron-3.5-super-vl-120b-a12b": "super",
}
NIM_TIMEOUT_ENV = "UGRP_NIM_TIMEOUT_S"       # one non-streamed reasoning reply may take minutes (the OpenRouter timeout is 90 s)
NIM_TIMEOUT_DEFAULT_S = 900.0
NIM_MAX_BACKOFF_S = 120.0                    # exponential base, before ±25% jitter
NIM_COOLDOWN_S = 10.0                        # everybody pauses this long after a 429 that carried no Retry-After
NIM_RATE_HEADER_WORDS = ("limit", "remaining", "reset", "retry", "quota", "nvcf", "request-id", "reqid", "ratelimit")


def is_nim_model(model):
    return isinstance(model, str) and model.startswith(NIM_PREFIX)


GAI_PREFIX = "gai/"
GAI_HOST = "generativelanguage.googleapis.com"
GAI_RPM_ENV = "UGRP_GAI_RPM"


def is_gai_model(model):
    return isinstance(model, str) and model.startswith(GAI_PREFIX)


def _gai_route(model):
    served = model.removeprefix(GAI_PREFIX)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", served):
        raise ValueError("Invalid Google AI Studio model id")
    return GAI_HOST, 443, f"/v1beta/models/{served}:generateContent", served


class GAIMessagePrompt(str):
    """Keep original turns alongside the text used by the runner's byte budget."""

    def __new__(cls, text, messages):
        prompt = super().__new__(cls, text)
        prompt.messages = messages
        return prompt


def _gai_payload(prompt, max_tokens, temperature, thinking):
    messages = prompt.messages if isinstance(prompt, GAIMessagePrompt) else [{"role": "user", "content": prompt}]
    contents, system_parts = [], []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Google AI Studio expects text messages")
        role = message.get("role")
        part = {"text": message["content"]}
        if role == "system":
            system_parts.append(part)
        elif role in ("user", "assistant", "model"):
            contents.append({"role": "user" if role == "user" else "model", "parts": [part]})
        else:
            raise ValueError("Unsupported Google AI Studio message role")
    if not contents:
        raise ValueError("Google AI Studio needs a conversation turn")
    payload = {"contents": contents, "generationConfig": {
        "maxOutputTokens": max_tokens, "temperature": temperature,
        "thinkingConfig": {"includeThoughts": thinking}}}
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}
    return payload


def _gai_retry_after(headers, body):
    """Honor the longest valid Retry-After or google.rpc.RetryInfo duration."""
    header = _nim_retry_after(headers)
    delays = [header] if header is not None and math.isfinite(header) else []
    try:
        details = json.loads(body)["error"]["details"]
    except (KeyError, TypeError, ValueError, RecursionError):
        details = None
    if not isinstance(details, list):
        return max(delays, default=None)
    for item in details:
        if isinstance(item, dict) and item.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
            delay = item.get("retryDelay")
            if isinstance(delay, str) and re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,9})?s", delay):
                delays.append(float(delay[:-1]))
    return max(delays, default=None)


def _gai_choice(data, record, key):
    """Account native usage and normalize one candidate to the client message fields."""
    usage = data.get("usageMetadata") or {}
    for target, field in (("input_tokens", "promptTokenCount"), ("candidate_tokens", "candidatesTokenCount"),
                          ("reasoning_tokens", "thoughtsTokenCount"), ("cached_tokens", "cachedContentTokenCount")):
        value = usage.get(field)
        if type(value) is int and value >= 0:
            record[target] = value
    # Google counts candidate text and thoughts separately. Our completion total includes both.
    candidate_tokens, thought_tokens = record.get("candidate_tokens"), record["reasoning_tokens"]
    total, prompt = usage.get("totalTokenCount"), record["input_tokens"]
    if candidate_tokens is not None and thought_tokens is not None:
        record["output_tokens"] = candidate_tokens + thought_tokens
    elif type(total) is int and prompt is not None and total >= prompt:
        record["output_tokens"] = total - prompt
        if candidate_tokens is not None and total - prompt >= candidate_tokens:
            record["reasoning_tokens"] = total - prompt - candidate_tokens
    elif candidate_tokens is not None:
        record["output_tokens"] = candidate_tokens

    candidates = data.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 1:
        raise ResponseError("Expected one Google AI Studio candidate")
    candidate = candidates[0]
    native = candidate.get("finishReason")
    if isinstance(native, str):
        record["native_finish_reason"] = native.replace(key, "[REDACTED]")
    reason = record.get("native_finish_reason")
    finish = {"STOP": "stop", "MAX_TOKENS": "length"}.get(reason, reason)
    answer, thoughts = [], []
    for part in (candidate.get("content") or {}).get("parts", []):
        if "functionCall" in part:
            raise ResponseError("Tool calls are not permitted")
        if "text" in part:
            if not isinstance(part["text"], str):
                raise ResponseError("Expected text in Google AI Studio reply part")
            (thoughts if part.get("thought") is True else answer).append(part["text"])
    if thoughts and candidate_tokens is not None and record["reasoning_tokens"] is None:
        # A visible-candidate count alone cannot measure a completion with thoughts.
        record["output_tokens"] = None
    return {"finish_reason": finish, "message": {"content": "".join(answer), "reasoning_content": "".join(thoughts)}}


def _nim_retryable_status(status):
    return status in (408, 429) or 500 <= status < 600


def _nim_route(model):
    served = model[len(NIM_PREFIX):]
    if not re.fullmatch(r"[\w.-]+/[\w.:-]+|[\w.:-]+", served):
        raise ValueError("Invalid NIM model id")
    return NIM_HOST, NIM_PORT, NIM_PATH, served


def _request_key(relative_path, provider):
    """Read a key for this exchange without putting its value in an exception."""
    try:
        key = (Path.home() / relative_path).read_text().strip()
        if not key or any(c in key for c in "\r\n \t"):
            raise ValueError()
        return key
    except Exception:
        raise RuntimeError(f"{provider} credential unavailable") from None


def _nim_key():
    return _request_key(".config/nvidia/api_key", "NVIDIA")


def _gai_key():
    return _request_key(".config/google-ai-studio/api_key", "Google AI Studio")


def _nim_timeout_s():
    try:
        value = float(os.environ.get(NIM_TIMEOUT_ENV, NIM_TIMEOUT_DEFAULT_S))
    except ValueError:
        raise ValueError("%s must be a number" % NIM_TIMEOUT_ENV) from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError("%s must be finite and positive" % NIM_TIMEOUT_ENV)
    return value


def _nim_rpm(env=NIM_RPM_ENV, default=NIM_RPM_DEFAULT):
    try:
        value = float(os.environ.get(env, default))
    except ValueError:
        raise ValueError("%s must be a number" % env) from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError("%s must be finite and positive" % env)
    return value


def nim_rate_settings(model):
    """Return the shared limiter directory and RPM for a requested hosted model."""
    root = os.environ.get(NIM_RATE_ROOT_ENV)
    if is_gai_model(model):
        tag = _gai_route(model)[3]
        root = Path(root) if root else Path(__file__).resolve().parents[2] / "ugrp-nim"
        return root / f".gai-rate-{tag}", _nim_rpm(GAI_RPM_ENV, 10)
    if not root:
        directory = os.environ.get(NIM_RATE_DIR_ENV) or Path(__file__).resolve().parent.parent / ".nim-rate"
        return Path(directory), _nim_rpm()

    tag = NIM_RATE_TAGS.get(model)
    if tag is None:
        served = model.removeprefix(NIM_PREFIX).lower()
        tag = re.sub(r"[^a-z0-9]+", "_", served).strip("_") or "unknown"
    rpm_env = f"{NIM_RPM_ENV}_{tag.upper()}"
    return Path(root) / f".nim-rate-{tag}", _nim_rpm(rpm_env if rpm_env in os.environ else NIM_RPM_ENV)


def _nim_rate_headers(response, key):
    """Rate-limit related reply headers (names lower-cased, values cut to 200 chars, the key replaced): kept on every reply, 200 too."""
    out = {}
    for name, value in response.getheaders():
        name = name.lower()
        if "cookie" in name or "authorization" in name or not any(word in name for word in NIM_RATE_HEADER_WORDS):
            continue
        out[name] = str(value).replace(key, "[REDACTED]")[:200]
    return out


def _nim_retry_after(headers):
    """Seconds from `Retry-After` only. x-ratelimit-reset is not read: its unit is not known (relative seconds read as an epoch give 0)."""
    value = headers.get("retry-after")
    return None if value is None else parse_retry_after({"retry-after": value})


class NimRateLimiter:
    """Requests per minute shared by every process that uses the same directory (flock on <dir>/state.json).

    Evenly spaced slots, no burst: under the lock a caller takes slot = max(now, next_free) and sets next_free = slot + 60/rpm, then
    sleeps (outside the lock) until its slot. Any two requests of all processes together are at least 60/rpm seconds apart, so a
    minute holds rpm requests (rpm + 1 only when a minute is counted with both end points). After a 429 `penalize` pushes
    next_free out, so every process backs off. events.jsonl keeps one line per request (time, status, rate-limit headers).
    """

    def __init__(self, directory, rpm, *, clock=time.time, sleep=time.sleep):
        if not math.isfinite(rpm) or rpm <= 0:
            raise ValueError("rpm must be finite and positive")
        self.directory, self.interval, self.clock, self.sleep = Path(directory), 60.0 / rpm, clock, sleep
        self.directory.mkdir(parents=True, exist_ok=True)         # OSError at construction when the directory cannot be used
        self.state_path, self.events_path = self.directory / "state.json", self.directory / "events.jsonl"
        self.state_path.touch()

    def _update(self, change):
        with self.state_path.open("r+", encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                next_free = float(json.loads(stream.read() or "{}").get("next_free", 0.0))
            except (ValueError, AttributeError):
                next_free = 0.0                                    # a damaged file only forgets the schedule
            result, next_free = change(self.clock(), next_free)
            stream.seek(0)
            stream.truncate()
            stream.write(json.dumps({"next_free": next_free}))
            stream.flush()
            os.fsync(stream.fileno())
            return result

    def acquire(self):
        """Block until this caller's slot; returns the seconds waited."""
        def take(now, next_free):
            slot = max(now, next_free)
            return slot - now, slot + self.interval
        wait = self._update(take)
        if wait > 0:
            self.sleep(wait)
        return wait

    def penalize(self, seconds):
        """A 429 came back: no slot of any process before now + seconds."""
        self._update(lambda now, next_free: (None, max(next_free, now + seconds)))

    def note(self, event):
        with self.events_path.open("a", encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(json.dumps(dict(event, t=round(self.clock(), 3), pid=os.getpid()), ensure_ascii=True, allow_nan=False) + "\n")
            stream.flush()


def key_usage():
    host, port, _, _, key = _load_route("z-ai/glm-5.3-flash")
    connection = http.client.HTTPSConnection(host, port, timeout=30)      # was 60 s: the guard retries up to 6 times, so one slow try must not eat the request's budget
    try:
        connection.request("GET", "/api/v1/key", headers={"Authorization": "Bearer " + key})
        response = connection.getresponse()
        if response.status != 200:
            raise TransportError("Key usage unavailable: HTTP " + str(response.status))
        data = _strict_json(response.read(65536).decode())["data"]
        return {"usage": float(data["usage"]), "measured_at": time.time()}
    finally:
        connection.close()


# ---- Hard spending guards (coordinator, 2026-11-13, at the user's request). ----------------------
# They sit below every caller: no runner, campaign script or argument can raise them.
#   * HARD_EPISODE_CALLS: paid calls one client instance (one episode) may make. An episode that
#     never finished made 906 calls before this existed.
#   * HARD_CAMPAIGN_USD: ceiling for any single campaign ledger.
#   * the guard file: total dollars this project may spend from the moment the file was written,
#     checked against the provider's own key usage when a client is created. Raising any of these
#     is a decision for the user, not for a worker.
HARD_EPISODE_CALLS = 1200  # was 600; 2026-11-27 00:06 KST user "상한만 늘려보자" (ceilings scaled with robot count, 12 robots -> 1200)
HARD_CAMPAIGN_USD = 1.5
GUARD_FILE = Path.home() / ".config/openrouter/l0_spend_guard.json"
_REAL_HTTPS = http.client.HTTPSConnection

# ---- Per-model request profile (second-model work, 2026-11-15). ---------------------------------------
# The default model (z-ai/glm-5.3-flash) keeps its exact request body: no entry here, so ceilings 0.1/0.2 USD per
# million tokens and reasoning {"effort": "low"} apply as before. A listed model differs only where it must:
#   * reasoning: False -> the request carries no "reasoning" key (the model has no reasoning parameter; with
#     require_parameters=true OpenRouter would find no provider for a request that names one);
#   * max_price: provider price ceilings in USD per million tokens, also the unit prices of the dollar reservation.
# Provider listing checked 2026-11-15 (OpenRouter /models/<id>/endpoints): qwen/qwen3-235b-a22b-2507 is offered at
# 0.072-0.20 USD/M in and 0.44-0.825 USD/M out, none of the six endpoints lists "reasoning" among supported parameters.
MODEL_PROFILES = {
    "qwen/qwen3-235b-a22b-2507": {"reasoning": False, "max_price": {"prompt": 0.25, "completion": 0.9}},
}
DEFAULT_MAX_PRICE = {"prompt": 0.1, "completion": 0.2}

# ---- Retry policy of one logical call (Neon/pilot-1 finding 2026-11-21: 429 four times in a row, 5 + 15 + 30 s, stopped a robot silently). -------------------------
# Wall-clock waits only: the simulator advances in its own loop (run_team_carry clock = MuJoCo time) and does nothing while a planner request is open, so waiting changes no result.
# RETRY_STATUS: statuses that are retried. 429 is unbilled (HTTP429_DECISION); for the others the billing of the failed attempt is unknown, so it is charged at its
# reservation (an upper bound) and the campaign ledger stays resolved. Every attempt is reserved, counted (call_count, the per-instance and campaign caps) and logged.
RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504, 529})
RETRY_BASE_S = 5.0            # backoff 5, 10, 20, 40, 60, 60 ... s (x 0.75-1.25 jitter)
RETRY_MAX_BACKOFF_S = 60.0
RETRY_AFTER_CAP_S = 300.0     # a longer Retry-After is clipped (and by the remaining budget)
RETRY_TOTAL_S = 600.0         # most cumulative wait of one logical call (the brain's per-request deadline shortens it: the executor reads a planner reply for 600 s at most)
# At minimum jitter, 17 backoff waits cover 600 s. Three short retries and the final attempt still fit.
RETRY_MAX_ATTEMPTS = 24
LEGACY_RETRY_MAX_ATTEMPTS = 14
RESPONSE_RETRIES = 2          # cut-off / empty / unreadable 200 replies: two more tries (billed), a short jitter wait
RESPONSE_KINDS = ("truncated", "bad_body")
DUPLICATE_REQUEST_ID_RETRIES = 1      # HTTP 400 "duplicate request ID" (provider-side collision, e.g. Relace): one retry with a fresh X-Request-Id
DUPLICATE_REQUEST_ID_RE = re.compile(r"duplicate\s+request[\s_-]*id", re.I)


def check_spend_guard():
    """Fail closed: no guard file, an unreadable file or an unreachable usage endpoint blocks paid calls."""
    if http.client.HTTPSConnection is not _REAL_HTTPS:
        # The network class has been replaced (offline tests): no real request can leave, so no money can.
        return {"skipped": "transport is mocked"}
    try:
        if _load_route("z-ai/glm-5.3-flash")[0] != "openrouter.ai":
            # Tests point the route at a local stand-in server: nothing is billed.
            return {"skipped": "route is not the paid provider"}
    except Exception:
        pass
    try:
        guard = json.loads(GUARD_FILE.read_text())
        baseline, limit = float(guard["baseline_usage_usd"]), float(guard["limit_usd"])
        if not math.isfinite(baseline) or not math.isfinite(limit) or limit <= 0:
            raise ValueError("Invalid spend guard")
        limit = min(limit, 100.0)  # was 2.0; raised to 10.0 on 2026-11-17, to 20.0 on 2026-11-24, to 25.0 and 28.0 on 2026-11-26; 2026-11-26 21:40 KST user "상한 걍 없이 해" -> 100 as backstop only
    except Exception:
        raise CallLimitError("Spend guard file missing or unreadable; paid calls blocked") from None
    usage = None
    for retry in range(6):          # was 3 tries 2 s apart; the key endpoint can be rate limited or slow too: 2, 4, 8, 16, 30 s (+ jitter), about a minute in all
        try:
            usage = key_usage()["usage"]
            break
        except Exception:  # noqa: BLE001
            if retry < 5:
                time.sleep(min(2.0 * 2 ** retry, 30.0) * random.uniform(0.75, 1.25))
    if usage is None:
        # not a budget limit: the guard could not be read. Paid calls stay blocked (fail closed), and the brain marks the run as an infrastructure error
        raise InfraError("key_usage_unavailable", attempts=6, waited_s=60.0, gave_up="key usage endpoint unreachable")
    spent = usage - baseline
    if spent >= limit:
        raise CallLimitError("Project spend guard reached: %.4f of %.2f USD" % (spent, limit))
    return {"spent_usd": spent, "limit_usd": limit}


def parse_retry_after(headers, now=None):
    """Seconds to wait that the gateway asked for, or None: `Retry-After` (seconds or an HTTP date) first, else `X-RateLimit-Reset` (epoch milliseconds, as OpenRouter sends it).
    headers: {lower-case name: value}. Never negative; the caller clips it."""
    now = time.time() if now is None else now
    value = headers.get("retry-after")
    if value is not None:
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                return max(0.0, parsedate_to_datetime(value).timestamp() - now)
            except (TypeError, ValueError):
                pass
    reset = headers.get("x-ratelimit-reset")
    if reset is not None:
        try:
            when = float(reset)
            return max(0.0, (when / 1000.0 if when > 1e11 else when) - now)
        except ValueError:
            pass
    return None


def _safe_headers(response):
    """The reply headers worth keeping with a failed attempt (retry-after, rate-limit and edge/request ids), lower-cased, cut to 200 chars; never a cookie or credential."""
    out = {}
    for name, value in response.getheaders():
        name = name.lower()
        if any(word in name for word in ("cookie", "authorization", "token", "key")):
            continue
        out[name] = str(value)[:200]
    return out


def _error_detail(body, key):
    """What an error reply says about WHO refused: {code, message, provider_name, raw} cut to 300 chars, the credential replaced; {} when the body is not the usual JSON."""
    try:
        data = json.loads(body.decode("utf-8", "replace"))
        error = data.get("error") if isinstance(data, dict) else None
        if not isinstance(error, dict):
            return {"body_prefix": body[:200].decode("utf-8", "replace").replace(key, "[REDACTED]")}
        meta = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
        pick = lambda v: None if v is None else str(v).replace(key, "[REDACTED]")[:300]
        return {"code": error.get("code") if type(error.get("code")) in (int, str) else None, "message": pick(error.get("message")),
                "provider_name": pick(meta.get("provider_name")), "raw": pick(meta.get("raw"))}
    except Exception:  # noqa: BLE001
        return {}


def _is_duplicate_request_id(status, raw_body, detail):
    """True when HTTP 400 reports a duplicate request ID in the raw error body or parsed error metadata."""
    if status != 400:
        return False
    parts = [raw_body.decode("utf-8", "replace")] if isinstance(raw_body, (bytes, bytearray)) else []
    if isinstance(detail, dict):
        parts.extend(v for v in detail.values() if isinstance(v, str))
    return any(DUPLICATE_REQUEST_ID_RE.search(part) for part in parts)


class RealLLM:
    """Counted HTTP attempts, with bounded retries of transient failures (429, 5xx, timeouts, cut-off replies) and no implicit fallback.

    All processes in a campaign must use the same campaign_log_path (the default
    is campaign-calls.jsonl beside log_path). Its append-only, flock-protected
    reservation ledger counts attempts, including crashes and failures. Unknown
    costs and unfinished reservations block further paid calls, not cache hits.
    records contains one mutable record per call (including cache hits).
    For nim/ and gai/ models, UGRP_NIM_RETRY_FOREVER=1 retries transient transport failures
    inside one metered attempt with no retry count or cumulative wait limit.
    Set UGRP_V8_RETRY_WINDOW=1 before construction to keep exponential backoff
    when the gateway supplies a short Retry-After and use the full retry budget.
    """

    def __init__(self, max_calls, log_path, model="z-ai/glm-5.3-flash", *, timeout_s=90.0,
                 campaign_log_path=None, max_output_tokens=384, reasoning=None,
                 budget_usd=1.5, max_input_tokens=71024, campaign_max_calls=None,
                 cache_dir=None, temperature=0.0, retry_total_s=RETRY_TOTAL_S,
                 truncation_attempts=None):
        for name, value in (("max_calls", max_calls), ("campaign_max_calls", campaign_max_calls)):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(name + " must be None or a nonnegative integer")
        if max_calls is not None and campaign_max_calls is not None and max_calls > campaign_max_calls:
            raise ValueError("max_calls must be within the campaign cap")
        for name, value in (("max_output_tokens", max_output_tokens),
                            ("max_input_tokens", max_input_tokens)):
            if type(value) is not int or value <= 0:
                raise ValueError(name + " must be a positive integer")
        if truncation_attempts is not None and (type(truncation_attempts) is not int or truncation_attempts < 1):
            raise ValueError("truncation_attempts must be a positive integer")
        for name, value in (("budget_usd", budget_usd), ("temperature", temperature)):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(name + " must be finite and nonnegative")
        if temperature > 2:
            raise ValueError("temperature must be at most 2")
        profile = MODEL_PROFILES.get(model, {})
        if profile.get("reasoning") is False:
            if reasoning is not None:
                raise ValueError("%s has no reasoning parameter" % model)
            reasoning = None
        else:
            reasoning = {"effort": "low"} if reasoning is None else dict(reasoning)
        if reasoning is not None and (set(reasoning) - {"effort", "enabled", "exclude", "max_tokens"}
                or ("effort" in reasoning and reasoning["effort"] not in
                    ("none", "minimal", "low", "medium", "high", "xhigh", "max"))
                or any(type(reasoning[k]) is not bool for k in ("enabled", "exclude") if k in reasoning)
                or ("max_tokens" in reasoning and (type(reasoning["max_tokens"]) is not int
                    or reasoning["max_tokens"] <= 0 or "effort" in reasoning))):
            raise ValueError("Invalid reasoning configuration")
        if model == "z-ai/glm-5.3-flash" and (
                reasoning.get("enabled") is False or "max_tokens" in reasoning
                or reasoning.get("effort", "low") not in ("low", "high", "max")):
            raise ValueError("GLM 5.3 Flash requires reasoning; supported efforts: low, high, max")
        if not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if not isinstance(retry_total_s, (int, float)) or not math.isfinite(retry_total_s) or retry_total_s < 0:
            raise ValueError("retry_total_s must be finite and nonnegative")
        self.max_calls = HARD_EPISODE_CALLS if max_calls is None else min(max_calls, HARD_EPISODE_CALLS)
        self.spend_guard = None  # checked once, right before the first paid request
        self.log_path = Path(log_path)
        self.campaign_log_path = (Path(campaign_log_path) if campaign_log_path is not None
                                  else self.log_path.parent / "campaign-calls.jsonl")
        if self.log_path.resolve() == self.campaign_log_path.resolve():
            raise ValueError("Call log and campaign ledger must be distinct")
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.truncation_attempts = truncation_attempts
        self.max_input_tokens = max_input_tokens
        self.reasoning = reasoning
        self.max_price = dict(profile.get("max_price", DEFAULT_MAX_PRICE))
        self.budget_usd = min(budget_usd, HARD_CAMPAIGN_USD)
        self.campaign_max_calls = campaign_max_calls
        self.temperature = float(temperature)
        self.cache_dir = (Path(cache_dir) if cache_dir is not None else
                          self.campaign_log_path.parent / "llm-cache-v3")
        self.timeout_s = float(timeout_s)
        self.retry_total_s = float(retry_total_s)
        self._retry_window = os.environ.get("UGRP_V8_RETRY_WINDOW") == "1"
        self.deadline = None                  # time.monotonic() value by which the caller needs its answer (brain_server sets it per request): retries stop in time to finish before it
        self._sleep, self._clock, self._rng = time.sleep, time.monotonic, random.Random()      # replaced in tests
        self.records = []
        self._lock = threading.Lock()
        self._route = None
        self.local = is_local_model(model)
        if self.local:
            self._local = _local_route(model)       # ValueError at once when UGRP_LOCAL_LLM_BASE is not set
            self.max_price = {"prompt": 0, "completion": 0}
            self.spend_guard = {"skipped": "local route"}
            self.timeout_s = _local_timeout_s()
        self._nim_retry_forever = (self.nim or self.gai) and os.environ.get("UGRP_NIM_RETRY_FOREVER") == "1"
        if self.nim or self.gai:
            self._local = _gai_route(model) if self.gai else _nim_route(model)
            self.max_price = {"prompt": 0, "completion": 0}
            self.spend_guard = {"skipped": "gai route" if self.gai else "nim route"}
            self.timeout_s = _nim_timeout_s()
            rate_dir, rpm = nim_rate_settings(model)
            self._nim_limiter = NimRateLimiter(rate_dir, rpm, sleep=lambda seconds: self._sleep(seconds))

    @property
    def nim(self):
        return is_nim_model(self.model)

    @property
    def gai(self):
        return is_gai_model(self.model)

    @property
    def call_count(self):
        return sum(not record.get("cache_hit", False) for record in self.records)

    @property
    def cache_hits(self):
        return sum(record.get("cache_hit", False) for record in self.records)

    def _append(self, record):
        with self.log_path.open("a", encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _ledger(self, attempt_id, *, reserve_usd=None, settlement=None, reconciliation=None):
        with self.campaign_log_path.open("a+", encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0)
            attempts = {}
            settlements = {}
            reconciled = set()
            streak = 0
            halted = False
            budget = Decimal(str(self.budget_usd))
            cap = self.campaign_max_calls
            for line in stream:
                # A damaged ledger fails closed rather than resetting the budget.
                entry = _strict_json(line)
                if not isinstance(entry, dict) or not isinstance(entry.get("attempt_id"), str):
                    raise ValueError("Invalid campaign ledger")
                ident = entry["attempt_id"]
                event = entry.get("event", "legacy")
                if event in ("reserve", "legacy"):
                    if ident in attempts:
                        raise ValueError("Duplicate campaign reservation")
                    amount = entry.get("reserve_usd")
                    if amount is not None and not _money(amount):
                        raise ValueError("Invalid campaign reservation amount")
                    attempts[ident] = {"reserve": amount, "cost": None, "settled": False}
                    if event == "reserve":
                        prior_cap = entry.get("campaign_max_calls")
                        if (not _money(entry.get("budget_usd"))
                                or "campaign_max_calls" not in entry
                                or (prior_cap is not None and
                                    (type(prior_cap) is not int or prior_cap < 0))):
                            raise ValueError("Invalid campaign limits")
                        budget = min(budget, Decimal(str(entry["budget_usd"])))
                        if prior_cap is not None:
                            cap = prior_cap if cap is None else min(cap, prior_cap)
                elif event == "settle":
                    if ident not in attempts or attempts[ident]["settled"]:
                        raise ValueError("Invalid campaign settlement")
                    cost = entry.get("cost_usd")
                    if cost is not None and not _money(cost):
                        raise ValueError("Invalid campaign cost")
                    attempts[ident].update(cost=cost, settled=True)
                    settlements[ident] = entry
                    if type(entry.get("auth_quota_error")) is not bool:
                        raise ValueError("Invalid campaign error flag")
                    streak = streak + 1 if entry["auth_quota_error"] else 0
                    halted = halted or streak >= 2
                elif event in ("reconcile_http429", "reconcile_http402"):
                    if ident in reconciled:
                        raise ValueError("Duplicate HTTP reconciliation")
                    validator = (validate_http402_reconciliation if event == "reconcile_http402"
                                 else validate_http429_reconciliation)
                    validator(entry, settlements.get(ident))
                    reconciled.add(ident)
                    attempts[ident]["cost"] = 0
                else:
                    raise ValueError("Unknown campaign ledger event")
            # Recompute historical auth streaks after explicit corrections.
            streak = 0
            halted = False
            for ident, prior in settlements.items():
                streak = streak + 1 if prior["auth_quota_error"] and ident not in reconciled else 0
                halted = halted or streak >= 2
            if reconciliation is not None:
                if attempt_id in reconciled:
                    raise ValueError("Duplicate HTTP reconciliation")
                entry = dict(reconciliation, attempt_id=attempt_id)
                validator = (validate_http402_reconciliation
                             if entry.get("event") == "reconcile_http402"
                             else validate_http429_reconciliation)
                validator(entry, settlements.get(attempt_id))
            elif settlement is not None:
                if attempt_id not in attempts or attempts[attempt_id]["settled"]:
                    raise ValueError("Invalid settlement target")
                entry = dict(settlement, event="settle", attempt_id=attempt_id,
                             settled_at=time.time())
            else:
                if not _money(reserve_usd):
                    raise ValueError("Invalid reservation")
                if cap is not None and len(attempts) >= cap:
                    raise CallLimitError("Campaign attempt cap reached")
                if halted:
                    raise CallLimitError("Campaign halted after two authentication/quota errors")
                # Do not guess costs for old ledgers, crashes, or missing usage.
                # Serial admission also prevents concurrent calls bypassing the stop rule.
                if any(a["cost"] is None for a in attempts.values()):
                    raise CallLimitError("Campaign cost unresolved; reconcile before further paid calls")
                spent = sum((Decimal(str(a["cost"])) for a in attempts.values()), Decimal(0))
                if spent + Decimal(str(reserve_usd)) > budget or spent >= budget:
                    raise CallLimitError("Campaign dollar budget exhausted")
                if attempt_id in attempts:
                    raise ValueError("Duplicate campaign reservation")
                entry = {"event": "reserve", "attempt_id": attempt_id,
                         "reserved_at": time.time(), "reserve_usd": reserve_usd,
                         "budget_usd": float(budget), "campaign_max_calls": cap}
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            return len(attempts) + (settlement is None and reconciliation is None)

    def reconcile_http429(self, finish_record, original_settlement):
        """Owner-only explicit append; no automatic migration of real ledgers."""
        proof = {k: finish_record.get(k) for k in
                 ("attempt_id", "http_status", "status", "event", "cost_usd")}
        return self._ledger(finish_record["attempt_id"], reconciliation={
            "event": "reconcile_http429",
            "cost_usd": 0, "decision": dict(HTTP429_DECISION),
            "original_settlement": original_settlement, "http429_evidence": proof,
            "reconciled_at": time.time()})

    def reconcile_http402(self, finish_record, original_settlement):
        """Explicit Task8 correction only; never infer zero cost for new HTTP402s."""
        proof = {k: finish_record[k] for k in
                 ("attempt_id", "http_status", "status", "event", "cost_usd")
                 if k in finish_record}
        return self._ledger(finish_record.get("attempt_id"), reconciliation={
            "event": "reconcile_http402",
            "cost_usd": 0, "decision": dict(HTTP402_DECISION),
            "original_settlement": original_settlement, "http402_evidence": proof,
            "reconciled_at": time.time()})

    def _reserve(self, attempt_id, reserve_usd=0):
        return self._ledger(attempt_id, reserve_usd=reserve_usd)

    def _settle(self, record):
        return self._ledger(record["attempt_id"], settlement={
            "cost_usd": record["cost_usd"],
            "auth_quota_error": record.get("http_status") in (401, 402, 403),
            "status": record["status"],
        })

    def _retry_wait(self, error, retry):
        """Choose the delay for zero-based retry `retry`, before budget and deadline clipping."""
        asked = getattr(error, "retry_after_s", None)
        short_retry = error.retry_kind in RESPONSE_KINDS or error.retry_kind == "duplicate_request_id"
        retry_after = 0.0
        if asked is not None:
            retry_after = min(max(asked, 1.0), RETRY_AFTER_CAP_S)
            if not self._retry_window or short_retry:
                return retry_after + self._rng.uniform(0.0, 0.25 * max(asked, 4.0))
        if short_retry:
            return self._rng.uniform(1.0, 3.0)
        backoff = min(RETRY_BASE_S * 2 ** retry, RETRY_MAX_BACKOFF_S) * self._rng.uniform(0.75, 1.25)
        return max(retry_after, backoff)

    def call(self, prompt, *, response_format=..., budget_record=None):
        """In a budget run, add logical-call usage to the caller's record, including on failure."""
        logical_call_id = uuid.uuid4().hex
        if self.truncation_attempts is None:
            return self._call_with_retries(prompt, response_format, logical_call_id)

        caller = {k: budget_record[k] for k in ("robot", "role", "time")} if budget_record is not None else {}
        first = len(self.records)
        failure = None
        try:
            return self._call_with_retries(prompt, response_format, logical_call_id, caller)
        except Exception as error:
            failure = getattr(error, "kind", type(error).__name__)
            if isinstance(error, InfraError):
                error.caller = caller
            raise
        finally:
            attempts = [r for r in self.records[first:] if r["logical_call_id"] == logical_call_id and not r["cache_hit"]]
            truncated = sum(r["cut_off"] for r in attempts)
            usage = dict(caller, logical_call_id=logical_call_id, max_output_tokens=self.max_output_tokens,
                         truncation_attempts=self.truncation_attempts, attempts=len(attempts),
                         truncated_attempts=truncated, cut_off=bool(truncated), failure=failure)
            for name, key in (("completion_tokens", "output_tokens"), ("reasoning_tokens", "reasoning_tokens")):
                usage[name] = sum(r[key] for r in attempts) if all(r[key] is not None for r in attempts) else None
            if budget_record is not None:
                budget_record.update(usage)
            self._append(dict(usage, event="call_summary"))

    def _call_with_retries(self, prompt, response_format, logical_call_id, caller=None):
        """Retry transient failures (RETRY_STATUS, HTTP 400 duplicate request ID once, timeouts, connection errors, cut-off or unreadable replies) with Retry-After / exponential backoff and jitter, within a cumulative wait of
        retry_total_s and the caller's deadline; every attempt carries a fresh request ID, is reserved, counted against the per-instance and campaign caps and logged (event "retry"). When the retries are used up it
        raises InfraError (the service did not deliver; the brain marks the run), never a silent RateLimitError. Other failures raise at once, as before."""
        max_attempts = RETRY_MAX_ATTEMPTS if self._retry_window else LEGACY_RETRY_MAX_ATTEMPTS
        if self.truncation_attempts is not None:
            max_attempts = min(max_attempts, self.truncation_attempts)
        all_cut_off = self.truncation_attempts is not None
        waited, attempts, response_retries, dup_id_retries, kinds = 0.0, 0, 0, 0, []
        while True:
            attempts += 1
            try:
                info = (dict(caller, attempt=attempts, max_output_tokens=self.max_output_tokens, cut_off=False)
                        if caller is not None else None)
                record = self._call_once(prompt, response_format=response_format, logical_call_id=logical_call_id, attempt_info=info)
                if attempts > 1:
                    record["retries"], record["retry_kinds"], record["retry_wait_s"] = attempts - 1, list(kinds), round(waited, 3)
                return record
            except Exception as error:  # noqa: BLE001
                kind = getattr(error, "retry_kind", None)
                if kind is None:
                    raise
                kinds.append(kind)
                http_status = getattr(error, "http_status", None)
                give_up = ""
                cut_off = getattr(error, "cut_off", False)
                all_cut_off = all_cut_off and cut_off
                if self.max_calls is not None and self.call_count >= self.max_calls and not (all_cut_off and attempts >= max_attempts):
                    raise CallLimitError("Per-instance call cap reached") from None
                wait = self._retry_wait(error, attempts - 1)
                if attempts >= max_attempts:
                    give_up = "attempt limit %d" % max_attempts
                elif kind in RESPONSE_KINDS and not cut_off and response_retries >= RESPONSE_RETRIES:
                    give_up = "%d retries of an unusable reply" % RESPONSE_RETRIES
                elif kind == "duplicate_request_id" and dup_id_retries >= DUPLICATE_REQUEST_ID_RETRIES:
                    give_up = "%d retry of duplicate request id" % DUPLICATE_REQUEST_ID_RETRIES
                else:
                    room, why = self.retry_total_s - waited, "wait budget %.0f s used" % self.retry_total_s
                    if self.deadline is not None:
                        left = self.deadline - self._clock() - self.timeout_s - 2.0           # the next attempt may run for timeout_s; the caller's reply is due at the deadline
                        if left < room:
                            room, why = left, "request deadline"
                    if room <= 0:
                        give_up = why
                    else:
                        wait = min(wait, room)
                if give_up:
                    raise InfraError("output_limit" if all_cut_off else kind, http_status=http_status, attempts=attempts,
                                     waited_s=waited, gave_up=give_up, detail=getattr(error, "detail", None)) from None
                response_retries += kind in RESPONSE_KINDS
                dup_id_retries += kind == "duplicate_request_id"
                self._append({"event": "retry", "logical_call_id": logical_call_id, "attempt": attempts, "kind": kind, "http_status": http_status, "wait_s": round(wait, 3),
                              "retry_after_s": getattr(error, "retry_after_s", None), "waited_s": round(waited, 3), "at": time.time()})
                self._sleep(wait)
                waited += wait

    def _call_once(self, prompt, *, response_format=..., logical_call_id=None, attempt_info=None):
        """Return raw_output; default to JSON, or omit response_format for None."""
        if self.gai and isinstance(prompt, list):
            prompt = GAIMessagePrompt(json.dumps(prompt, ensure_ascii=False, allow_nan=False), prompt)
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if getattr(self, "local", False) or self.nim or self.gai:
            return self._call_once_local(prompt, response_format, logical_call_id, attempt_info)
        with self._lock:
            if self._route is None:
                self._route = _load_route(self.model)
            host, port, path, model_id, key = self._route
            if key in prompt:
                raise ValueError("Prompt contains a configured credential; not logged or sent")
            attempt_uuid = uuid.uuid4()
            attempt_id = attempt_uuid.hex
            request_id = str(attempt_uuid)
            input_bound = len(prompt.encode("utf-8")) + 1024
            if input_bound > self.max_input_tokens:
                raise ValueError("Conservative input token cap exceeded")
            payload = {"model": model_id,
                       "messages": [{"role": "user", "content": prompt}],
                       "temperature": self.temperature, "stream": False,
                       "max_tokens": self.max_output_tokens, "reasoning": self.reasoning,
                       "provider": {"max_price": self.max_price,
                                    "require_parameters": True, "allow_fallbacks": False}}
            if self.reasoning is None:
                del payload["reasoning"]
            if response_format is not None:
                payload["response_format"] = ({"type": "json_object"}
                                              if response_format is ... else response_format)
            encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False)
            if key in encoded:
                raise ValueError("Request settings contain a configured credential")
            cache_key = hashlib.sha256(("l0-response-v3:" + encoded).encode()).hexdigest()
            cache_path = self.cache_dir / (cache_key + ".json")
            if self.temperature == 0 and cache_path.exists():
                cached = _strict_json(cache_path.read_text(encoding="utf-8"))
                if (not isinstance(cached, dict) or cached.get("cache_key") != cache_key
                        or cached.get("status") != "ok" or not isinstance(cached.get("raw_output"), str)
                        or set(cached) != {"cache_key", "raw_output", "actual_model",
                            "requested_model", "provider", "status", "temperature",
                            "max_tokens", "reasoning", "source_usage"}
                        or not isinstance(cached.get("source_usage"), dict)
                        or not _money(cached["source_usage"].get("cost_usd"))
                        or key in json.dumps(cached)):
                    raise ResponseError("Invalid cached response")
                record = dict(cached, attempt_id=attempt_id, logical_call_id=logical_call_id,
                              call_index=self.call_count,
                              cache_hit=True, paid_call=False, cost_usd=0.0,
                              started_at=time.time(), elapsed_s=0.0, raw_prompt=prompt,
                              input_tokens=0, output_tokens=0, reasoning_tokens=0,
                              cached_tokens=0, cache_write_tokens=0,
                              input_chars=len(prompt), output_chars=len(cached["raw_output"]),
                              output_redacted=False)
                if attempt_info is not None:
                    record.update(attempt_info)
                self.records.append(record)
                self._append(dict(record, event="cache_hit"))
                return record
            if self.max_calls is not None and self.call_count >= self.max_calls:
                raise CallLimitError("Per-instance call cap reached")
            # Bytes upper-bound text tokens; add framing margin. Price ceilings
            # are enforced in provider routing, including reasoning output.
            if self.spend_guard is None:
                self.spend_guard = check_spend_guard()
            reserve_usd = float((Decimal(input_bound) * Decimal(str(self.max_price["prompt"])) +
                                 Decimal(self.max_output_tokens) * Decimal(str(self.max_price["completion"]))) / Decimal(1000000))
            campaign_count = self._reserve(attempt_id, reserve_usd)
            record = {
                "logical_call_id": logical_call_id,
                "attempt_id": attempt_id, "request_id": request_id, "call_index": self.call_count + 1,
                "campaign_index": campaign_count, "started_at": time.time(),
                "requested_model": model_id, "actual_model": None,
                "temperature": self.temperature, "raw_prompt": prompt, "raw_output": None,
                "input_chars": len(prompt), "output_chars": 0,
                "input_tokens": None, "output_tokens": None,
                "elapsed_s": None, "status": "started", "output_redacted": False,
                "provider": None, "cost_usd": None, "max_tokens": self.max_output_tokens,
                "reasoning": None if self.reasoning is None else dict(self.reasoning),
                "reasoning_tokens": None,
                "cached_tokens": None, "cache_write_tokens": None,
                "input_tokens_upper_bound": input_bound, "reserve_usd": reserve_usd,
                "cache_hit": False, "paid_call": True, "cache_key": cache_key,
            }
            if attempt_info is not None:
                record.update(attempt_info)
            self.records.append(record)
            # Both the campaign reservation and prompt are durable before any socket.
            self._append(dict(record, event="start"))
            started = time.monotonic()
            connection = None
            failure = None
            try:
                timeout = self.timeout_s if self.deadline is None else max(5.0, min(self.timeout_s, self.deadline - self._clock() - 2.0))     # the last attempt ends before the caller's deadline
                connection = http.client.HTTPSConnection(host, port, timeout=timeout)
                connection.request("POST", path, body=encoded.encode("utf-8"),
                                   headers={"Content-Type": "application/json",
                                            "Authorization": "Bearer " + key,
                                            "X-Request-Id": request_id})
                response = connection.getresponse()
                if response.status != 200:
                    record["http_status"] = response.status
                    headers = _safe_headers(response)
                    record["response_headers"] = headers
                    raw_err = b""
                    try:
                        raw_err = response.read(4096)
                        record["error_detail"] = _error_detail(raw_err, key)       # who refused: the gateway's own error object, credential replaced, cut short
                    except Exception:  # noqa: BLE001
                        record["error_detail"] = {}
                    retry_after = parse_retry_after(headers)
                    if response.status == 429:
                        record["cost_usd"] = 0
                        record["cost_decision"] = dict(HTTP429_DECISION)
                        failed = RateLimitError("HTTP429")
                        failed.retry_after_s, failed.http_status, failed.detail = retry_after, 429, record["error_detail"]
                        raise failed
                    if response.status in RETRY_STATUS:
                        record["cost_usd"] = reserve_usd
                        record["cost_decision"] = dict(FAILED_ATTEMPT_DECISION)
                        failed = ServerBusyError("Gateway returned a retryable status")
                        failed.retry_after_s, failed.http_status, failed.detail = retry_after, response.status, record["error_detail"]
                        raise failed
                    if _is_duplicate_request_id(response.status, raw_err, record["error_detail"]):
                        record["cost_usd"] = reserve_usd
                        record["cost_decision"] = dict(FAILED_ATTEMPT_DECISION)
                        failed = DuplicateRequestIdError("Gateway returned HTTP 400 duplicate request ID")
                        failed.retry_after_s, failed.http_status, failed.detail = retry_after, 400, record["error_detail"]
                        raise failed
                    raise TransportError("Gateway returned non-200 status")
                # Bounded response size; never follow redirects or use proxy env vars.
                body = response.read(4 * 1024 * 1024 + 1)
                if len(body) > 4 * 1024 * 1024:
                    raise ResponseError("Gateway response exceeds size limit")
                try:
                    data = _strict_json(body.decode("utf-8"))
                except ValueError as exc:                 # an unreadable body (cut off, HTML, a stray constant): the gateway reported no usage, so its billing is unknown
                    record["cost_usd"] = reserve_usd
                    record["cost_decision"] = dict(FAILED_ATTEMPT_DECISION)
                    unreadable = TransientResponseError("Unreadable gateway body")
                    unreadable.retry_kind = "bad_body"
                    raise unreadable from exc
                # Account even for billed truncation, tool calls, or invalid actions.
                usage = data.get("usage") or {}
                if _money(usage.get("cost")):
                    record["cost_usd"] = usage["cost"]
                for target, source, details in (
                        ("input_tokens", "prompt_tokens", usage),
                        ("output_tokens", "completion_tokens", usage),
                        ("reasoning_tokens", "reasoning_tokens", usage.get("completion_tokens_details") or {}),
                        ("cached_tokens", "cached_tokens", usage.get("prompt_tokens_details") or {}),
                        ("cache_write_tokens", "cache_write_tokens", usage.get("prompt_tokens_details") or {})):
                    value = details.get(source)
                    if type(value) is int and value >= 0:
                        record[target] = value
                choices = data["choices"]
                if not isinstance(choices, list) or len(choices) != 1:
                    raise ResponseError("Expected one completion")
                choice = choices[0]
                if attempt_info is not None:
                    reason = choice.get("finish_reason") or choice.get("native_finish_reason")
                    record["cut_off"] = reason in ("length", "max_tokens", "max_output_tokens", "MAX_TOKENS")
                message = (choice.get("message") or {}) if record.get("cut_off") else choice["message"]
                output = message.get("content")
                if not isinstance(output, str):
                    raise TransientResponseError("Expected text completion")
                record["output_chars"] = len(output)
                record["output_redacted"] = key in output
                record["raw_output"] = output.replace(key, "[REDACTED]")
                actual_model = data.get("model")
                if isinstance(actual_model, str):
                    record["actual_model"] = actual_model.replace(key, "[REDACTED]")
                record["provider"] = str(data.get("provider", "unknown")).replace(key, "[REDACTED]")
                if record.get("cut_off"):
                    raise TransientResponseError("Completion reached the output limit")
                if message.get("tool_calls") or message.get("function_call"):
                    raise ResponseError("Tool calls are not permitted")
                if choices[0].get("finish_reason") not in (None, "stop"):
                    raise TransientResponseError("Completion did not finish normally")
                if record["output_redacted"]:
                    raise ResponseError("Credential present in completion")
                record["status"] = "ok"
            except Exception as exc:
                is_transport = isinstance(exc, (OSError, http.client.HTTPException, TransportError))
                record["status"] = "transport_error" if is_transport else "response_error"
                # Exception text and HTTP error bodies may contain credentials.
                failure = (TransportError("Local gateway transport failed; attempt counted")
                           if is_transport else ResponseError("Invalid gateway response; attempt counted"))
                if isinstance(exc, RateLimitError):
                    failure = RateLimitError("HTTP429; attempt counted, no charge")
                elif isinstance(exc, ServerBusyError):
                    failure = ServerBusyError("HTTP %s; attempt counted, charged at its reservation" % getattr(exc, "http_status", "5xx"))
                elif isinstance(exc, DuplicateRequestIdError):
                    failure = DuplicateRequestIdError("HTTP 400 duplicate request ID; attempt counted, charged at its reservation")
                elif isinstance(exc, (OSError, http.client.HTTPException)):          # timeout, reset, DNS, a cut-off HTTP exchange: transient, billing unknown
                    failure.retry_kind = "network"
                    record["cost_usd"] = reserve_usd
                    record["cost_decision"] = dict(FAILED_ATTEMPT_DECISION)
                elif isinstance(exc, TransientResponseError):
                    failure = TransientResponseError("Unusable gateway response; attempt counted")
                    failure.retry_kind = exc.retry_kind
                    failure.cut_off = record.get("cut_off", False)
                if isinstance(exc, (RateLimitError, ServerBusyError, DuplicateRequestIdError)):
                    failure.retry_after_s, failure.http_status, failure.detail = exc.retry_after_s, exc.http_status, exc.detail
                if record["cost_usd"] is None:
                    record["cost_usd"] = reserve_usd
                    record["cost_decision"] = dict(FAILED_ATTEMPT_DECISION)
            finally:
                record["elapsed_s"] = time.monotonic() - started
                try:
                    self._settle(record)
                    self._append(dict(record, event="finish"))
                finally:
                    if connection is not None:
                        connection.close()
            if failure is not None:
                raise failure from None
            if self.temperature == 0 and record["cost_usd"] is not None:
                # Only explicit safe fields; never store prompts, headers, or reasoning text.
                cached = {name: record[name] for name in (
                    "cache_key", "raw_output", "actual_model", "requested_model", "provider",
                    "status", "temperature", "max_tokens", "reasoning")}
                cached["source_usage"] = {name: record[name] for name in (
                    "input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens",
                    "cache_write_tokens", "cost_usd")}
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                temporary = cache_path.with_suffix("." + attempt_id + ".tmp")
                with temporary.open("x", encoding="utf-8") as stream:
                    json.dump(cached, stream, ensure_ascii=True, allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, cache_path)
            return record

    def _local_http_body(self, encoded, key, wire):
        """Send one HTTP request and capture its transport metadata, including on failure."""
        host, port, path, _ = self._local
        timeout = self.timeout_s
        if self.deadline is not None and not self._nim_retry_forever:
            timeout = max(5.0, min(timeout, self.deadline - self._clock() - 2.0))
        connection = (http.client.HTTPConnection if self.local else http.client.HTTPSConnection)(host, port, timeout=timeout)
        try:
            headers = {"Content-Type": "application/json", "X-Request-Id": wire["request_id"]}
            if self.nim:
                headers["Authorization"] = "Bearer " + key
            elif self.gai:
                headers["x-goog-api-key"] = key
            connection.request("POST", path, body=encoded.encode("utf-8"), headers=headers)
            response = connection.getresponse()
            status = wire["http_status"] = response.status
            if self.nim:
                wire["rate_headers"] = _nim_rate_headers(response, key)
            elif self.gai:
                wire["rate_headers"] = {"retry-after": str(value).replace(key, "[REDACTED]")[:200]
                                        for name, value in response.getheaders() if name.lower() == "retry-after"}
            if status == 200:
                return response.read(4 * 1024 * 1024 + 1)

            headers = wire["rate_headers"] if self.gai else _safe_headers(response)
            if self.nim and self._nim_retry_forever:
                headers = {name: value.replace(key, "[REDACTED]") for name, value in headers.items()}
            wire["response_headers"] = headers
            raw_err = b""
            wire["error_detail"] = {}
            try:
                if self.gai:
                    if status == 429:
                        raw_err = response.read(4 * 1024 * 1024)
                else:
                    raw_err = response.read(4096)
                    wire["error_detail"] = (_error_detail(raw_err, key) if self.nim
                                            else {"body_prefix": raw_err[:300].decode("utf-8", "replace")})
            except Exception:  # noqa: BLE001
                pass
            if status == 429:
                failed = RateLimitError("HTTP429")
            elif status in RETRY_STATUS or (self._nim_retry_forever and _nim_retryable_status(status)):
                failed = ServerBusyError("Local server returned a retryable status")
            else:
                raise TransportError("Local server returned non-200 status")
            if self.gai:
                failed.retry_after_s = _gai_retry_after(headers, raw_err)
            else:
                failed.retry_after_s = _nim_retry_after(headers) if self.nim else parse_retry_after(headers)
            failed.http_status, failed.detail = status, wire["error_detail"]
            raise failed
        finally:
            connection.close()

    def _note_nim_exchange(self, wire, outcome, elapsed):
        try:
            self._nim_limiter.note({"status": wire.get("http_status"), "outcome": outcome, "model": self._local[3],
                                    "elapsed_s": round(elapsed, 3), "rate_wait_s": wire.get("rate_wait_s"),
                                    "headers": wire.get("rate_headers")})
        except Exception:  # noqa: BLE001  the event log must never fail a request
            pass

    def _call_once_local(self, prompt, response_format, logical_call_id, attempt_info):
        """One zero-cost local, NIM, or Google AI Studio attempt.

        Completion tokens include thinking. Reasoning text is measured in characters and omitted from the logs.
        """
        served = self._local[3]
        gai = self.gai
        hosted = self.nim or gai
        provider_tag = self.model.partition("/")[0]
        read_key = _gai_key if gai else _nim_key
        thinking = not (self.reasoning is not None and self.reasoning.get("enabled") is False)
        with self._lock:
            key = read_key() if hosted else None     # request time, before reservation or logging
            if hosted and (key in prompt or key in served):
                raise ValueError("Prompt contains a configured credential; not logged or sent")
            attempt_uuid = uuid.uuid4()
            attempt_id = attempt_uuid.hex
            request_id = str(attempt_uuid)
            input_bound = len(prompt.encode("utf-8")) + 1024
            if input_bound > self.max_input_tokens:
                raise ValueError("Conservative input token cap exceeded")
            if gai:
                payload = _gai_payload(prompt, self.max_output_tokens, self.temperature, thinking)
            else:
                payload = {"model": served,
                           "messages": [{"role": "user", "content": prompt}],
                           "temperature": self.temperature, "stream": False,
                           "max_tokens": self.max_output_tokens,
                           "chat_template_kwargs": {"enable_thinking": thinking}}
                if response_format is not None:
                    payload["response_format"] = ({"type": "json_object"}
                                                  if response_format is ... else response_format)
            encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False)
            if hosted and key in encoded:
                raise ValueError("Request settings contain a configured credential")
            if self.max_calls is not None and self.call_count >= self.max_calls:
                raise CallLimitError("Per-instance call cap reached")
            campaign_count = self._reserve(attempt_id, 0.0)
            record = {
                "logical_call_id": logical_call_id,
                "attempt_id": attempt_id, "request_id": request_id, "call_index": self.call_count + 1,
                "campaign_index": campaign_count, "started_at": time.time(),
                "requested_model": self.model, "served_model": served, "actual_model": None,
                "temperature": self.temperature, "raw_prompt": prompt, "raw_output": None,
                "input_chars": len(prompt), "output_chars": 0,
                "input_tokens": None, "output_tokens": None,
                "elapsed_s": None, "status": "started", "output_redacted": False,
                "provider": None, "cost_usd": 0.0, "max_tokens": self.max_output_tokens,
                "reasoning": None if self.reasoning is None else dict(self.reasoning),
                "reasoning_tokens": None,
                "cached_tokens": None, "cache_write_tokens": None,
                "input_tokens_upper_bound": input_bound, "reserve_usd": 0.0,
                "cache_hit": False, "paid_call": False, "cache_key": None,
                f"{provider_tag}_route": True,
            }
            record["include_thoughts" if gai else "enable_thinking"] = thinking
            retry_count_field = f"{provider_tag}_transport_retries"
            if self._nim_retry_forever:
                record[f"{provider_tag}_retry_forever"] = True
                record[retry_count_field] = 0
            if attempt_info is not None:
                record.update(attempt_info)
            self.records.append(record)
            self._append(dict(record, event="start"))
            started = time.monotonic()
            wire = {"request_id": request_id}
            failure = None
            try:
                backoff = RETRY_BASE_S
                # The matched runner meters _call_once. Transport retries share its single reservation.
                while True:
                    if hosted:
                        wire["rate_wait_s"] = round(self._nim_limiter.acquire(), 3)
                        started = time.monotonic()
                    try:
                        body = self._local_http_body(encoded, key, wire)
                        break
                    except (OSError, http.client.HTTPException, RateLimitError, ServerBusyError) as error:
                        status = getattr(error, "http_status", None)
                        retry_after = getattr(error, "retry_after_s", None)
                        if self._nim_retry_forever and retry_after is not None and not math.isfinite(retry_after):
                            retry_after = None
                        if hosted and status == 429:
                            self._nim_limiter.penalize(NIM_COOLDOWN_S if retry_after is None else retry_after)
                        if not self._nim_retry_forever or (status is not None and not _nim_retryable_status(status)):
                            raise
                        kind = getattr(error, "retry_kind", "network")
                    wait = max(backoff * self._rng.uniform(0.75, 1.25), retry_after or 0.0)
                    record[retry_count_field] += 1
                    self._append({"event": "retry", "retry_scope": f"{provider_tag}_transport", "logical_call_id": logical_call_id,
                                  "attempt_id": attempt_id, "request_id": wire["request_id"], "attempt": record[retry_count_field],
                                  "kind": kind, "http_status": wire.get("http_status"), "wait_s": round(wait, 3),
                                  "retry_after_s": retry_after, "at": time.time()})
                    self._note_nim_exchange(wire, "transport_error", time.monotonic() - started)
                    wire = {}  # This exchange is logged, even if backoff or credential refresh is interrupted.
                    self._sleep(wait)
                    backoff = min(2 * backoff, NIM_MAX_BACKOFF_S)
                    key = read_key()
                    if key in prompt or key in encoded or key in served:
                        raise ValueError("Request settings contain a configured credential")
                    wire = {"request_id": str(uuid.uuid4())}
                if len(body) > 4 * 1024 * 1024:
                    raise ResponseError("Server response exceeds size limit")
                try:
                    data = _strict_json(body.decode("utf-8"))
                except ValueError as exc:
                    unreadable = TransientResponseError("Unreadable server body")
                    unreadable.retry_kind = "bad_body"
                    raise unreadable from exc
                if gai:
                    choice = _gai_choice(data, record, key)
                else:
                    usage = data.get("usage") or {}
                    for target, source, details in (
                            ("input_tokens", "prompt_tokens", usage),
                            ("output_tokens", "completion_tokens", usage),
                            ("reasoning_tokens", "reasoning_tokens", usage.get("completion_tokens_details") or {})):
                        value = details.get(source)
                        if type(value) is int and value >= 0:
                            record[target] = value
                    choices = data["choices"]
                    if not isinstance(choices, list) or len(choices) != 1:
                        raise ResponseError("Expected one completion")
                    choice = choices[0]
                reason = choice.get("finish_reason") or choice.get("native_finish_reason")
                if hosted:
                    record["finish_reason"] = reason
                if attempt_info is not None or gai:
                    record["cut_off"] = reason in ("length", "max_tokens", "max_output_tokens", "MAX_TOKENS")
                message = choice.get("message") or {}
                parts = ((message["reasoning_content"], message["content"], None) if gai
                         else _local_reply_parts(message, thinking))
                if parts is None:
                    raise TransientResponseError("Expected text completion")
                reasoning, output, note = parts
                if note is not None:
                    record["local_reply_note"] = note
                    # Let the finish observer in LLM.py (it hooks _strict_json) see the visible answer, not the raw message.
                    _strict_json(json.dumps({"choices": [{"message": {"content": output}, "finish_reason": reason}]}))
                record["output_chars"] = len(output)
                record["reasoning_chars"] = len(reasoning)
                if hosted and key in output:
                    record["output_redacted"] = True
                    output = output.replace(key, "[REDACTED]")
                record["raw_output"] = output
                if record["reasoning_tokens"] is None and type(record["output_tokens"]) is int:
                    total = len(reasoning) + len(output)
                    if not reasoning:
                        record["reasoning_tokens"] = 0
                    else:
                        record["reasoning_tokens"] = round(record["output_tokens"] * len(reasoning) / total)
                        record["reasoning_tokens_estimated"] = True
                actual_model = data.get("modelVersion" if gai else "model")
                if isinstance(actual_model, str):
                    record["actual_model"] = actual_model.replace(key, "[REDACTED]") if gai else actual_model
                record["provider"] = {"gai": "google-ai-studio", "nim": "nvidia-nim", "local": "vllm-local"}[provider_tag]
                if record.get("cut_off"):
                    raise TransientResponseError("Completion reached the output limit")
                if message.get("tool_calls") or message.get("function_call"):
                    raise ResponseError("Tool calls are not permitted")
                if reason not in (None, "stop"):
                    raise TransientResponseError("Completion did not finish normally")
                if gai and not output.strip():
                    raise TransientResponseError("Missing visible Google AI Studio completion")
                if record["output_redacted"]:
                    raise ResponseError("Credential present in completion")
                record["status"] = "ok"
            except Exception as exc:
                is_transport = isinstance(exc, (OSError, http.client.HTTPException, TransportError))
                record["status"] = "transport_error" if is_transport else "response_error"
                failure = (TransportError("Local server transport failed; attempt counted")
                           if is_transport else ResponseError("Invalid server response; attempt counted"))
                if isinstance(exc, RateLimitError):
                    failure = RateLimitError("HTTP429; attempt counted")
                elif isinstance(exc, ServerBusyError):
                    failure = ServerBusyError("HTTP %s; attempt counted" % getattr(exc, "http_status", "5xx"))
                elif isinstance(exc, (OSError, http.client.HTTPException)):
                    failure.retry_kind = "network"
                elif isinstance(exc, TransientResponseError):
                    failure = TransientResponseError("Unusable server response; attempt counted")
                    failure.retry_kind = exc.retry_kind
                    failure.cut_off = record.get("cut_off", False)
                if isinstance(exc, (RateLimitError, ServerBusyError)):
                    failure.retry_after_s, failure.http_status, failure.detail = exc.retry_after_s, exc.http_status, exc.detail
            finally:
                record.update(wire)
                if wire.get("http_status") == 200:
                    del record["http_status"]  # Client records store the status code only for non-200 responses.
                record["elapsed_s"] = time.monotonic() - started
                try:
                    self._settle(record)
                    self._append(dict(record, event="finish"))
                finally:
                    if hosted and wire:
                        self._note_nim_exchange(wire, record["status"], record["elapsed_s"])
            if failure is not None:
                raise failure from None
            return record

    def decide(self, prompt):
        """Require an unwrapped, nonempty JSON object; environment validates fields."""
        record = self.call(prompt)
        try:
            action = _strict_json(record["raw_output"])
            if not isinstance(action, dict) or not action:
                raise ValueError()
        except (ValueError, TypeError, RecursionError):
            record["status"] = "parse_error"
            self._append(dict(record, event="parse_error"))
            raise ResponseError("Expected one strict JSON action object; attempt counted") from None
        return action
