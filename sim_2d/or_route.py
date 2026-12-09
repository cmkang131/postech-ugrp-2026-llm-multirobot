"""OpenRouter ':free' route for model ids "or/<vendor>/<model>:free". Un-hashed: NOT in storage.ROOMS_SOURCES.

mix_launch.py installs this only when --model starts with "or/", after observation.install and before run_chen2d binds its names.
It patches the run_chen2d --model check, LLM.transport_limits and brain/llm.py's RealLLM for or/ clients only; every other model
keeps the original code path. A request is the NIM hosted branch (retry loop, rate limiter, ledger, records) with the OpenRouter
endpoint, key and body:

  endpoint   https://openrouter.ai/api/v1/chat/completions, model "<vendor>/<model>:free" (the "or/" prefix removed)
  key        read at every request from UGRP_OR_KEY_FILE (default ~/.config/openrouter/api_key); never printed, logged or stored
  reasoning  {"enabled": true} by default (NIM Super runs with thinking on); --reasoning off sends {"enabled": false}
  cost       0 for every ':free' id, still recorded: reserve 0, settle 0, the provider's usage.cost kept as reported_cost_usd
  rate       NimRateLimiter in <UGRP_NIM_RATE_ROOT or run/ugrp-nim>/.or-rate-<tag>, UGRP_OR_RPM requests a minute (default 15)
  quota      requests sent per UTC day, in <bucket>/quota.json. At UGRP_OR_DAILY_CAP (default 950) the next request is refused
             with DailyQuotaReached, a TransportError without retry_kind, so the episode ends as a model-service failure
  retries    UGRP_NIM_RETRY_FOREVER=1: 408, 429, 5xx and network errors are retried forever, backoff at most 120 s. An error
             object inside a 200 body is classified by its code and retried the same way. Without the variable, one attempt
             per call and the matched loop retries.

Paid ids (anything not ending in ':free') are refused. Without UGRP_OR_ALLOW_PAID=1 the message says so; with it they are still
refused, because brain/llm.py's spend guard (check_spend_guard, key_usage) reads the old key path. The paid path is not built.
"""
import argparse
import fcntl
import http.client
import json
import math
import multiprocessing
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import LLM

llm = LLM.load_real_api()  # brain/llm.py: RealLLM, NimRateLimiter, error classes and NIM helpers that this route reuses

ROOT = Path(__file__).resolve().parent
OR_PREFIX = "or/"
OR_HOST, OR_PORT, OR_PATH = "openrouter.ai", 443, "/api/v1/chat/completions"
OR_ID_RE = re.compile(r"[\w.-]+/[\w.:-]+")
KEY_FILE_ENV, DEFAULT_KEY_FILE = "UGRP_OR_KEY_FILE", "~/.config/openrouter/api_key"
RPM_ENV, RPM_DEFAULT = "UGRP_OR_RPM", 15.0
DAILY_CAP_ENV, DAILY_CAP_DEFAULT = "UGRP_OR_DAILY_CAP", 950
ALLOW_PAID_ENV = "UGRP_OR_ALLOW_PAID"
TIMEOUT_ENV, TIMEOUT_DEFAULT_S = "UGRP_OR_TIMEOUT_S", 900.0
RATE_ROOT_ENV = "UGRP_NIM_RATE_ROOT"  # lib.sh exports it for the NIM lanes; the or/ buckets sit beside the nim-rate buckets
RATE_TAGS = {"nvidia/nemotron-3.5-super-vl:free": "super"}
MAX_BACKOFF_S = llm.NIM_MAX_BACKOFF_S  # 120 s: the largest wait of any retry, exponential or Retry-After
MAX_BODY_BYTES = 4 * 1024 * 1024
QUOTA_MARKER = "or-quota-stop.json"  # beside an episode's client log; mix_launch.py exits 75 for the run when one exists


class DailyQuotaReached(llm.TransportError):
    """The UTC-day request count reached UGRP_OR_DAILY_CAP. Carries no retry_kind, so no retry: the episode ends."""

    def __init__(self, day, used, cap):
        super().__init__("daily free quota reached: %d of %d OpenRouter requests used on UTC day %s; "
                         "no more requests until the next UTC day" % (used, cap, day))


def is_or_model(model):
    return isinstance(model, str) and model.startswith(OR_PREFIX)


def validate_model_id(value):
    """The served OpenRouter id for an or/ id. ValueError (no credential in the text) for anything that may not run."""
    if not is_or_model(value):
        raise ValueError("not an OpenRouter id: %r" % (value,))
    served = value[len(OR_PREFIX):]
    if not OR_ID_RE.fullmatch(served):
        raise ValueError("invalid OpenRouter model id %r: expected or/<vendor>/<model>:free" % (value,))
    if not served.endswith(":free"):
        if os.environ.get(ALLOW_PAID_ENV) != "1":
            raise ValueError("paid OpenRouter id %r refused: only ':free' ids run by default (set %s=1 to allow paid ids)"
                             % (served, ALLOW_PAID_ENV))
        raise ValueError("paid OpenRouter id %r is not enabled in this build: its spend guard reads the old key path, "
                         "so only ':free' ids run" % (served,))
    return served


def key_path():
    return Path(os.path.expanduser(os.environ.get(KEY_FILE_ENV) or DEFAULT_KEY_FILE))


def or_key():
    """The key from the key file, read at request time. Errors name the setting, never the value."""
    try:
        key = key_path().read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        raise RuntimeError("OpenRouter key file unavailable (%s)" % KEY_FILE_ENV) from None
    if not key or any(not (32 < ord(c) < 127) for c in key):  # HTTP header values are printable ASCII only
        raise RuntimeError("OpenRouter key file unusable (%s)" % KEY_FILE_ENV)
    return key


def _env_number(name, default):
    raw = os.environ.get(name)
    if raw in (None, ""):
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("%s must be a number" % name) from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError("%s must be finite and positive" % name)
    return value


def or_rpm():
    return _env_number(RPM_ENV, RPM_DEFAULT)


def or_timeout_s():
    return _env_number(TIMEOUT_ENV, TIMEOUT_DEFAULT_S)


def daily_cap():
    raw = os.environ.get(DAILY_CAP_ENV)
    if raw in (None, ""):
        return DAILY_CAP_DEFAULT
    try:
        value = int(raw)
    except ValueError:
        raise ValueError("%s must be a whole number" % DAILY_CAP_ENV) from None
    if value < 1:
        raise ValueError("%s must be at least 1" % DAILY_CAP_ENV)
    return value


def rate_settings(model):
    """(bucket directory, requests per minute) for an or/ model."""
    served = model[len(OR_PREFIX):]
    tag = RATE_TAGS.get(served) or (re.sub(r"[^a-z0-9]+", "_", served.lower()).strip("_") or "unknown")
    root = os.environ.get(RATE_ROOT_ENV) or str(ROOT.parent / "ugrp-nim")
    return Path(root) / (".or-rate-%s" % tag), or_rpm()


class DailyQuota:
    """Requests sent per UTC day, counted in <directory>/quota.json under flock. A request past the cap is refused, not sent."""

    def __init__(self, directory, cap, clock=time.time):
        self.path, self.cap, self.clock = Path(directory) / "quota.json", cap, clock

    def take(self):
        """Count one request about to be sent and return the day's count including it. Raises DailyQuotaReached at the cap."""
        day = datetime.fromtimestamp(self.clock(), tz=timezone.utc).strftime("%Y-%m-%d")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch()
        with self.path.open("r+", encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            text = stream.read()
            try:
                state = json.loads(text) if text.strip() else {}
                used = state.get("count", 0) if state.get("day") == day else 0
                if type(used) is not int or used < 0:
                    raise ValueError("bad count")
            except (ValueError, AttributeError):
                # Fail closed: a damaged counter must not let the quota be exceeded.
                raise llm.TransportError("OpenRouter quota file unreadable; request not sent") from None
            if used >= self.cap:
                raise DailyQuotaReached(day, used, self.cap)
            used += 1
            stream.seek(0)
            stream.truncate()
            stream.write(json.dumps({"day": day, "count": used}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            return used


def _error_object(error, body, key, wire):
    """An error object inside a 200 body, classified like the HTTP status it stands for."""
    code = error.get("code")
    code = code if type(code) is int else None
    wire["http_status"] = code if code is not None else 200
    wire["error_detail"] = llm._error_detail(body, key)
    if code == 429:
        exc = llm.RateLimitError("OpenRouter error object in a 200 body: rate limited")
    elif code is not None and (code == 408 or 500 <= code < 600):
        exc = llm.ServerBusyError("OpenRouter error object in a 200 body: retryable")
    else:
        exc = llm.TransportError("OpenRouter error object in a 200 body: not retryable")
    exc.retry_after_s, exc.http_status, exc.detail = None, code, wire["error_detail"]
    return exc


def _raise_for_status(response, status, key, wire):
    """Always raises: the classified error for a non-200 reply."""
    headers = llm._safe_headers(response)
    wire["response_headers"] = headers
    raw_err = b""
    wire["error_detail"] = {}
    try:
        raw_err = response.read(4096)
        wire["error_detail"] = llm._error_detail(raw_err, key)
    except Exception:  # noqa: BLE001
        pass
    if status == 429:
        failed = llm.RateLimitError("HTTP429")
    elif llm._is_duplicate_request_id(status, raw_err, wire["error_detail"]):
        failed = llm.DuplicateRequestIdError("HTTP 400 duplicate request ID")
    elif status in llm.RETRY_STATUS or 500 <= status < 600:
        failed = llm.ServerBusyError("OpenRouter returned a retryable status")
    else:
        raise llm.TransportError("OpenRouter returned non-200 status")
    failed.retry_after_s = llm._nim_retry_after(headers)
    failed.http_status, failed.detail = status, wire["error_detail"]
    raise failed


def _exchange(client, encoded, key, wire):
    """One HTTP request. Returns the decoded 200 body; raises the classified error otherwise."""
    timeout = client.timeout_s
    if client.deadline is not None and not client._or_retry_forever:
        timeout = max(5.0, min(timeout, client.deadline - client._clock() - 2.0))
    connection = http.client.HTTPSConnection(OR_HOST, OR_PORT, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key,
                   "X-Request-Id": wire["request_id"]}
        connection.request("POST", OR_PATH, body=encoded.encode("utf-8"), headers=headers)
        response = connection.getresponse()
        status = wire["http_status"] = response.status
        wire["rate_headers"] = llm._nim_rate_headers(response, key)
        if status != 200:
            _raise_for_status(response, status, key, wire)
        body = response.read(MAX_BODY_BYTES + 1)
    finally:
        connection.close()
    if len(body) > MAX_BODY_BYTES:
        raise llm.ResponseError("OpenRouter response exceeds size limit")
    try:
        data = llm._strict_json(body.decode("utf-8"))  # the matched finish observer hooks this decode
    except ValueError as exc:
        unreadable = llm.TransientResponseError("Unreadable OpenRouter body")
        unreadable.retry_kind = "bad_body"
        raise unreadable from exc
    if not isinstance(data, dict):
        wire.update(_body_shape(data, key))
        raise llm.ResponseError("Expected one completion")
    if "choices" not in data and isinstance(data.get("error"), dict):
        raise _error_object(data["error"], body, key, wire)
    return data


def _body_shape(data, key):
    """Where an unexpected 200 body differs from a chat completion: top-level key names and a short, key-redacted prefix.
    Written only for a body that failed the completion check, so the next look at it needs no extra request."""
    text = json.dumps(data, ensure_ascii=True, allow_nan=False)
    keys = sorted(data) if isinstance(data, dict) else [type(data).__name__]
    return {"body_keys": [str(k)[:60] for k in keys[:20]], "body_prefix": text[:300].replace(key, "[REDACTED]")}


def _mark_quota_stop(client, exc):
    """Leave the marker that makes mix_launch.py exit 75: run1 must not count an episode cut by the quota as done."""
    try:
        marker = client.log_path.parent / QUOTA_MARKER
        marker.write_text(json.dumps({"event": "daily_quota_reached", "requested_model": client.model,
                                      "message": str(exc), "at": time.time()}, indent=2) + "\n", encoding="utf-8")
    except OSError:
        print("or_route.py: could not write %s beside the client log" % QUOTA_MARKER, file=sys.stderr, flush=True)


def _note_exchange(client, wire, outcome, elapsed):
    try:
        client._nim_limiter.note({"status": wire.get("http_status"), "outcome": outcome, "model": client._or_served,
                                  "elapsed_s": round(elapsed, 3), "rate_wait_s": wire.get("rate_wait_s"),
                                  "headers": wire.get("rate_headers")})
    except Exception:  # noqa: BLE001  the event log must never fail a request
        pass


def call_once(client, prompt, response_format, logical_call_id, attempt_info):
    """One metered ':free' call through the OpenRouter endpoint. Returns the record; raises what the matched loop reads."""
    served = client._or_served
    reasoning = client.reasoning
    thinking = not (reasoning is not None and reasoning.get("enabled") is False)
    forever = client._or_retry_forever
    with client._lock:
        key = or_key()  # request time, before reservation or logging
        if key in prompt or key in served:
            raise ValueError("Prompt contains a configured credential; not logged or sent")
        attempt_uuid = uuid.uuid4()
        attempt_id, request_id = attempt_uuid.hex, str(attempt_uuid)
        input_bound = len(prompt.encode("utf-8")) + 1024
        if input_bound > client.max_input_tokens:
            raise ValueError("Conservative input token cap exceeded")
        payload = {"model": served, "messages": [{"role": "user", "content": prompt}],
                   "temperature": client.temperature, "stream": False, "max_tokens": client.max_output_tokens}
        if reasoning is not None:
            payload["reasoning"] = dict(reasoning)
        if response_format is not None:
            payload["response_format"] = {"type": "json_object"} if response_format is ... else response_format
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False)
        if key in encoded:
            raise ValueError("Request settings contain a configured credential")
        if client.max_calls is not None and client.call_count >= client.max_calls:
            raise llm.CallLimitError("Per-instance call cap reached")
        campaign_count = client._reserve(attempt_id, 0.0)
        record = {
            "logical_call_id": logical_call_id,
            "attempt_id": attempt_id, "request_id": request_id, "call_index": client.call_count + 1,
            "campaign_index": campaign_count, "started_at": time.time(),
            "requested_model": client.model, "served_model": served, "actual_model": None,
            "temperature": client.temperature, "raw_prompt": prompt, "raw_output": None,
            "input_chars": len(prompt), "output_chars": 0,
            "input_tokens": None, "output_tokens": None,
            "elapsed_s": None, "status": "started", "output_redacted": False,
            "provider": None, "cost_usd": 0.0, "cost_basis": "free_suffix",
            "max_tokens": client.max_output_tokens,
            "reasoning": None if reasoning is None else dict(reasoning), "reasoning_enabled": thinking,
            "reasoning_tokens": None, "cached_tokens": None, "cache_write_tokens": None,
            "input_tokens_upper_bound": input_bound, "reserve_usd": 0.0,
            "cache_hit": False, "paid_call": False, "cache_key": None, "or_route": True,
            "or_transport_retries": 0, "or_retry_forever": forever,
        }
        if attempt_info is not None:
            record.update(attempt_info)
        client.records.append(record)
        client._append(dict(record, event="start"))
        started = time.monotonic()
        wire = {"request_id": request_id}
        failure = None
        try:
            backoff = llm.RETRY_BASE_S
            while True:
                record["or_daily_count"] = client._or_quota.take()  # DailyQuotaReached here: nothing is sent
                wire["rate_wait_s"] = round(client._nim_limiter.acquire(), 3)
                started = time.monotonic()
                try:
                    data = _exchange(client, encoded, key, wire)
                    break
                except (OSError, http.client.HTTPException, llm.RateLimitError, llm.ServerBusyError) as error:
                    status = getattr(error, "http_status", None)
                    retry_after = getattr(error, "retry_after_s", None)
                    if retry_after is not None and not math.isfinite(retry_after):
                        retry_after = None
                    if status == 429:
                        client._nim_limiter.penalize(llm.NIM_COOLDOWN_S if retry_after is None
                                                     else min(retry_after, MAX_BACKOFF_S))
                    if not forever or (status is not None and not llm._nim_retryable_status(status)):
                        raise
                    kind = getattr(error, "retry_kind", "network")
                    wait = min(max(backoff * client._rng.uniform(0.75, 1.25), retry_after or 0.0), MAX_BACKOFF_S)
                    record["or_transport_retries"] += 1
                    client._append({"event": "retry", "retry_scope": "or_transport", "logical_call_id": logical_call_id,
                                    "attempt_id": attempt_id, "request_id": wire["request_id"],
                                    "attempt": record["or_transport_retries"], "kind": kind,
                                    "http_status": wire.get("http_status"), "wait_s": round(wait, 3),
                                    "retry_after_s": retry_after, "at": time.time()})
                    _note_exchange(client, wire, "transport_error", time.monotonic() - started)
                    wire = {}  # this exchange is logged; the next one gets a fresh request ID
                    client._sleep(wait)
                    backoff = min(2 * backoff, MAX_BACKOFF_S)
                    key = or_key()
                    if key in prompt or key in encoded or key in served:
                        raise ValueError("Request settings contain a configured credential")
                    wire = {"request_id": str(uuid.uuid4())}
            usage = data.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            if llm._money(usage.get("cost")):
                record["reported_cost_usd"] = float(usage["cost"])  # kept for audit; the accounted cost stays 0
            details = usage.get("completion_tokens_details")
            details = details if isinstance(details, dict) else {}
            prompt_details = usage.get("prompt_tokens_details")
            prompt_details = prompt_details if isinstance(prompt_details, dict) else {}
            for target, source, found in (("input_tokens", "prompt_tokens", usage),
                                          ("output_tokens", "completion_tokens", usage),
                                          ("reasoning_tokens", "reasoning_tokens", details),
                                          ("cached_tokens", "cached_tokens", prompt_details),
                                          ("cache_write_tokens", "cache_write_tokens", prompt_details)):
                value = found.get(source)
                if type(value) is int and value >= 0:
                    record[target] = value
            choices = data.get("choices")
            if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                record.update(_body_shape(data, key))
                raise llm.ResponseError("Expected one completion")
            choice = choices[0]
            reason = choice.get("finish_reason") or choice.get("native_finish_reason")
            record["finish_reason"] = reason
            if attempt_info is not None:
                record["cut_off"] = reason in ("length", "max_tokens", "max_output_tokens")
            message = choice.get("message") or {}
            if not isinstance(message, dict):
                raise llm.ResponseError("Expected one message")
            if not isinstance(message.get("content"), str):
                raise llm.TransientResponseError("Expected text completion")
            parts = llm._local_reply_parts(message, thinking)
            if parts is None:
                raise llm.TransientResponseError("Expected text completion")
            reasoning_text, output, note = parts
            if note is not None:
                record["reply_note"] = note
                # The finish observer in LLM.py decodes through _strict_json: let it see the visible answer.
                llm._strict_json(json.dumps({"choices": [{"message": {"content": output}, "finish_reason": reason}]}))
            record["output_chars"] = len(output)
            record["reasoning_chars"] = len(reasoning_text)
            if key in output:
                record["output_redacted"] = True
                output = output.replace(key, "[REDACTED]")
            record["raw_output"] = output
            if record["reasoning_tokens"] is None and type(record["output_tokens"]) is int:
                if not reasoning_text:
                    record["reasoning_tokens"] = 0
                else:
                    total = len(reasoning_text) + len(output)
                    record["reasoning_tokens"] = round(record["output_tokens"] * len(reasoning_text) / total)
                    record["reasoning_tokens_estimated"] = True
            actual_model = data.get("model")
            if isinstance(actual_model, str):
                record["actual_model"] = actual_model.replace(key, "[REDACTED]")
            record["provider"] = str(data.get("provider", "unknown")).replace(key, "[REDACTED]")
            if record.get("cut_off"):
                raise llm.TransientResponseError("Completion reached the output limit")
            if message.get("tool_calls") or message.get("function_call"):
                raise llm.ResponseError("Tool calls are not permitted")
            if choice.get("finish_reason") not in (None, "stop"):
                raise llm.TransientResponseError("Completion did not finish normally")
            if record["output_redacted"]:
                raise llm.ResponseError("Credential present in completion")
            record["status"] = "ok"
        except Exception as exc:  # noqa: BLE001
            record["error_class"] = type(exc).__name__  # the class only: messages can carry the request's header values
            if isinstance(exc, DailyQuotaReached):
                record["status"] = "transport_error"
                record["quota_refused"] = True
                failure = exc
                _mark_quota_stop(client, exc)
            else:
                is_transport = isinstance(exc, (OSError, http.client.HTTPException, llm.TransportError))
                record["status"] = "transport_error" if is_transport else "response_error"
                # Exception text and HTTP error bodies may contain credentials, so the failure carries no original text.
                failure = (llm.TransportError("OpenRouter transport failed; attempt counted") if is_transport
                           else llm.ResponseError("Invalid OpenRouter response; attempt counted"))
                if isinstance(exc, llm.RateLimitError):
                    failure = llm.RateLimitError("HTTP429; attempt counted")
                elif isinstance(exc, llm.DuplicateRequestIdError):
                    failure = llm.DuplicateRequestIdError("HTTP 400 duplicate request ID; attempt counted")
                elif isinstance(exc, llm.ServerBusyError):
                    failure = llm.ServerBusyError("HTTP %s; attempt counted" % getattr(exc, "http_status", "5xx"))
                elif isinstance(exc, (OSError, http.client.HTTPException)):
                    failure.retry_kind = "network"
                elif isinstance(exc, llm.TransientResponseError):
                    failure = llm.TransientResponseError("Unusable OpenRouter response; attempt counted")
                    failure.retry_kind = exc.retry_kind
                    failure.cut_off = record.get("cut_off", False)
                if isinstance(exc, (llm.RateLimitError, llm.ServerBusyError, llm.DuplicateRequestIdError)):
                    failure.retry_after_s, failure.http_status, failure.detail = (
                        exc.retry_after_s, exc.http_status, exc.detail)
        finally:
            record.update(wire)
            if wire.get("http_status") == 200:
                del record["http_status"]  # client records keep the status code only for non-200 replies
            record["elapsed_s"] = time.monotonic() - started
            try:
                client._settle(record)
                client._append(dict(record, event="finish"))
            finally:
                if wire:
                    _note_exchange(client, wire, record["status"], record["elapsed_s"])
        if failure is not None:
            raise failure from None
        return record


def configure_client(client, requested_reasoning):
    """Make a RealLLM built for an or/ model use the free route. Runs after the original __init__."""
    client._or_served = validate_model_id(client.model)  # paid or unwired ids never get a working client
    client.max_price = {"prompt": 0, "completion": 0}  # reserve 0 in LLM.CallSession.real_call
    client.spend_guard = {"skipped": "or free route"}  # check_spend_guard reads the old key path; this route never calls it
    client.timeout_s = or_timeout_s()
    directory, rpm = rate_settings(client.model)
    client._nim_limiter = llm.NimRateLimiter(directory, rpm, sleep=lambda seconds: client._sleep(seconds))
    client._or_quota = DailyQuota(directory, daily_cap())
    client._or_retry_forever = os.environ.get("UGRP_NIM_RETRY_FOREVER") == "1"
    if requested_reasoning is None:
        client.reasoning = {"enabled": True}  # the default __init__ would store {"effort": "low"}


def install(run_chen2d):
    """Admit or/ ids in run_chen2d and route them. Called by mix_launch.py before the run; idempotent."""
    if multiprocessing.get_start_method() != "fork":
        raise SystemExit("or/ models need the fork start method so pool workers keep the route patch")
    if getattr(run_chen2d.model_arg, "_or_models", False):
        return
    for setting in (or_rpm, or_timeout_s, daily_cap):  # invalid settings fail here, before any worker starts
        setting()

    original_arg = run_chen2d.model_arg

    def model_arg(value):
        if is_or_model(value):
            try:
                validate_model_id(value)
                or_key()  # the key file must be usable; the value is discarded
            except (ValueError, RuntimeError) as exc:
                raise argparse.ArgumentTypeError(str(exc)) from None
            return value
        return original_arg(value)

    model_arg._or_models = True
    run_chen2d.model_arg = model_arg

    original_limits = LLM.transport_limits

    def transport_limits(model):
        if is_or_model(model):
            return LLM.NIM_MAX_TRANSPORT_ATTEMPTS, LLM.NIM_TRANSPORT_RETRY_TOTAL_S
        return original_limits(model)

    LLM.transport_limits = transport_limits
    run_chen2d.transport_limits = transport_limits

    RealLLM = llm.RealLLM
    if getattr(RealLLM, "_or_route_installed", False):
        return
    original_init = RealLLM.__init__
    original_call_once = RealLLM._call_once
    original_retry_wait = RealLLM._retry_wait

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if is_or_model(self.model):
            configure_client(self, kwargs.get("reasoning"))

    def _call_once(self, prompt, *, response_format=..., logical_call_id=None, attempt_info=None):
        if getattr(self, "_or_served", None) is None:
            return original_call_once(self, prompt, response_format=response_format,
                                      logical_call_id=logical_call_id, attempt_info=attempt_info)
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        return call_once(self, prompt, response_format, logical_call_id, attempt_info)

    def _retry_wait(self, error, retry):
        delay = original_retry_wait(self, error, retry)
        return min(delay, MAX_BACKOFF_S) if getattr(self, "_or_served", None) is not None else delay

    RealLLM.__init__ = __init__
    RealLLM._call_once = _call_once
    RealLLM._retry_wait = _retry_wait
    RealLLM._or_route_installed = True
