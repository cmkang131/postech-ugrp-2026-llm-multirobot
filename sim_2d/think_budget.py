"""Add an optional reasoning budget at the NIM chat-completions transport."""
import http.client
import json
import os
import re


ENV = "UGRP_NIM_REASONING_BUDGET"


def configured_budget():
    """Return the configured integer, or ``None`` when opted out."""
    value = os.environ.get(ENV)
    if value is None:
        return None
    if re.fullmatch(r"[+-]?[0-9]+", value) is None:
        raise ValueError(f"{ENV} must be an integer")
    return int(value)


def _patched_body(body, budget):
    """Return ``body`` with the NIM chat-template budget, preserving its type."""
    if not isinstance(body, (str, bytes)):
        return body
    payload = json.loads(body)
    template = payload.get("chat_template_kwargs")
    if not isinstance(template, dict):
        return body
    template["reasoning_budget"] = budget
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False)
    return encoded.encode("utf-8") if isinstance(body, bytes) else encoded


def install(api=None):
    """Install the request hook and return its budget, or ``None`` when disabled.

    ``api`` is injectable for an offline fake-transport test.  The real path
    uses the client module supplied by ``LLM.load_real_api()``.
    """
    budget = configured_budget()
    if budget is not None and api is None:
        from LLM import load_real_api
        api = load_real_api()
    connection_type = (api.http.client if api is not None else http.client).HTTPSConnection
    current = connection_type.request
    original = getattr(current, "_ugrp_unbudgeted_request", current)
    if budget is None:
        if current is not original:
            connection_type.request = original
        return None

    def request(connection, method, url, body=None, *args, **kwargs):
        if (method == "POST" and url == api.NIM_PATH and
                (connection.host, connection.port) == (api.NIM_HOST, api.NIM_PORT)):
            body = _patched_body(body, budget)
        return original(connection, method, url, body, *args, **kwargs)

    request._ugrp_unbudgeted_request = original
    connection_type.request = request
    return budget
