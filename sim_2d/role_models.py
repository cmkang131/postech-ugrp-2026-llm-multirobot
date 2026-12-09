"""CHEN2D-29: one model for the leader roles and another for the member roles inside one episode (BoxNet2, matched protocol).

NOT a hashed source (storage.BOXNET2_SOURCES), so code_version does not change. mix_launch.py installs it in memory before
run_chen2d is imported. The patch wraps LLM.CallSession.new_call on the class, so every CallSession that the (forked) pool
workers create is routed, whatever module bound the name.

Role -> model, per call, by the session's current role (set by Episode.address before each call):
  leader: central (CMAS writer, HMAS-2 central writer, repairs of both), central_revision, group (GROUP / GROUP-HMAS2 team
          writers and their repairs), group_revision
  member: own (OWN writers and their repairs), local_check (HMAS-2 and GROUP-HMAS2 checkers)
  anything else (relay, dialogue, review, no role) raises: no model was assigned to it.

How a call is switched. The session keeps ONE RealLLM client. For the
duration of one call the wrapper sets, and afterwards restores:
  session.model          -> what new_call writes into the call record ("model")
  client.model           -> requested_model in client-calls.jsonl
  client._local          -> (host, port, path, served model id): the id that goes into the request body
  client._nim_limiter    -> a NimRateLimiter for that model's own directory, so the requests per minute are counted per model
All of these support nim/ and gai/ ids (the client's provider flag, timeout, price and reasoning settings follow its current
model while the wrapper has switched it).

With UGRP_NIM_RATE_ROOT, both roles use the client's model-specific directory and RPM under that root. The provider route
selects a .nim-rate-* or .gai-rate-* directory as appropriate.
GAI always uses the model's bucket and UGRP_GAI_RPM. Without a rate root, NIM uses its legacy role-specific settings:
  directory: UGRP_NIM_RATE_DIR_LEADER / UGRP_NIM_RATE_DIR_MEMBER if set (use it to share the directory of a live run that
             already calls that model), else <UGRP_NIM_RATE_DIR, or the brain default .nim-rate>/<model id with / as _>
  rpm:       UGRP_NIM_RPM_LEADER / UGRP_NIM_RPM_MEMBER if set, else UGRP_NIM_RPM, else the client default

Known limits:
  * An interrupted mixed episode cannot be resumed in place: CallSession.__init__ compares every saved call's model with
    --model and refuses ("Saved model or reasoning setting changed"). Run a new --out.
  * analysis_runs.check_call_settings (hashed) raises "Mixed model" when a call's model differs from the episode's, and the
    episode's is --model. allow_role_models_in_analysis() lifts that check for the models in <out>/role_models.json.
"""
import hashlib
import json
import math
import os
from pathlib import Path

LEADER_ROLES = ("central", "central_revision", "group", "group_revision")
MEMBER_ROLES = ("own", "local_check")
ROLE_NAMES = ("leader", "member")
MARKER = "role_models.json"
ROOT = Path(__file__).resolve().parent
_STATE = {}


def sha(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


class RoleModels:
    def __init__(self, leader, member):
        for who, model in (("leader", leader), ("member", member)):
            if not (isinstance(model, str) and model.startswith(("nim/", "gai/")) and len(model.partition("/")[2]) > 0):
                raise ValueError(f"role model {who}={model!r} must be a nim/<NVIDIA model id> or gai/<Google model id>")
        self.leader, self.member = leader, member

    def model_for(self, role):
        if role in LEADER_ROLES:
            return self.leader
        if role in MEMBER_ROLES:
            return self.member
        raise ValueError(f"No role model for call role {role!r} (leader roles {LEADER_ROLES}, member roles {MEMBER_ROLES})")

    def role_name(self, role):
        return "leader" if role in LEADER_ROLES else "member"

    def table(self):
        return {role: self.model_for(role) for role in (*LEADER_ROLES, *MEMBER_ROLES)}


def parse(text, default_member=None):
    """'leader=<id>,member=<id>' -> RoleModels. Leader is required; member defaults to default_member (--model), else to leader."""
    pairs = {}
    for part in text.split(","):
        name, sep, model = part.partition("=")
        name, model = name.strip(), model.strip()
        if not sep or name not in ROLE_NAMES or not model or name in pairs:
            raise ValueError(f"--role-models must look like leader=<id>[,member=<id>], got {text!r}")
        pairs[name] = model
    if "leader" not in pairs:
        raise ValueError("--role-models needs leader=<model id>")
    return RoleModels(pairs["leader"], pairs.get("member", default_member or pairs["leader"]))


def slug(model):
    return model.partition("/")[2].replace("/", "_")


def rate_dir(role_name, model, brain_dir):
    explicit = os.environ.get(f"UGRP_NIM_RATE_DIR_{role_name.upper()}")
    if explicit:
        return Path(explicit)
    base = os.environ.get("UGRP_NIM_RATE_DIR") or Path(brain_dir).resolve().parent / ".nim-rate"
    return Path(base) / slug(model)


def rpm(role_name):
    raw = os.environ.get(f"UGRP_NIM_RPM_{role_name.upper()}") or os.environ.get("UGRP_NIM_RPM") or "35"
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"UGRP_NIM_RPM_{role_name.upper()} / UGRP_NIM_RPM must be a number") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError("requests per minute must be finite and positive")
    return value


def rate_settings(role_name, model):
    import LLM
    if os.environ.get("UGRP_NIM_RATE_ROOT") or model.startswith("gai/"):
        return LLM.load_real_api().nim_rate_settings(model)
    return rate_dir(role_name, model, LLM.BRAIN), rpm(role_name)


def marker_record(roles, base_model):
    limits = {}
    for name in ROLE_NAMES:
        directory, limit = rate_settings(name, getattr(roles, name))
        limits[name] = dict(directory=str(directory), rpm=limit)
    return dict(leader=roles.leader, member=roles.member, base_model=base_model, role_to_model=roles.table(),
                rate_limit=limits,
                role_models_py_sha256=sha("role_models.py"), mix_launch_py_sha256=sha("mix_launch.py"))


def install(roles):
    import LLM

    if getattr(LLM.CallSession.new_call, "_role_models", None) is not None:
        raise SystemExit("role_models is already installed")
    original = LLM.CallSession.new_call
    for name in ROLE_NAMES:
        rate_settings(name, getattr(roles, name))  # validate both effective rates before forking workers

    def limiter_for(session, role_name, model):
        cache = session.__dict__.setdefault("_role_limiters", {})
        if (role_name, model) not in cache:
            client = session.client
            directory, limit = rate_settings(role_name, model)
            route = session.api._gai_route(model) if model.startswith("gai/") else session.api._nim_route(model)
            cache[role_name, model] = (route, session.api.NimRateLimiter(
                directory, limit, sleep=lambda seconds: client._sleep(seconds)))
        return cache[role_name, model]

    def routed_new_call(session, messages, record=None, **kwargs):
        role = session.role if record is None else record["role"]
        model = roles.model_for(role)
        if session.client is None:
            raise ValueError("role models need a real client, not --model fake")
        if record is not None and record["model"] != model:
            raise ValueError("A saved call used another model than its role maps to now")
        route, limiter = limiter_for(session, roles.role_name(role), model)
        client = session.client
        saved = session.model, client.model, client._local, client._nim_limiter
        session.model, client.model, client._local, client._nim_limiter = model, model, route, limiter
        try:
            return original(session, messages, record, **kwargs)
        finally:
            session.model, client.model, client._local, client._nim_limiter = saved

    routed_new_call._role_models = roles
    LLM.CallSession.new_call = routed_new_call
    _STATE["roles"] = roles


def allow_role_models_in_analysis(out):
    """For analysis scripts run on a mixed folder: analysis_runs.check_call_settings accepts the models of <out>/role_models.json."""
    import analysis_runs
    held = json.loads((Path(out) / MARKER).read_text())
    allowed = {held["leader"], held["member"], held["base_model"]}
    original = analysis_runs.check_call_settings

    def check(call, record, path):
        if call.get("model") in allowed:
            call = dict(call, model=record.get("model", call["model"]))
        return original(call, record, path)

    analysis_runs.check_call_settings = check
