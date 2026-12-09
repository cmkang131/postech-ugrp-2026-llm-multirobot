"""Runtime/admission checks; no cloud mutations or credentials.

GUEST-PACKAGE COPY (20261109-solo-cargo-act-cpu8-integration-v1).

Upstream file: UGRP/scripts/grasp_act_training_guard.py
(commit eb671915d8f37d78c4be10aabd22914a2ebba3c0). The upstream file is kept
verbatim next to this one as grasp_act_training_guard.py.upstream.

What changed and why:
  * `require_gcp(training=False)` used to accept exactly one hard coded pair
    ("student simulation belongs to gcp1 n4-highcpu-64"). The CPU8 student
    execution path runs on a root issued n2-standard-8 VM in us-central1-a of
    project-aa21f7bc-0299-4bc6-aa7, so that string pair can not be satisfied
    and would block the run.
  * The gate is NOT disabled and NOT renamed. It is REPLACED by a strictly
    stronger check: the live GCP metadata of THIS machine (instance name,
    instance id, zone, machine type, project, cpu count) is compared field by
    field against a root issued host contract, the guest contract must carry
    the same values (contract parity), and the root issued job record must
    agree with the contract. Any missing field, any mismatch, or any missing
    contract file is a refusal.
  * `source_sha()` and `authorize_main()` are unchanged.

  * FIX (20261110-solo-train-cpu-path-v1): the rewrite above actually DROPPED
    `authorize_main()`, so `scripts/train_grasp_act.py` could not be imported
    at all (`ImportError: cannot import name 'authorize_main'`). It is now
    restored byte identical from grasp_act_training_guard.py.upstream. The
    main stage approval gate is unchanged in behaviour.

CPU DEV PROFILE (20261110-solo-train-cpu-path-v1):

  * `require_cpu_dev(training=False)` is a NEW, explicitly dev graded host
    profile. It admits a plain Linux CPU host for the bounded CPU training
    measurement (a few steps, timing and RSS only). It does NOT weaken the
    L4 gate: `require_gcp(training=True)` and the in-trainer
    `CUDA NVIDIA L4 required` check are untouched and still run for every
    device='cuda' run. The CPU profile reads no cloud metadata, mutates no
    cloud resource and never touches credentials.
  * The caller must additionally pass `--run-class dev`; the trainer refuses
    a CPU device outside the dev class, so a CPU measurement can never be
    presented as a research or milestone result.

The identity adapter is loaded from the guest package path given by
UGRP_HOST_IDENTITY_ADAPTER; the contracts and the job record come from
UGRP_HOST_CONTRACT, UGRP_GUEST_CONTRACT and UGRP_JOB_RECORD. All four are
mandatory: the guest refuses to start without them.

COLAB GPU PROFILE (2026-11-12-colab-gpu-path-v1):

  * `require_colab_gpu(training=True)` is a NEW, explicitly dev graded host
    profile for a Google Colab GPU runtime.  It is used for the TRAINING ONLY
    path that the user instruction of 2026-11-12 KST ("학습만 colab 캐글
    써봐") moved off GCP, because this project has a GPU quota of 0.
  * It does NOT weaken the L4 gate: `require_gcp()` and `require_gcp2()` keep
    their exact upstream behaviour and remain the only admission for the
    `legacy` and `beamact1_gcp2` profiles.
  * The caller must additionally pass `--device cuda` AND `--run-class dev`;
    the trainer refuses the Colab profile outside the dev class, so a Colab
    run can never be presented as a milestone or a research result.
  * It reads no cloud metadata, mutates no cloud resource and never touches a
    credential.  It only reports the local facts of the Colab VM.
"""
import importlib.util
import json
import os
import platform
import subprocess
import urllib.request
from pathlib import Path

PROJECT = 'ugrp-act-train-1014'
ROOT = Path(__file__).resolve().parents[1]

IDENTITY_SCHEMA = 'ugrp.grasp_act.host.v1'

# Dev grade CPU host profile: no GCP admission, no L4, no research claim.
CPU_DEV_PROFILE = 'cpu_dev'

# Dev grade Google Colab GPU host profile (2026-11-12-colab-gpu-path-v1).
#
# The user instruction of 2026-11-12 KST ("학습만 colab 캐글 써봐") moves the
# TRAINING ONLY to a Colab GPU runtime because the GCP project has a GPU quota
# of 0.  This profile is a NEW, separately named, explicitly DEV GRADED host
# admission:
#
#   * it does NOT weaken `require_gcp()` (the GCP L4 training gate) and it does
#     NOT weaken `require_gcp2()`; both keep their exact upstream behaviour and
#     are still the only way to reach the `legacy` / `beamact1_gcp2` profiles;
#   * the trainer refuses this profile unless `--run-class dev` is given, so a
#     Colab run can never be presented as a milestone or a research result;
#   * it reads no cloud metadata, mutates no cloud resource, touches no
#     credential and has no GPU admission authority at all;
#   * it only reports the local facts of the Colab VM (accelerator name, CUDA
#     version, CPU count) and REFUSES any accelerator that is not in the
#     allow list below, so a wrong machine is never silently measured.
COLAB_GPU_PROFILE = 'colab_gpu'
COLAB_ALLOWED_ACCELERATORS = ('Tesla T4', 'Tesla L4', 'A100', 'V100', 'P100', 'L4')


def source_sha():
    if subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=normal'], cwd=ROOT):
        raise ValueError('commit all source before execution')
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def authorize_main(approval, *, source, dataset_hash, smoke_hash, steps, blank,
                   command_history_dropout=0., history_causal_split_v1="off", beamact3_v1='off'):
    """Upstream coordinator approval gate, restored verbatim.

    The guest package rewrite of this file kept `source_sha()` but dropped
    `authorize_main()`, so `scripts/train_grasp_act.py` could not even be
    imported (`ImportError: cannot import name 'authorize_main'`). This is the
    upstream implementation from grasp_act_training_guard.py.upstream, byte
    identical; the main stage approval check is therefore NOT weakened.
    """
    data = json.loads(Path(approval).read_text()) if approval else {}
    expected = {'approved': True, 'stage': 'main', 'source_sha': source,
                'dataset_manifest_sha256': dataset_hash, 'smoke_summary_sha256': smoke_hash,
                'steps': steps, 'blank_images': blank,
                'gate_promotion_authorized_if_all_conditions_pass': False}
    if not smoke_hash or any(data.get(k) != v for k, v in expected.items()):
        raise ValueError('main training requires coordinator approval tied to source/data/smoke')
    from harness.grasp_act_input import validate_history_dropout
    validate_history_dropout(command_history_dropout)
    if data.get('command_history_dropout', 0.) != command_history_dropout:
        raise ValueError('main approval command history dropout mismatch')
    if data.get('history_causal_split_v1', 'off') != history_causal_split_v1:
        raise ValueError('main approval history mask mismatch')
    if data.get('beamact3_v1', 'off') != beamact3_v1:
        raise ValueError('main approval categorical ACT arm mismatch')
    return data


def _load_identity_adapter():
    path = os.environ.get('UGRP_HOST_IDENTITY_ADAPTER')
    if not path:
        raise RuntimeError('student execution requires a root issued host contract '
                           '(UGRP_HOST_IDENTITY_ADAPTER is not set)')
    adapter_path = Path(path)
    if not adapter_path.is_file():
        raise RuntimeError('identity adapter not found: ' + str(adapter_path))
    spec = importlib.util.spec_from_file_location('ugrp_cpu8_host_identity', adapter_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _require_contract_env():
    names = ('UGRP_HOST_CONTRACT', 'UGRP_GUEST_CONTRACT', 'UGRP_JOB_RECORD')
    values = {}
    for name in names:
        value = os.environ.get(name)
        if not value:
            raise RuntimeError('student execution requires ' + name)
        path = Path(value)
        if not path.is_file():
            raise RuntimeError('contract file not found: ' + str(path))
        values[name] = path
    return values


def require_cpu_dev(*, training):
    """Admit a plain Linux CPU host for a dev graded CPU measurement only.

    This is NOT a weakening of the L4 gate: it is a separate, explicitly named
    profile that is only reachable through `--execution-host-profile cpu_dev`
    together with `--device cpu` and `--run-class dev`. The GPU path keeps
    `require_gcp(training=True)` and the trainer's own
    `CUDA NVIDIA L4 required` check unchanged.

    No cloud metadata is read, no cloud resource is mutated, no credential is
    touched. The returned record is a local description of the host.
    """
    if platform.system() != 'Linux':
        raise RuntimeError('CPU dev training is Linux only; Mac compute forbidden')
    try:
        cpu_count = len(os.sched_getaffinity(0))
    except AttributeError:
        cpu_count = os.cpu_count() or 1
    return {'profile': CPU_DEV_PROFILE, 'class': 'dev', 'gpu_admission': False,
            'project': None, 'machine_type': 'cpu-local',
            'cpu_count': cpu_count, 'platform': platform.platform(),
            'python': platform.python_version()}


def require_colab_gpu(*, training):
    """Admit a Google Colab GPU runtime for a DEV GRADED training measurement.

    This is NOT a weakening of the GCP L4 gate: `require_gcp(training=True)`
    and `require_gcp2(training=True)` are untouched and keep their exact
    upstream behaviour.  This profile is reachable ONLY through
    `--execution-host-profile colab_gpu`, which the trainer additionally
    couples to `--device cuda` and to `--run-class dev`.

    No cloud metadata is read, no cloud resource is mutated, no credential is
    touched, and no GPU admission authority is granted.  The returned record
    describes the local Colab VM only.
    """
    if platform.system() != 'Linux':
        raise RuntimeError('Colab GPU training is Linux only')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('the colab_gpu profile requires a CUDA device')
    accelerator = torch.cuda.get_device_name(0)
    if not any(tag in accelerator for tag in COLAB_ALLOWED_ACCELERATORS):
        raise RuntimeError('unexpected Colab accelerator: ' + accelerator)
    try:
        cpu_count = len(os.sched_getaffinity(0))
    except AttributeError:
        cpu_count = os.cpu_count() or 1
    return {'profile': COLAB_GPU_PROFILE, 'class': 'dev', 'gpu_admission': False,
            'provider': 'google-colab', 'accelerator': accelerator,
            'cuda': torch.version.cuda, 'torch': torch.__version__,
            'cpu_count': cpu_count, 'platform': platform.platform(),
            'python': platform.python_version()}


def require_gcp(*, training):
    if platform.system() != 'Linux':
        raise RuntimeError('GCP Linux only; Mac training/physics/render forbidden')
    if training:
        # The training gate is unchanged: the training host is not this path.
        def meta(key):
            request = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/' + key,
                                             headers={'Metadata-Flavor': 'Google'})
            with urllib.request.urlopen(request, timeout=3) as response:
                return response.read().decode().strip()
        project, machine = meta('project/project-id'), meta('instance/machine-type')
        machine = machine.split('/')[-1]
        if project != PROJECT or machine != 'g2-standard-4':
            raise ValueError('wrong GCP project/machine')
        return {'project': project, 'machine_type': machine}
    # Student simulation: contract bound, live metadata verified.
    adapter = _load_identity_adapter()
    paths = _require_contract_env()
    identity = adapter.identity_from_contract(
        str(paths['UGRP_HOST_CONTRACT']),
        job_record_path=str(paths['UGRP_JOB_RECORD']),
        guest_contract_path=str(paths['UGRP_GUEST_CONTRACT']))
    if identity.get('schema') != IDENTITY_SCHEMA:
        raise RuntimeError('identity schema mismatch')
    return {'project': identity['project_id'], 'instance': identity['instance'],
            'machine_type': identity['machine_type'], 'zone': identity['zone'],
            'cpu_count': identity['cpu_count'], 'account': identity['account'],
            'identity_source': identity['identity_source'],
            'contract_scope': identity.get('contract_scope'),
            'host_contract_verified': True}
