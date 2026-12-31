"""P69 -- StarCoder2 config gate: derived ``num_key_value_heads`` property (DICT-VALUE).

Background
----------
Upstream ``config/config.py::Config.__post_init__`` (:559-566) unconditionally reads
``self.model.model_config.num_key_value_heads`` to assert head counts, while
``config/models_config.py::Starcoder2Config`` only declares ``num_kv_heads`` and the
``multi_query`` / ``grouped_query`` switches, without ``num_key_value_heads`` →
loading a StarCoder2 config directly raises ``AttributeError``. Both upstream files are off-limits,
so the compensation lives in the NPU-side registry entry **P69**:
``nanotron.npu.patches.starcoder2_config`` installs a read-only derived property on
``Starcoder2Config`` (``multi_query`` → 1; else ``num_kv_heads``; else ``num_attention_heads``).

Contract pinned by this file
----------------------------
=======================================================  ======  =========================================
Case                                                     marker  Assertion points
=======================================================  ======  =========================================
``test_registry_entry_and_applier_registration``          cpu    P69 registered / enabled / DICT-VALUE /
                                                                 applier location / non-REPL no fingerprint
``test_applier_module_is_torch_free``                     cpu    import pulls no torch / torch_npu / target module;
                                                                 non-opt-in apply refused, no target import
``test_apply_refuses_without_opt_in``                     cpu    env!=npu ⇒ ``PatchError``, class attribute unchanged
``test_apply_fails_fast_if_upstream_defines_property``    cpu    upstream defines same-named property ⇒ fail-fast
``test_property_semantics_after_apply``                   cpu    MQA→1 / GQA→num_kv_heads / plain MHA falls back to
                                                                 num_attention_heads; read-only; idempotent; hit count
``test_v5_yaml_config_loads_after_p69``                   cpu    loading v5 yaml without patch ⇒ AttributeError;
                                                                 after patch ``get_config_from_file`` works, fields ok
``test_starcoder2_model_class_imports_with_v5_config``    cpu    subprocess: P69 + v5 config can import
                                                                 ``Starcoder2ForTraining`` (does not start training)
=======================================================  ======  =========================================

Runtime prerequisites
---------------------
* All cases carry the registered ``cpu`` marker; **bootstrap is not activated** (only applier functions are
  called directly), no NPU is occupied, and no training is started;
* The target config module depends on ``flash_attn`` at import time (via ``nanotron.nn.attention``); CPU hosts
  lack the real package → minimal ``sys.modules`` stubs are used, restored by ``monkeypatch`` after each case;
* The class attribute (``num_key_value_heads``) is saved/restored before and after each case, never polluting
  other cpu cases.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
APPLIER_SOURCE = REPO_ROOT / "src" / "nanotron" / "npu" / "patches" / "starcoder2_config.py"
V5_YAML = REPO_ROOT / "examples" / "npu" / "v5_starcoder2.yaml"
TARGET_MODULE = "nanotron.config.models_config"
TARGET_CLASS = "Starcoder2Config"
PROPERTY_NAME = "num_key_value_heads"

_MISSING = object()


# --------------------------------------------------------------------------- #
# Minimal flash_attn stubs (CPU host has no real package; only import surface)
# --------------------------------------------------------------------------- #


def _make_module(name: str, *, package: bool = False) -> types.ModuleType:
    module = types.ModuleType(name)
    if package:
        module.__path__ = []  # type: ignore[attr-defined]
    return module


def _build_flash_attn_stub_modules() -> Dict[str, types.ModuleType]:
    """Minimal ``flash_attn`` package tree needed to import ``nanotron.config``."""
    fa = _make_module("flash_attn", package=True)
    fa.__version__ = "2.1.0"  # type: ignore[attr-defined]

    bert_padding = _make_module("flash_attn.bert_padding")
    for name in ("index_first_axis", "unpad_input", "pad_input"):
        setattr(bert_padding, name, lambda *args, **kwargs: None)
    fa.bert_padding = bert_padding  # type: ignore[attr-defined]

    fai = _make_module("flash_attn.flash_attn_interface")
    for name in (
        "_flash_attn_varlen_backward",
        "_flash_attn_varlen_forward",
        "flash_attn_func",
        "flash_attn_varlen_func",
        "flash_attn_varlen_kvpacked_func",
        "flash_attn_with_kvcache",
    ):
        setattr(fai, name, lambda *args, **kwargs: None)
    fa.flash_attn_interface = fai  # type: ignore[attr-defined]

    layers = _make_module("flash_attn.layers", package=True)
    rotary = _make_module("flash_attn.layers.rotary")
    for name in ("apply_rotary_emb", "RotaryEmbedding"):
        setattr(rotary, name, lambda *args, **kwargs: None)

    modules = _make_module("flash_attn.modules", package=True)
    mha = _make_module("flash_attn.modules.mha")
    mha.flash_attn_varlen_kvpacked_func = lambda *args, **kwargs: None  # type: ignore[attr-defined]

    ops = _make_module("flash_attn.ops", package=True)
    triton = _make_module("flash_attn.ops.triton", package=True)
    layer_norm = _make_module("flash_attn.ops.triton.layer_norm")
    layer_norm.layer_norm_fn = lambda *args, **kwargs: None  # type: ignore[attr-defined]

    return {
        "flash_attn": fa,
        "flash_attn.bert_padding": bert_padding,
        "flash_attn.flash_attn_interface": fai,
        "flash_attn.layers": layers,
        "flash_attn.layers.rotary": rotary,
        "flash_attn.modules": modules,
        "flash_attn.modules.mha": mha,
        "flash_attn.ops": ops,
        "flash_attn.ops.triton": triton,
        "flash_attn.ops.triton.layer_norm": layer_norm,
    }


def _install_flash_attn_stub(monkeypatch) -> None:
    if "flash_attn" in sys.modules:
        return
    for name, module in _build_flash_attn_stub_modules().items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def starcoder2_config(monkeypatch):
    """Import ``Starcoder2Config`` cleanly and save/restore ``num_key_value_heads``.

    The class attribute is restored *exactly* (deleted if it did not exist before) in the
    fixture's ``finally`` block, so no other cpu test sees the patched property.
    """
    _install_flash_attn_stub(monkeypatch)
    from nanotron.npu.patches import starcoder2_config as applier

    models_config = __import__(TARGET_MODULE, fromlist=[TARGET_CLASS])
    cls = getattr(models_config, TARGET_CLASS)

    saved = cls.__dict__.get(PROPERTY_NAME, _MISSING)
    if PROPERTY_NAME in cls.__dict__:
        delattr(cls, PROPERTY_NAME)
    try:
        yield applier, cls
    finally:
        if saved is _MISSING:
            if PROPERTY_NAME in cls.__dict__:
                delattr(cls, PROPERTY_NAME)
        else:
            setattr(cls, PROPERTY_NAME, saved)


# --------------------------------------------------------------------------- #
# registry / applier metadata
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_registry_entry_and_applier_registration():
    """P69 registered / enabled / condition / non-REPL no fingerprint / applier registered in place."""
    from nanotron.npu import registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    spec = registry.get("P69")
    assert spec is not None, "P69 is not registered"
    assert isinstance(spec, registry.PatchSpec)
    assert spec.kind in registry.PATCH_KINDS
    assert spec.kind == "DICT-VALUE"
    assert spec.enabled is True
    assert spec.condition == registry.CONDITION_NPU
    assert spec.target == "config/models_config.py::Starcoder2Config.num_key_value_heads", spec.target
    assert spec.summary.strip() and spec.risk.strip() and spec.work_item.strip()
    assert spec.test == "tests_npu/test_p1_starcoder2_config.py::test_property_semantics_after_apply"
    assert spec.upstream_fingerprint is None, "non-REPL entries do not need an upstream fingerprint"

    assert APPLIER_MODULES["P69"] == "nanotron.npu.patches.starcoder2_config"
    assert applier_module_name("P69") == "nanotron.npu.patches.starcoder2_config"
    assert registry.validate() == []


@pytest.mark.cpu
def test_applier_module_is_torch_free():
    """The applier pulls no torch / torch_npu / target module at import; no target import without opt-in."""
    tree = ast.parse(APPLIER_SOURCE.read_text(encoding="utf-8"), filename=str(APPLIER_SOURCE))
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        roots = {alias.name.split(".")[0] for alias in node.names}
        if isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
        assert not (
            roots & {"torch", "torch_npu"}
        ), f"must not import torch / torch_npu at import time: {ast.dump(node)}"
        modules = {alias.name for alias in node.names}
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        assert not any(
            name.startswith("nanotron.config") for name in modules
        ), f"target module must be lazily imported inside apply(): {ast.dump(node)}"

    probe = r"""
import json, sys
import nanotron.npu.patches.starcoder2_config as p69

before = {
    "torch": "torch" in sys.modules,
    "torch_npu": "torch_npu" in sys.modules,
    "target": "nanotron.config.models_config" in sys.modules,
    "patch_id": p69.PATCH_ID,
}
from nanotron.npu.patches import PatchError
try:
    p69.apply()
    refused = False
except PatchError:
    refused = True
after = {
    "target": "nanotron.config.models_config" in sys.modules,
    "torch": "torch" in sys.modules,
}
print("STARCODER2_CONFIG_PROBE " + json.dumps({"before": before, "refused": refused, "after": after}))
"""
    env = dict(os.environ)
    env.pop("NANOTRON_DEVICE", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, f"probe failed:\n{proc.stdout}\n{proc.stderr}"
    line = next(line for line in proc.stdout.splitlines() if line.startswith("STARCODER2_CONFIG_PROBE"))
    payload = json.loads(line.split(" ", 1)[1])
    assert payload["before"]["torch"] is False, payload
    assert payload["before"]["torch_npu"] is False, payload
    assert payload["before"]["target"] is False, payload
    assert payload["before"]["patch_id"] == "P69"
    assert payload["refused"] is True, "without opt-in, apply() must be rejected by PatchError"
    assert payload["after"]["target"] is False, "without opt-in, apply() must not import the target module"
    assert payload["after"]["torch"] is False, "without opt-in, apply() must not pull in torch"


# --------------------------------------------------------------------------- #
# apply() guard / fail-fast / idempotence
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_apply_refuses_without_opt_in(monkeypatch, starcoder2_config):
    """No explicit opt-in ⇒ ``PatchError``, class attribute stays untouched (zero side effects)."""
    from nanotron.npu.patches import PatchError

    applier, cls = starcoder2_config
    monkeypatch.setenv("NANOTRON_DEVICE", "cuda")
    assert PROPERTY_NAME not in cls.__dict__

    with pytest.raises(PatchError) as excinfo:
        applier.apply()
    assert "NANOTRON_DEVICE" in str(excinfo.value)
    assert PROPERTY_NAME not in cls.__dict__, "without opt-in, the property must not be installed"
    assert applier.is_applied() is False


@pytest.mark.cpu
def test_apply_fails_fast_if_upstream_defines_property(monkeypatch, starcoder2_config):
    """Upstream already defines a same-named property ⇒ fail-fast, never overwrite upstream semantics."""
    from nanotron.npu.patches import PatchError

    applier, cls = starcoder2_config
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")

    sentinel = property(lambda self: 42)
    setattr(cls, PROPERTY_NAME, sentinel)
    try:
        with pytest.raises(PatchError) as excinfo:
            applier.apply()
        assert "already defined" in str(excinfo.value)
        assert cls.__dict__[PROPERTY_NAME] is sentinel, "fail-fast must not modify the upstream attribute"
    finally:
        if cls.__dict__.get(PROPERTY_NAME) is sentinel:
            delattr(cls, PROPERTY_NAME)


@pytest.mark.cpu
def test_property_semantics_after_apply(monkeypatch, starcoder2_config):
    """P69 derived semantics + read-only + idempotent + ``is_applied`` + hit count."""
    from nanotron.npu import coverage

    applier, cls = starcoder2_config
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")

    assert applier.is_applied() is False
    cfg_plain_attrs = {"hidden_size": 64, "num_attention_heads": 4, "num_hidden_layers": 1, "vocab_size": 128}
    instance_before = cls(**cfg_plain_attrs)
    assert not hasattr(instance_before, PROPERTY_NAME)

    applier.apply()
    assert applier.is_applied() is True
    assert applier.is_applied("P01") is False
    installed = cls.__dict__[PROPERTY_NAME]
    assert isinstance(installed, property)

    # 1) explicit MQA → 1 (multi_query wins even if num_kv_heads holds another value)
    mqa = cls(**cfg_plain_attrs, multi_query=True, grouped_query=False)
    assert mqa.multi_query is True
    assert mqa.num_key_value_heads == 1
    mqa_with_kv = cls(**cfg_plain_attrs, multi_query=True, grouped_query=False, num_kv_heads=2)
    assert mqa_with_kv.num_key_value_heads == 1

    # 2) both switches unset → Starcoder2Config.__post_init__ sets multi_query True → 1
    default_cfg = cls(**cfg_plain_attrs, multi_query=False, grouped_query=False)
    assert default_cfg.multi_query is True, "upstream default semantics: with grouped/multi unset → multi_query=True"
    assert default_cfg.num_key_value_heads == 1

    # 3) GQA: grouped_query=True + num_kv_heads=2 → 2
    gqa = cls(
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=1,
        vocab_size=128,
        grouped_query=True,
        multi_query=False,
        num_kv_heads=2,
    )
    assert gqa.num_key_value_heads == 2

    # 4) plain multi-head fallback: multi_query=False and num_kv_heads=None → num_attention_heads
    plain = cls(**cfg_plain_attrs, multi_query=True, num_kv_heads=None)
    plain.multi_query = False  # simulate a plain multi-head state that is neither MQA nor GQA
    assert plain.num_kv_heads is None
    assert plain.num_key_value_heads == plain.num_attention_heads == 4

    # read-only: property has no setter
    with pytest.raises(AttributeError):
        mqa.num_key_value_heads = 3

    # idempotent: a second apply does not replace the installed property
    coverage.reset_hits()
    try:
        assert mqa.num_key_value_heads == 1
        assert coverage.get_hits().get("P69", 0) >= 1
        applier.apply()
        assert cls.__dict__[PROPERTY_NAME] is installed
    finally:
        coverage.reset_hits()


# --------------------------------------------------------------------------- #
# Config loading of v5 yaml + model class availability
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_v5_yaml_config_loads_after_p69(monkeypatch, starcoder2_config):
    """Loading v5 yaml without the patch ⇒ AttributeError; after the patch ``get_config_from_file`` succeeds."""
    import yaml

    applier, cls = starcoder2_config
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")

    raw = yaml.safe_load(V5_YAML.read_text(encoding="utf-8"))
    model_config_keys = set(raw["model"]["model_config"])
    field_names = {field.name for field in dataclasses.fields(cls)}
    unknown = sorted(model_config_keys - field_names)
    assert not unknown, f"v5 yaml contains fields undefined on Starcoder2Config (dacite strict rejects): {unknown}"

    from nanotron.config.config import get_config_from_file

    # No patch: Config.__post_init__ accesses num_key_value_heads → AttributeError
    with pytest.raises(AttributeError) as excinfo:
        get_config_from_file(str(V5_YAML))
    assert "num_key_value_heads" in str(excinfo.value)

    # After the patch: Config.__post_init__ passes and the model config is constructed correctly
    applier.apply()
    config = get_config_from_file(str(V5_YAML))
    model_config = config.model.model_config
    assert isinstance(model_config, cls)
    assert model_config.is_starcoder2_config is True
    assert model_config.multi_query is True
    assert model_config.num_attention_heads == 4
    assert model_config.num_hidden_layers == 2
    assert model_config.hidden_size == 128
    assert model_config.intermediate_size == 256
    assert model_config.vocab_size == 50257
    assert model_config.use_rotary_embeddings is True
    assert model_config.max_position_embeddings == 512
    assert model_config.num_key_value_heads == 1
    assert config.tokens.train_steps == 30
    assert config.data_stages[0].data.dataset is None
    assert config.tokenizer.tokenizer_name_or_path == "gpt2"
    assert str(config.checkpoints.checkpoints_path).endswith("v5_starcoder2")


@pytest.mark.cpu
def test_starcoder2_model_class_imports_with_v5_config():
    """Subprocess: P69 + v5 config can import ``Starcoder2ForTraining`` (does not start training)."""
    probe = r"""
import dataclasses, json, sys, types
import yaml


def make(name, package=False):
    m = types.ModuleType(name)
    if package:
        m.__path__ = []
    return m


fa = make("flash_attn", package=True)
fa.__version__ = "2.1.0"
bert = make("flash_attn.bert_padding")
for n in ("index_first_axis", "unpad_input", "pad_input"):
    setattr(bert, n, lambda *a, **k: None)
fa.bert_padding = bert
fai = make("flash_attn.flash_attn_interface")
for n in ("_flash_attn_varlen_backward", "_flash_attn_varlen_forward", "flash_attn_func", "flash_attn_varlen_func", "flash_attn_varlen_kvpacked_func", "flash_attn_with_kvcache"):
    setattr(fai, n, lambda *a, **k: None)
fa.flash_attn_interface = fai
layers = make("flash_attn.layers", package=True)
rotary = make("flash_attn.layers.rotary")
for n in ("apply_rotary_emb", "RotaryEmbedding"):
    setattr(rotary, n, lambda *a, **k: None)
modules = make("flash_attn.modules", package=True)
mha = make("flash_attn.modules.mha")
mha.flash_attn_varlen_kvpacked_func = lambda *a, **k: None
ops = make("flash_attn.ops", package=True)
triton = make("flash_attn.ops.triton", package=True)
ln = make("flash_attn.ops.triton.layer_norm")
ln.layer_norm_fn = lambda *a, **k: None
for name, mod in {
    "flash_attn": fa, "flash_attn.bert_padding": bert, "flash_attn.flash_attn_interface": fai,
    "flash_attn.layers": layers, "flash_attn.layers.rotary": rotary, "flash_attn.modules": modules,
    "flash_attn.modules.mha": mha, "flash_attn.ops": ops, "flash_attn.ops.triton": triton,
    "flash_attn.ops.triton.layer_norm": ln,
}.items():
    sys.modules[name] = mod

from nanotron.npu.patches import starcoder2_config as p69
p69.apply()
from nanotron.config.config import get_config_from_file
config = get_config_from_file("examples/npu/v5_starcoder2.yaml")
from nanotron.models.starcoder2 import Starcoder2ForTraining
payload = {
    "is_applied": p69.is_applied(),
    "num_key_value_heads": config.model.model_config.num_key_value_heads,
    "model_class": Starcoder2ForTraining.__name__,
    "is_subclass": any(base.__name__ == "NanotronModel" for base in Starcoder2ForTraining.__mro__),
}
print("STARCODER2_MODEL_PROBE " + json.dumps(payload))
"""
    env = dict(os.environ)
    env["NANOTRON_DEVICE"] = "npu"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, f"probe failed:\n{proc.stdout}\n{proc.stderr}"
    line = next(line for line in proc.stdout.splitlines() if line.startswith("STARCODER2_MODEL_PROBE"))
    payload = json.loads(line.split(" ", 1)[1])
    assert payload["is_applied"] is True, payload
    assert payload["num_key_value_heads"] == 1, payload
    assert payload["model_class"] == "Starcoder2ForTraining", payload
    assert payload["is_subclass"] is True, payload


@pytest.mark.cpu
def test_p70_registered():
    """P70 registered / enabled / has applier + fingerprint matches live starcoder2.py."""
    from nanotron.npu import fingerprint, registry

    spec = registry.get("P70")
    assert spec is not None and isinstance(spec, registry.PatchSpec)
    assert spec.enabled and spec.kind == "REPL"
    assert spec.upstream_fingerprint
    ok, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
    assert ok, detail
