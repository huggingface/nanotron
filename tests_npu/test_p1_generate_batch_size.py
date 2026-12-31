"""P68 -- the ``max_micro_batch_size`` override for the official generation entry point
(``nanotron.npu.patches.generation``).

Why this file exists
--------------------
Upstream ``run_generate.py:186`` **hard-codes** ``max_micro_batch_size=2`` in the ``decode_text(...)``
branch, while ``get_args()`` (``run_generate.py:60-68``) has **no** CLI flag to change it; the
``decode_tokenized`` branch (``:226``, batch=1) is only taken when ``AutoTokenizer is None``
(``:157``). So **going through the official entry point never reaches batch=1**, inevitably hitting the
batch>1 axis bug at ``decode.py:314`` (scrambled output).

Zero upstream diff is a hard constraint, so the compensation lives on the NPU side:
``nanotron.npu.generate_entry`` parses the NPU-only flag ``--max-micro-batch-size`` and **strips it from
argv**, writing the validated value into ``NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE``; registry entry
**P68** installs a thin wrapper on ``nanotron.generation.decode.decode_text`` that only overrides the
``max_micro_batch_size`` kwarg when that env var is present and valid.

Contracts pinned by this file
-----------------------------
=======================================================  ======  =========================================
Test                                                     marker  What is asserted
=======================================================  ======  =========================================
``test_registry_entry_is_a_wrap_without_fingerprint``   cpu     P68 = WRAP / enabled / no fingerprint (zero
                                                                 copy) / applier placement / classified as
                                                                 model-conditional
``test_applier_module_is_torch_free``                   cpu     import time pulls neither torch / torch_npu
                                                                 nor the target module
``test_apply_refuses_without_opt_in``                   cpu     without opt-in => ``PatchError`` and the
                                                                 target symbol is untouched
``test_apply_fails_fast_when_target_lacks_the_param``   cpu     upstream signature lost that param => fail
                                                                 fast at install time
``test_apply_is_idempotent_and_is_applied_reports_truth`` cpu    a second apply does not stack;
                                                                 ``is_applied`` reports the truth
``test_wrapper_overrides_only_max_micro_batch_size``    cpu     **only** that one kwarg is rewritten, all
                                                                 other arguments are forwarded verbatim
``test_wrapper_passes_through_untouched_when_env_absent`` cpu    env var unset => ``*args``/``**kwargs``
                                                                 passed through unchanged
``test_wrapper_refuses_illegal_env_value``              cpu     0 / negative / non-integer => ``PatchError``,
                                                                 no silent fallback
``test_wrapper_reads_env_at_call_time``                 cpu     the env var is read at call time (not
                                                                 install time)
``test_wrapper_requires_opt_in_at_call_time``           cpu     the call window is guarded by opt-in too
``test_wrapper_records_hit``                            cpu     ``coverage.record_hit("P68")`` increments
``test_wrapper_preserves_generator_laziness``           cpu     the wrapper does not consume the generator
                                                                 (lazy semantics unchanged)
``test_wrapper_accepts_positional_max_micro_batch_size`` cpu    the positional form is overridden too
``test_decode_tokenized_is_never_touched``              cpu     ``decode_tokenized`` remains the upstream
                                                                 object
``test_entry_env_var_is_the_one_the_wrapper_reads``     cpu     the variable exported by the entry point ==
                                                                 the one the wrapper reads
=======================================================  ======  =========================================

Preconditions
-------------
* every test carries the registered ``cpu`` marker; **bootstrap is not activated**, no NPU is used and no
  generation is run;
* the target module is served by a **stand-in module** in ``sys.modules``
  (``importlib.import_module`` returns it on a ``sys.modules`` hit), so
  ``nanotron.generation.decode`` / ``torch`` / ``flash_attn`` are **never really imported**;
  ``monkeypatch.setitem`` guarantees automatic restore at teardown.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
APPLIER_SOURCE = REPO_ROOT / "src" / "nanotron" / "npu" / "patches" / "generation.py"

#: Key of the stand-in module in ``sys.modules`` -- must equal the applier's ``TARGET_MODULE`` verbatim.
TARGET_MODULE_KEY = "nanotron.generation.decode"
TARGET_SYMBOL = "decode_text"


class _Recorded(Exception):
    """Sentinel: never raised, only used to make the fake signature explicit."""


def _make_fake_decode_module(*, with_param: bool = True) -> "tuple[types.ModuleType, Dict[str, Any]]":
    """A stand-in ``nanotron.generation.decode`` that records the arguments each call actually received.

    ``decode_text`` is deliberately written as a **generator function** (upstream is a ``@torch.inference_mode()``
    decorated generator function), so "the wrapper must not consume the generator" can be asserted for real.
    """
    module = types.ModuleType(TARGET_MODULE_KEY)
    seen: Dict[str, Any] = {"calls": [], "started": []}

    if with_param:

        def decode_text(
            input_iter,
            tokenizer,
            model,
            parallel_context,
            generation_config,
            tokenizer_config,
            max_micro_batch_size: int,
            max_new_tokens: int,
            is_bench: bool = False,
            logits_are_batch_first: bool = True,
        ):
            seen["calls"].append(
                {
                    "args": (input_iter, tokenizer, model, parallel_context, generation_config, tokenizer_config),
                    "kwargs": {
                        "max_micro_batch_size": max_micro_batch_size,
                        "max_new_tokens": max_new_tokens,
                        "is_bench": is_bench,
                        "logits_are_batch_first": logits_are_batch_first,
                    },
                }
            )
            seen["started"].append(max_micro_batch_size)
            yield ("row", max_micro_batch_size)

    else:

        def decode_text(input_iter, tokenizer):  # pragma: no cover - only for the "missing param" branch
            yield input_iter

    module.decode_text = decode_text  # type: ignore[attr-defined]

    def decode_tokenized(*args, **kwargs):  # pragma: no cover - only for the "never touched" assertion
        raise AssertionError("decode_tokenized must never be wrapped or called by this entry")

    module.decode_tokenized = decode_tokenized  # type: ignore[attr-defined]
    return module, seen


@pytest.fixture
def fake_decode(monkeypatch):
    """Install the stand-in module into ``sys.modules`` (auto-restored at teardown) and clear the applier's audit
    dict."""
    from nanotron.npu.patches import generation as npu_generation

    module, seen = _make_fake_decode_module()
    monkeypatch.setitem(sys.modules, TARGET_MODULE_KEY, module)
    npu_generation.UPSTREAM_TARGETS.clear()
    yield module, seen
    npu_generation.UPSTREAM_TARGETS.clear()


def _call_kwargs(**overrides: Any) -> Dict[str, Any]:
    """The call shape of ``run_generate.py:180-190`` (all keyword args, ``max_micro_batch_size=2``)."""
    kwargs: Dict[str, Any] = {
        "input_iter": object(),
        "tokenizer": object(),
        "model": object(),
        "parallel_context": object(),
        "generation_config": object(),
        "tokenizer_config": object(),
        "max_micro_batch_size": 2,
        "max_new_tokens": 32,
        "is_bench": False,
    }
    kwargs.update(overrides)
    return kwargs


# --------------------------------------------------------------------------- #
# registry / module shape
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_registry_entry_is_a_wrap_without_fingerprint():
    """P68 is a **WRAP** (zero copy => no drift surface => no ``upstream_fingerprint`` needed)."""
    from nanotron.npu import coverage, registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    spec = registry.get("P68")
    assert spec is not None, "P68 is not registered"
    assert isinstance(spec, registry.PatchSpec)
    assert spec.kind == "WRAP", spec.kind
    assert spec.enabled is True
    assert spec.target == "generation/decode.py::decode_text", spec.target
    assert spec.upstream_fingerprint is None, "a WRAP entry must not pin a REPL fingerprint"
    assert spec.condition == registry.CONDITION_NPU

    assert APPLIER_MODULES["P68"] == "nanotron.npu.patches.generation"
    assert applier_module_name("P68") == "nanotron.npu.patches.generation"

    # Classification: protects only the generation path, and the training path never calls decode_text =>
    # model-conditional.
    assert "P68" in coverage.MODEL_CONDITIONAL_IDS
    assert "P68" not in coverage.TRAINING_PATH_IDS
    assert coverage._classification("P68") == "model-conditional"
    assert registry.validate() == []


@pytest.mark.cpu
def test_applier_module_is_torch_free():
    """The applier module pulls neither torch / torch_npu at import time, nor the target module (subprocess probe)."""
    tree = ast.parse(APPLIER_SOURCE.read_text(encoding="utf-8"), filename=str(APPLIER_SOURCE))
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        roots = {alias.name.split(".")[0] for alias in node.names}
        if isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
        assert not (roots & {"torch", "torch_npu"}), f"import time must not import torch / torch_npu: {ast.dump(node)}"
        # The target module (``nanotron.generation``) must be imported **lazily** -- only apply() imports it.
        modules = {alias.name for alias in node.names}
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        assert not any(
            name.startswith("nanotron.generation") for name in modules
        ), f"the target module must be imported lazily by apply(), not pulled in at import time: {ast.dump(node)}"

    probe = (
        "import sys, json; import nanotron.npu.patches.generation as g; "
        "print('SENTINEL', json.dumps({"
        "'torch': 'torch' in sys.modules, "
        "'torch_npu': 'torch_npu' in sys.modules, "
        "'target': 'nanotron.generation.decode' in sys.modules, "
        "'patch_id': g.PATCH_ID, 'env': g.OVERRIDE_ENV_VAR, 'param': g.OVERRIDE_PARAM}))"
    )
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
    assert proc.returncode == 0, f"probe failed: {proc.stdout}\n{proc.stderr}"
    line = next(line for line in proc.stdout.splitlines() if line.startswith("SENTINEL"))
    import json

    payload = json.loads(line.split(" ", 1)[1])
    assert payload["torch"] is False, payload
    assert payload["torch_npu"] is False, payload
    assert payload["target"] is False, payload
    assert payload["patch_id"] == "P68"
    assert payload["param"] == "max_micro_batch_size"


# --------------------------------------------------------------------------- #
# apply() guards / fail-fast / idempotency
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_apply_refuses_without_opt_in(monkeypatch, fake_decode):
    """Without an explicit opt-in => ``PatchError``, the target symbol stays the upstream object (zero side
    effects)."""
    from nanotron.npu.patches import PatchError
    from nanotron.npu.patches import generation as npu_generation

    module, _ = fake_decode
    original = module.decode_text
    monkeypatch.setenv("NANOTRON_DEVICE", "cuda")

    with pytest.raises(PatchError) as excinfo:
        npu_generation.apply()
    assert "NANOTRON_DEVICE" in str(excinfo.value)
    assert module.decode_text is original, "without opt-in no symbol may be replaced"
    assert npu_generation.UPSTREAM_TARGETS == {}
    assert npu_generation.is_applied() is False


@pytest.mark.cpu
def test_apply_fails_fast_when_target_lacks_the_param(monkeypatch):
    """Upstream signature no longer declares ``max_micro_batch_size`` => fail fast **at install time** (never
    install a useless wrapper)."""
    from nanotron.npu.patches import PatchError
    from nanotron.npu.patches import generation as npu_generation

    module, _ = _make_fake_decode_module(with_param=False)
    monkeypatch.setitem(sys.modules, TARGET_MODULE_KEY, module)
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    npu_generation.UPSTREAM_TARGETS.clear()

    with pytest.raises(PatchError) as excinfo:
        npu_generation.apply()
    assert "max_micro_batch_size" in str(excinfo.value)
    assert npu_generation.UPSTREAM_TARGETS == {}


@pytest.mark.cpu
def test_apply_is_idempotent_and_is_applied_reports_truth(monkeypatch, fake_decode):
    """A second ``apply()`` does not stack wrappers; ``is_applied()`` honestly reflects the target symbol."""
    from nanotron.npu.patches import generation as npu_generation

    module, _ = fake_decode
    original = module.decode_text
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")

    assert npu_generation.is_applied() is False
    npu_generation.apply()
    wrapper = module.decode_text
    assert wrapper is not original
    assert getattr(wrapper, "__nanotron_npu_patch__", None) == "P68"
    assert npu_generation.UPSTREAM_TARGETS["P68"] is original
    assert npu_generation.is_applied() is True

    npu_generation.apply()
    assert module.decode_text is wrapper, "a second apply must not wrap another layer"
    assert npu_generation.is_applied("P68") is True
    assert npu_generation.is_applied("P01") is False, "an unknown id must honestly return False"


# --------------------------------------------------------------------------- #
# wrapper semantics
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_wrapper_overrides_only_max_micro_batch_size(monkeypatch, fake_decode):
    """Env var present and valid => **only** ``max_micro_batch_size`` is overridden, all other args are
    forwarded verbatim.

    This is the test pointed at by the ``test`` pointer of registry entry P68.
    """
    from nanotron.npu.patches import generation as npu_generation

    module, seen = fake_decode
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setenv(npu_generation.OVERRIDE_ENV_VAR, "1")
    npu_generation.apply()

    kwargs = _call_kwargs()
    positional = (kwargs.pop("input_iter"), kwargs.pop("tokenizer"), kwargs.pop("model"))
    result = module.decode_text(*positional, **kwargs)
    rows = list(result)

    assert len(seen["calls"]) == 1, seen
    call = seen["calls"][0]
    assert (
        call["kwargs"]["max_micro_batch_size"] == 1
    ), "must be overridden with the env-var value (not upstream's hard-coded 2)"
    # Not a single byte of the other kwargs is touched.
    assert call["kwargs"]["max_new_tokens"] == 32
    assert call["kwargs"]["is_bench"] is False
    assert (
        call["kwargs"]["logits_are_batch_first"] is True
    ), "the default bound by apply_defaults must not be rewritten"
    # Positional args arrive unchanged (object identity).
    assert call["args"][:3] == positional
    assert rows == [("row", 1)], rows


@pytest.mark.cpu
def test_wrapper_passes_through_untouched_when_env_absent(monkeypatch, fake_decode):
    """Env var unset => ``*args`` / ``**kwargs`` are passed through **unchanged** (zero behaviour change, upstream's
    2 still applies)."""
    from nanotron.npu.patches import generation as npu_generation

    module, seen = fake_decode
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.delenv(npu_generation.OVERRIDE_ENV_VAR, raising=False)
    npu_generation.apply()

    kwargs = _call_kwargs()
    positional = (kwargs.pop("input_iter"), kwargs.pop("tokenizer"), kwargs.pop("model"))
    rows = list(module.decode_text(*positional, **kwargs))

    assert len(seen["calls"]) == 1, seen
    call = seen["calls"][0]
    assert (
        call["kwargs"]["max_micro_batch_size"] == 2
    ), "with the env var unset, the upstream hard-coded value must apply unchanged"
    assert call["kwargs"]["max_new_tokens"] == 32
    assert rows == [("row", 2)], rows


@pytest.mark.cpu
@pytest.mark.parametrize("raw", ["0", "-1", "abc", "2.0", "2_0", " 1 1 "])
def test_wrapper_refuses_illegal_env_value(monkeypatch, fake_decode, raw):
    """Env var present but invalid => ``PatchError``, **never silently falling back** to the upstream value."""
    from nanotron.npu.patches import PatchError
    from nanotron.npu.patches import generation as npu_generation

    module, seen = fake_decode
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setenv(npu_generation.OVERRIDE_ENV_VAR, raw)
    npu_generation.apply()

    kwargs = _call_kwargs()
    positional = (kwargs.pop("input_iter"), kwargs.pop("tokenizer"), kwargs.pop("model"))
    with pytest.raises(PatchError) as excinfo:
        module.decode_text(*positional, **kwargs)
    assert npu_generation.OVERRIDE_ENV_VAR in str(excinfo.value)
    assert seen["calls"] == [], "an illegal value must not forward the call upstream (no silent fallback)"


@pytest.mark.cpu
def test_wrapper_reads_env_at_call_time(monkeypatch, fake_decode):
    """The env var is read **at call time** (not install time): two calls through the same wrapper can override
    differently."""
    from nanotron.npu.patches import generation as npu_generation

    module, seen = fake_decode
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.delenv(npu_generation.OVERRIDE_ENV_VAR, raising=False)
    npu_generation.apply()

    def _run() -> int:
        kwargs = _call_kwargs()
        positional = (kwargs.pop("input_iter"), kwargs.pop("tokenizer"), kwargs.pop("model"))
        list(module.decode_text(*positional, **kwargs))
        return seen["calls"][-1]["kwargs"]["max_micro_batch_size"]

    assert _run() == 2
    monkeypatch.setenv(npu_generation.OVERRIDE_ENV_VAR, "1")
    assert _run() == 1
    monkeypatch.setenv(npu_generation.OVERRIDE_ENV_VAR, "8")
    assert _run() == 8
    monkeypatch.delenv(npu_generation.OVERRIDE_ENV_VAR)
    assert _run() == 2


@pytest.mark.cpu
def test_wrapper_requires_opt_in_at_call_time(monkeypatch, fake_decode):
    """The call window is guarded by opt-in as well (consistent with the existing shim / patch discipline)."""
    from nanotron.npu.patches import PatchError
    from nanotron.npu.patches import generation as npu_generation

    module, seen = fake_decode
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    npu_generation.apply()

    monkeypatch.setenv("NANOTRON_DEVICE", "cpu")
    kwargs = _call_kwargs()
    positional = (kwargs.pop("input_iter"), kwargs.pop("tokenizer"), kwargs.pop("model"))
    with pytest.raises(PatchError):
        module.decode_text(*positional, **kwargs)
    assert seen["calls"] == []


@pytest.mark.cpu
def test_wrapper_records_hit(monkeypatch, fake_decode):
    """``coverage.record_hit("P68")`` inside the wrapper increments (consistent with existing entries)."""
    from nanotron.npu import coverage
    from nanotron.npu.patches import generation as npu_generation

    module, _ = fake_decode
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setenv(npu_generation.OVERRIDE_ENV_VAR, "1")
    npu_generation.apply()

    coverage.reset_hits()
    try:
        kwargs = _call_kwargs()
        positional = (kwargs.pop("input_iter"), kwargs.pop("tokenizer"), kwargs.pop("model"))
        list(module.decode_text(*positional, **kwargs))
        assert coverage.get_hits().get("P68") == 1, coverage.get_hits()
    finally:
        coverage.reset_hits()


@pytest.mark.cpu
def test_wrapper_preserves_generator_laziness(monkeypatch, fake_decode):
    """The wrapper is a **plain function** returning the upstream generator itself: calling it does not consume the
    generator (lazy semantics unchanged)."""
    from nanotron.npu.patches import generation as npu_generation

    module, seen = fake_decode
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setenv(npu_generation.OVERRIDE_ENV_VAR, "1")
    npu_generation.apply()

    kwargs = _call_kwargs()
    positional = (kwargs.pop("input_iter"), kwargs.pop("tokenizer"), kwargs.pop("model"))
    generator = module.decode_text(*positional, **kwargs)

    assert seen["started"] == [], "merely calling the wrapper must not start the generator body"
    assert next(generator) == ("row", 1)
    assert seen["started"] == [1], "the override value must be visible when the generator body really runs"


@pytest.mark.cpu
def test_wrapper_accepts_positional_max_micro_batch_size(monkeypatch, fake_decode):
    """When ``max_micro_batch_size`` is passed **positionally** it is overridden too (bind covers both call shapes)."""
    from nanotron.npu.patches import generation as npu_generation

    module, seen = fake_decode
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setenv(npu_generation.OVERRIDE_ENV_VAR, "1")
    npu_generation.apply()

    positional = (object(), object(), object(), object(), object(), object(), 2, 32)
    rows = list(module.decode_text(*positional))

    assert seen["calls"][-1]["kwargs"]["max_micro_batch_size"] == 1
    assert seen["calls"][-1]["kwargs"]["max_new_tokens"] == 32
    assert rows == [("row", 1)], rows


@pytest.mark.cpu
def test_decode_tokenized_is_never_touched(monkeypatch, fake_decode):
    """``decode_tokenized`` stays the upstream object (hard constraint: only ``decode_text`` is wrapped)."""
    from nanotron.npu.patches import generation as npu_generation

    module, _ = fake_decode
    original_tokenized = module.decode_tokenized
    monkeypatch.setenv("NANOTRON_DEVICE", "npu")
    monkeypatch.setenv(npu_generation.OVERRIDE_ENV_VAR, "1")
    npu_generation.apply()

    assert module.decode_tokenized is original_tokenized


@pytest.mark.cpu
def test_entry_env_var_is_the_one_the_wrapper_reads(monkeypatch):
    """Cross-module contract: the variable name exported by the entry point == the one the wrapper reads, and it is
    wired end to end."""
    from nanotron.npu import generate_entry
    from nanotron.npu.patches import generation as npu_generation

    assert generate_entry.MAX_MICRO_BATCH_SIZE_ENV_VAR == npu_generation.OVERRIDE_ENV_VAR
    assert generate_entry.MAX_MICRO_BATCH_SIZE_OPTION == npu_generation.OVERRIDE_PARAM

    monkeypatch.delenv(npu_generation.OVERRIDE_ENV_VAR, raising=False)
    assert npu_generation.read_override() is None

    assert generate_entry.export_max_micro_batch_size({generate_entry.MAX_MICRO_BATCH_SIZE_OPTION: "1"}) == 1
    assert (
        npu_generation.read_override() == 1
    ), "the value exported by the entry point must be readable by the wrapper (end to end)"


@pytest.mark.cpu
def test_read_override_treats_blank_as_unset(monkeypatch):
    """Empty string / whitespace only = not requested (same as "unset"), no error raised."""
    from nanotron.npu.patches import generation as npu_generation

    for raw in ("", "   "):
        monkeypatch.setenv(npu_generation.OVERRIDE_ENV_VAR, raw)
        assert npu_generation.read_override() is None, raw

    monkeypatch.setenv(npu_generation.OVERRIDE_ENV_VAR, " 3 ")
    assert npu_generation.read_override() == 3


@pytest.mark.cpu
def test_upstream_generate_script_is_not_modified():
    """``generation/decode.py`` is byte-for-byte unchanged; ``run_generate.py`` may only have the top scheme-A hook."""
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "diff", "--name-only", "a1d47c7e", "--", "src/nanotron/generation/decode.py"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:  # pragma: no cover - not a git checkout
        pytest.skip(f"not a git checkout: {proc.stderr.strip()}")
    assert (
        proc.stdout.strip() == ""
    ), f"src/nanotron/generation/decode.py must have zero changes, observed: {proc.stdout}"

    # run_generate.py may only gain the top NANOTRON_DEVICE=npu activation hook (scheme A); no other line may change.
    diff = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "diff", "a1d47c7e", "--", "run_generate.py"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if diff.returncode != 0:  # pragma: no cover - not a git checkout
        pytest.skip(f"not a git checkout: {diff.stderr.strip()}")
    hook_lines = [line for line in diff.stdout.splitlines() if line.startswith("+") and not line.startswith("+++")]
    removed_lines = [line for line in diff.stdout.splitlines() if line.startswith("-") and not line.startswith("---")]
    added = "\n".join(hook_lines)
    assert not removed_lines, f"run_generate.py must not delete/rewrite existing upstream lines: {removed_lines}"
    assert "NANOTRON_DEVICE" in added, f"run_generate.py lacks the scheme-A activation hook:\n{diff.stdout}"
    assert (
        "activate_for_generation" in added
    ), f"the run_generate.py hook must call activate_for_generation:\n{diff.stdout}"
