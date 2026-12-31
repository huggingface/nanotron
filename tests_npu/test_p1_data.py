"""W19 unit tests -- P36 / P37 / P38 / **P53** / P56 / P59 / **P60** of ``nanotron.data``.

Covered registry entries (``condition = NANOTRON_DEVICE==npu``)
--------------------------------------------------------------
==============================================  ==========  =========================================
Test                                            registry id What is asserted
==============================================  ==========  =========================================
``test_inner_generator_iterates_on_npu``        P36 + P53   the inner closure ``data_generator`` really
                                                            iterates (``next()`` several times) on NPU;
                                                            the ``torch.Generator(device="cuda")`` at
                                                            :134 is rewritten to ``"npu"`` **during
                                                            iteration**; P53 is outermost in the call
                                                            chain and every link is an enabled patch; the
                                                            scope is fully restored afterwards
``test_inner_generator_position_ids_on_npu``    P53         the ``use_position_ids=True`` branch
                                                            (:143/:149) also lands on NPU
``test_pin_memory_default_is_bound_and_resolved`` P37       when ``dataloader_pin_memory`` is not passed,
                                                            ``apply_defaults()`` really binds the default
                                                            ``True`` and it is resolved; an explicit
                                                            ``False`` is passed through unchanged
``test_p38_targets``                            P38         every target declared in ``P38_TARGETS`` has a
                                                            verdict (installed xor skipped); when it cannot
                                                            be imported (``datatrove`` missing here) it is
                                                            recorded in ``SKIPPED_TARGETS`` and the
                                                            applier-level ``is_applied`` is False
``test_p59_clm_process_equivalence``            P59         patched ``clm_process`` (via ``tokenizer(...)``)
                                                            and the upstream body (via
                                                            ``batch_encode_plus``) produce **element-wise
                                                            identical** ``{"input_ids": [[...]]}`` from the
                                                            same fake tokenizer / raw dataset; the rebind
                                                            lands on ``nanotron.data.processing`` and
                                                            ``nanotron.data``
``test_p60_kwarg_alias_is_forwarded``           P60         ``consumed_train_samples_stage=`` is accepted and
                                                            **forwarded verbatim** to the upstream parameter
                                                            ``consumed_train_samples`` (the
                                                            ``SkipBatchSampler`` ``skip_batches`` is the
                                                            evidence); the canonical name has zero extra
                                                            behaviour; passing both does not silently drop a
                                                            kwarg
``test_data_registry_audit``                    all applier every id declared by the applier is registered /
                                                            condition / applier / applied; the REPL
                                                            fingerprint matches the live source; **the P36
                                                            and P53 targets do not collide**
==============================================  ==========  =========================================

Preconditions
-------------
* requires a usable NPU with the NPU active backend (``NANOTRON_DEVICE=npu``).
* ``dummy_infinite_data_generator`` calls ``dist.get_rank(pp_pg / dp_pg / cp_pg)`` internally, so
  this file uses a **single-rank HCCL process group** (module-scoped fixture, destroyed on exit).
* **module import time touches neither torch / torch_npu / nanotron** (the id sets are derived
  lazily inside the tests).
"""


from __future__ import annotations

import os
import socket
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest

APPLIER_MODULE = "nanotron.npu.patches.data"


def _module_patch_ids() -> Tuple[str, ...]:
    """Registry ids covered by this file -- **derived** from the ``PATCH_IDS`` the applier module declares.

    Root-cause fix: this used to be a hard-coded ``("P36", "P37", "P38", "P53")`` snapshot, so when the
    applier module added an id (e.g. P56 / P59) the audit test silently stopped covering it with no
    failure hint. Now that it is derived, "which ids the applier declares" and "which ids the audit
    test checks" always agree.
    """
    from nanotron.npu.patches import data as npu_data

    return tuple(npu_data.PATCH_IDS)


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    try:
        import torch

        return bool(getattr(torch, "npu", None) is not None and torch.npu.is_available())
    except Exception:
        return False


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def npu_pg():
    """Single-rank HCCL process group (``dummy_infinite_data_generator`` needs rank / size)."""
    if not _npu_available():
        pytest.skip("NPU unavailable (torch_npu cannot be imported or torch.npu.is_available() is False)")

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(_free_port()))

    from nanotron.npu import bootstrap

    bootstrap.install()  # sanctioned activation (same entry point as conftest.require_npu, idempotent)

    import nanotron.distributed as dist
    import torch.distributed as torch_dist

    initialized_here = not torch_dist.is_initialized()
    if initialized_here:
        dist.initialize_torch_distributed()
    pg = dist.new_group(ranks=[0], backend=dist.get_backend())
    try:
        yield pg
    finally:
        if initialized_here:
            torch_dist.destroy_process_group()


def _fake_parallel_context(pg):
    """``dummy_infinite_data_generator`` / ``get_train_dataloader`` only use dp_pg / pp_pg."""
    return SimpleNamespace(dp_pg=pg, pp_pg=pg, tp_pg=pg, world_pg=pg)


def _wrapper_marked(obj, patch_id: str, limit: int = 16):
    """Walk the wrapper chain to the layer stamped with ``patch_id`` (returns ``None`` if not found)."""
    current = obj
    for _ in range(limit):
        if current is None:
            return None
        if getattr(current, "__nanotron_npu_patch__", None) == patch_id:
            return current
        current = getattr(current, "__nanotron_npu_wrapped__", None)
    return None


@pytest.mark.npu
def test_inner_generator_iterates_on_npu(npu_pg):
    """P36 + P53: the inner closure really runs on NPU during ``next()``, and the Generator at :134 is rewritten."""
    import nanotron.data.dataloader as dataloader
    import torch
    from nanotron.npu.patches import data as npu_data
    from nanotron.npu.patches._torch_proxy import assert_restored, get_engine, torch_identity_baseline

    assert npu_data.is_applied("P36"), "P36 is not applied"
    assert npu_data.is_applied("P53"), "P53 is not applied"

    live = dataloader.dummy_infinite_data_generator
    chain = npu_data._chain_marks(live)
    # Root-cause fix: no longer assert "exactly the two entries P53 -> P36 in this order" (a snapshot);
    # instead two invariants:
    #   (1) this file's id (P53) must be **outermost** in the call chain (it wraps P36's wrapper);
    #   (2) every id on the chain must be an enabled patch in the registry (no ghost ids).
    assert chain, "dummy_infinite_data_generator carries no NPU wrapper mark at all"
    assert chain[0] == "P53", f"P53 must be outermost in the call chain (outer -> inner closure), observed {chain}"
    from nanotron.npu import registry as npu_registry

    enabled_ids = {spec.id for spec in npu_registry.enabled_patches()}
    assert (
        set(chain) <= enabled_ids
    ), f"the call chain contains ids that are not enabled patches: {sorted(set(chain) - enabled_ids)} (chain={chain})"
    assert "P36" in chain, f"P53 must not displace P36 (P36 must still be on the chain), observed {chain}"

    parallel_context = _fake_parallel_context(npu_pg)
    factory = dataloader.dummy_infinite_data_generator(
        micro_batch_size=2,
        sequence_length=8,
        input_pp_rank=0,
        output_pp_rank=0,
        vocab_size=32,
        seed=1234,
        parallel_context=parallel_context,
        use_position_ids=False,
        cp_pg=npu_pg,
    )
    assert callable(factory), "P53 must return a callable"
    assert getattr(factory, "__nanotron_npu_patch__", None) == "P53", "P53 factory mark is missing"
    assert npu_data.UPSTREAM_TARGETS.get("P53") is not None, "P53 did not record the inner closure (UPSTREAM_TARGETS)"

    generator = factory()

    # Evidence: the ``torch.Generator(device="cuda")`` at :134 is rewritten **during iteration**.
    # The proxy caches wrapped torch attributes by name; clear the cache before installing the spy so
    # this next() goes through the spy.
    real_generator = torch.Generator
    seen = []

    def spy(*args, **kwargs):
        seen.append(dict(kwargs))
        return real_generator(*args, **kwargs)

    baseline = torch_identity_baseline()
    torch.Generator = spy
    get_engine().proxy()._npu_proxy_cache.pop("Generator", None)
    try:
        batches = [next(generator) for _ in range(3)]
    finally:
        torch.Generator = real_generator
        get_engine().proxy()._npu_proxy_cache.pop("Generator", None)

    assert seen, "no torch.Generator call observed during iteration (was :134 not executed?)"
    assert all(
        entry.get("device") == "npu" for entry in seen
    ), f"the torch.Generator(device=...) at :134 must be 'npu', observed {seen}"

    for index, batch in enumerate(batches):
        for key in ("input_ids", "input_mask", "label_ids", "label_mask"):
            tensor = batch[key]
            assert tensor.device.type == "npu", f"batch[{index}][{key}].device={tensor.device}"
            assert tuple(tensor.shape) == (2, 8), f"batch[{index}][{key}].shape={tuple(tensor.shape)}"
        assert batch["input_ids"].dtype == torch.long
        assert batch["input_mask"].dtype == torch.bool

    # Really iterating (not the same batch cached three times).
    assert not torch.equal(batches[0]["input_ids"], batches[1]["input_ids"]), "two next() calls returned the same data"
    assert int(batches[0]["input_ids"].max().item()) < 32

    evidence = assert_restored(dataloader, baseline)
    assert evidence["module_torch_is_torch"] and evidence["engine_depth"] == 0


@pytest.mark.npu
def test_inner_generator_position_ids_on_npu(npu_pg):
    """P53: the ``use_position_ids=True`` branch (:143 ``torch.full`` / :149 ``torch.arange``) also lands on NPU."""
    import nanotron.data.dataloader as dataloader
    import torch
    from nanotron.npu.patches import data as npu_data

    assert npu_data.is_applied("P53")

    parallel_context = _fake_parallel_context(npu_pg)
    factory = dataloader.dummy_infinite_data_generator(
        micro_batch_size=2,
        sequence_length=16,
        input_pp_rank=0,
        output_pp_rank=0,
        vocab_size=32,
        seed=7,
        parallel_context=parallel_context,
        use_position_ids=True,
        cp_pg=npu_pg,
    )
    batch = next(factory())
    assert "position_ids" in batch, f"position_ids missing: {sorted(batch)}"
    position_ids = batch["position_ids"]
    assert position_ids.device.type == "npu", f"position_ids.device={position_ids.device}"
    assert tuple(position_ids.shape) == (2, 16), f"position_ids.shape={tuple(position_ids.shape)}"
    assert position_ids.dtype == torch.long
    # The first sample is three documents of lengths [4, 6, 6] concatenated (:141 document_lengths).
    first = position_ids[0].tolist()
    assert first[:4] == [0, 1, 2, 3], f"the first document's position_ids should be 0..3, observed {first[:4]}"
    assert first[4:10] == [
        0,
        1,
        2,
        3,
        4,
        5,
    ], f"the second document's position_ids should be 0..5, observed {first[4:10]}"
    # The second sample is a single document [16].
    assert position_ids[1].tolist() == list(range(16))


@pytest.mark.npu
def test_pin_memory_default_is_bound_and_resolved(npu_pg):
    """P37: when ``dataloader_pin_memory`` is not passed, the default must be bound and resolved by
    ``apply_defaults()``."""
    import datasets
    from nanotron.data.dataloader import get_train_dataloader
    from nanotron.npu.patches import data as npu_data

    assert npu_data.is_applied("P37")
    # P60 (step 7b6) chains on top of P37 (P60 -> P37 -> upstream), so the "live module attribute" is no
    # longer P37's wrapper directly -- we must walk the wrapper chain to the P37 layer (same shape as
    # test_p1_trainer._wrapper_marked).
    wrapper = _wrapper_marked(get_train_dataloader, "P37")
    assert (
        wrapper is not None
    ), f"the P37 wrapper is not on get_train_dataloader's call chain: {npu_data._chain_marks(get_train_dataloader)}"
    upstream = npu_data.UPSTREAM_TARGETS["P37"]
    assert wrapper.__nanotron_npu_wrapped__ is upstream
    assert upstream.__module__ == "nanotron.data.dataloader"

    dataset = datasets.Dataset.from_dict({"input_ids": [[1, 2, 3, 4]] * 8})
    parallel_context = _fake_parallel_context(npu_pg)
    common = {
        "train_dataset": dataset,
        "sequence_length": 4,
        "parallel_context": parallel_context,
        "input_pp_rank": 0,
        "output_pp_rank": 0,
        "micro_batch_size": 2,
        "consumed_train_samples": 0,
        "dataloader_num_workers": 0,
        "seed_worker": 42,
        "use_position_ids": False,
    }

    # (a) dataloader_pin_memory not passed -- the default True must be bound (G-E).
    npu_data.COERCION_LOG.clear()
    loader = get_train_dataloader(**common)
    entry = npu_data.COERCION_LOG[-1]
    assert entry["patch"] == "P37"
    assert entry["requested"] is True, f"the default must be bound as True, observed {entry}"
    assert entry["explicit"] is False, "this call did not pass dataloader_pin_memory explicitly"
    assert entry["resolved"] == npu_data.is_pin_memory_supported()
    assert (
        loader.pin_memory == entry["resolved"]
    ), f"DataLoader.pin_memory={loader.pin_memory} does not match the resolved value {entry['resolved']}"

    # (b) an explicit False must be passed through as is (the wrapper never turns pin on out of nowhere).
    npu_data.COERCION_LOG.clear()
    loader_off = get_train_dataloader(dataloader_pin_memory=False, **common)
    entry_off = npu_data.COERCION_LOG[-1]
    assert entry_off["explicit"] is True
    assert entry_off["requested"] is False and entry_off["resolved"] is False
    assert loader_off.pin_memory is False

    # (c) when the force-probe is off, the default True must resolve to False (proving resolution really applies).
    import os as _os

    previous = _os.environ.get(npu_data.PIN_MEMORY_ENV_VAR)
    _os.environ[npu_data.PIN_MEMORY_ENV_VAR] = "0"
    try:
        npu_data.COERCION_LOG.clear()
        loader_forced = get_train_dataloader(**common)
        assert npu_data.COERCION_LOG[-1]["requested"] is True
        assert npu_data.COERCION_LOG[-1]["resolved"] is False
        assert loader_forced.pin_memory is False
    finally:
        if previous is None:
            _os.environ.pop(npu_data.PIN_MEMORY_ENV_VAR, None)
        else:
            _os.environ[npu_data.PIN_MEMORY_ENV_VAR] = previous


@pytest.mark.npu
def test_p38_targets(npu_pg):
    """P38: install the wrapper when the target is importable; record the skip reason honestly when
    ``datatrove`` is missing on this machine.

    The target set is **derived** from ``npu_data.P38_TARGETS`` (no longer two hard-coded strings);
    the invariant is "every target declared by P38 must have a verdict (installed xor skipped)".
    """
    import importlib

    from nanotron.npu.patches import data as npu_data

    skipped = npu_data.SKIPPED_TARGETS.get("P38", {})
    installed = npu_data.INSTALLED_TARGETS.get("P38", ())
    expected_targets = {f"{module_name}::{attribute}" for module_name, attribute in npu_data.P38_TARGETS}
    assert expected_targets, "P38 declares no target at all (did the applier table drift?)"
    assert set(skipped) | set(installed) == expected_targets, (
        f"every P38 target must have a verdict: installed={installed} skipped={skipped} "
        f"expected={sorted(expected_targets)}"
    )
    assert not (
        set(skipped) & set(installed)
    ), f"the same target is both installed and skipped: {sorted(set(skipped) & set(installed))}"

    # The applier-level is_applied must honestly reflect "is a wrapper really installed".
    assert npu_data.is_applied("P38") == bool(
        installed
    ), f"is_applied('P38')={npu_data.is_applied('P38')} but installed={installed}"

    if not installed:
        for target, reason in skipped.items():
            assert (
                "datatrove" in reason
            ), f"the skip reason for {target} should point at the optional dependency datatrove, observed {reason!r}"
        # The wrapper mechanism itself is proven end to end by P37 (same _make_pin_memory_wrapper).
        import inspect

        assert "apply_defaults" in inspect.getsource(npu_data._make_pin_memory_wrapper)
    else:
        for module_name, attribute in npu_data.P38_TARGETS:
            module = importlib.import_module(module_name)
            assert getattr(getattr(module, attribute), "__nanotron_npu_patch__", None) == "P38"


@pytest.mark.npu
def test_data_registry_audit(require_npu):
    """**Every** id declared by the applier module is registered / condition / applier / applied.

    The id set is derived from ``nanotron.npu.patches.data.PATCH_IDS`` (no longer four hard-coded
    entries); REPL entries additionally require the fingerprint to match the live upstream source.
    """
    from nanotron.npu import fingerprint, registry
    from nanotron.npu.patches import APPLIER_MODULES, applier_module_name

    patch_ids = _module_patch_ids()
    assert patch_ids, "the applier module declares no patch id"

    for patch_id in patch_ids:
        spec = registry.get(patch_id)
        assert spec is not None, f"{patch_id} is not registered"
        assert spec.condition == registry.CONDITION_NPU
        assert spec.enabled is True
        assert applier_module_name(patch_id) == APPLIER_MODULE
        assert APPLIER_MODULES[patch_id] == APPLIER_MODULE
        assert registry.is_applied(patch_id), f"{patch_id} is not applied"
        assert spec.kind in registry.PATCH_KINDS, f"{patch_id} kind={spec.kind!r} not in {registry.PATCH_KINDS}"
        if spec.kind == "REPL":
            assert spec.upstream_fingerprint, f"{patch_id} is a REPL and must pin upstream_fingerprint"
            matched, detail = fingerprint.check_pinned(spec.upstream_fingerprint)
            assert matched, f"{patch_id} fingerprint drift: {detail}"

    assert registry.get("P36").kind == "WRAP-PROXY"
    assert registry.get("P37").kind == "WRAP-COERCE"
    assert registry.get("P38").kind == "WRAP-COERCE"
    assert registry.get("P53").kind == "WRAP-PROXY"

    # v4.1 V4-06 G-D: P36 and P53 must be **different targets** (one id one target, no duplicate registration).
    assert registry.get("P36").target != registry.get("P53").target
    assert registry.get("P53").target.endswith("data_generator")
    assert registry.get("P36").target.endswith("dummy_infinite_data_generator")

    assert registry.validate() == []


# --------------------------------------------------------------------------- #
# P59 -- clm_process (REPL: transformers 5.12 removed batch_encode_plus)
# --------------------------------------------------------------------------- #


class _DualTokenizer:
    """A minimal tokenizer exposing both ``batch_encode_plus`` (upstream path) and ``__call__`` (P59 path).

    Both entry points return **element-wise identical** ``{"input_ids": [[...]]}`` and record which
    entry point was called, so the test can compute the upstream reference value and also prove the
    patched version really took the other statement.
    """

    def __init__(self, table: Dict[str, List[int]]) -> None:
        self._table = table
        self.calls: List[str] = []

    def _encode(self, texts, **kwargs: Any) -> Dict[str, List[List[int]]]:
        assert kwargs.get("return_attention_mask") is False, kwargs
        assert kwargs.get("return_token_type_ids") is False, kwargs
        return {"input_ids": [list(self._table[text]) for text in texts]}

    def batch_encode_plus(self, texts, **kwargs: Any) -> Dict[str, List[List[int]]]:
        self.calls.append("batch_encode_plus")
        return self._encode(texts, **kwargs)

    def __call__(self, texts, **kwargs: Any) -> Dict[str, List[List[int]]]:
        self.calls.append("__call__")
        return self._encode(texts, **kwargs)


@pytest.mark.npu
def test_p59_clm_process_equivalence(require_npu):
    """P59: patched ``clm_process`` and the upstream body produce element-wise identical ``input_ids``.

    Reference value = **upstream body** (``UPSTREAM_TARGETS["P59"]``) with a fake tokenizer that still
    exposes ``batch_encode_plus``; value under test = the installed ``clm_process`` with the same
    tokenizer (it can only take ``__call__``). Both must produce the same ``{"input_ids": [[...]]}``
    shape and chunking (``sequence_length + 1``, adjacent chunks overlap by 1 token).
    """
    import importlib

    import datasets
    import nanotron.data as data_pkg
    import nanotron.data.processing as processing_mod
    from nanotron.npu.patches import data as npu_data

    assert npu_data.is_applied("P59") is True, "P59 is not applied (bootstrap not activated?)"
    upstream = npu_data.UPSTREAM_TARGETS["P59"]
    assert upstream is not npu_data.npu_clm_process, "UPSTREAM_TARGETS must record the upstream object"
    assert getattr(npu_data.npu_clm_process, "__nanotron_npu_patch__", None) == "P59"

    # The rebind must land on `nanotron.data.processing` and on the `nanotron.data` re-export.
    assert processing_mod.clm_process is npu_data.npu_clm_process, "processing.clm_process is not rebound"
    assert data_pkg.clm_process is npu_data.npu_clm_process, "the nanotron.data re-export is not rebound"
    # Every rebind recorded by the applier must really point at the npu version (derived invariant, no pinned set).
    for rebound in npu_data.REBOUND_EXPORTS["P59"]:
        module_name, _, attribute = rebound.rpartition(".")
        module = importlib.import_module(module_name)
        assert getattr(module, attribute) is npu_data.npu_clm_process, f"{rebound} does not point at the npu version"

    sequence_length = 8
    texts = ["alpha beta", "gamma delta epsilon", "zeta"]
    # Deterministic token ids (no real tokenizer / network involved).
    table = {text: [index + 1 for index in range(10)] for text in texts}

    def _run(function, tokenizer):
        raw_dataset = datasets.Dataset.from_dict({"text": texts})
        # dataset_overwrite_cache=True -> load_from_cache_file=False: neither call touches the cache.
        return function(raw_dataset, tokenizer, "text", 1, True, sequence_length)

    reference_tokenizer = _DualTokenizer(table)
    patched_tokenizer = _DualTokenizer(table)

    reference = _run(upstream, reference_tokenizer)
    patched = _run(processing_mod.clm_process, patched_tokenizer)

    assert reference_tokenizer.calls == ["batch_encode_plus"], reference_tokenizer.calls
    assert patched_tokenizer.calls == ["__call__"], patched_tokenizer.calls

    assert patched.column_names == reference.column_names == ["input_ids"], (
        f"column names must match and only contain input_ids: reference={reference.column_names} "
        f"patched={patched.column_names}"
    )

    reference_rows = [list(row) for row in reference["input_ids"]]
    patched_rows = [list(row) for row in patched["input_ids"]]
    assert reference_rows, "the reference result is empty (not enough tokens to cut a chunk?)"
    assert patched_rows == reference_rows, f"patched differs from upstream: {patched_rows} != {reference_rows}"
    assert all(
        len(row) == sequence_length + 1 for row in patched_rows
    ), f"each chunk must be sequence_length+1={sequence_length + 1}: {[len(row) for row in patched_rows]}"
    # Adjacent chunks overlap by exactly 1 token (the semantics of upstream group_texts).
    for left, right in zip(patched_rows, patched_rows[1:]):
        assert left[-1] == right[0], f"adjacent chunks must overlap by 1 token: {left[-1]} vs {right[0]}"
    assert patched.features == reference.features, "Features must match"


# --------------------------------------------------------------------------- #
# P60 -- the kwarg alias of get_train_dataloader (WRAP-COERCE, chained on top of P37)
# --------------------------------------------------------------------------- #


@pytest.mark.npu
def test_p60_kwarg_alias_is_forwarded(npu_pg):
    """P60: ``consumed_train_samples_stage=`` is **accepted** and **forwarded verbatim** to the upstream parameter.

    Upstream defect #1 (two public files, also present on ``origin/main``, device-independent):
    ``run_train.py:170`` passes ``consumed_train_samples_stage=``, while
    ``src/nanotron/data/dataloader.py:276`` declares ``consumed_train_samples``.

    Proves "it is really forwarded" rather than "it merely did not raise": upstream ``get_sampler``
    only wraps the sampler into ``SkipBatchSampler(skip_batches=...)`` when
    ``consumed_train_samples > 0``, so the alias value 4 must become
    ``loader.sampler.skip_batches == 4``.
    """
    import datasets
    import nanotron.data.dataloader as dataloader_mod
    from nanotron.data.samplers import SkipBatchSampler
    from nanotron.npu.patches import data as npu_data

    assert npu_data.is_applied("P60") is True, "P60 is not applied (bootstrap not activated?)"

    chain = npu_data._chain_marks(dataloader_mod.get_train_dataloader)
    assert chain, "get_train_dataloader carries no NPU wrapper mark at all"
    assert chain[0] == "P60", f"P60 must be outermost in the call chain (it wraps P37's wrapper), observed {chain}"
    assert "P37" in chain, f"P60 must not displace P37 (P37 must still be on the chain), observed {chain}"
    from nanotron.npu import registry as npu_registry

    enabled_ids = {spec.id for spec in npu_registry.enabled_patches()}
    assert (
        set(chain) <= enabled_ids
    ), f"the call chain contains ids that are not enabled patches: {sorted(set(chain) - enabled_ids)}"

    dataset = datasets.Dataset.from_dict({"input_ids": [[1, 2, 3, 4]] * 8})
    common = {
        "train_dataset": dataset,
        "sequence_length": 4,
        "parallel_context": _fake_parallel_context(npu_pg),
        "input_pp_rank": 0,
        "output_pp_rank": 0,
        "micro_batch_size": 2,
        "dataloader_num_workers": 0,
        "seed_worker": 42,
        "use_position_ids": False,
    }

    # (a) the alias is accepted (no TypeError) and **forwarded verbatim** to the upstream parameter.
    npu_data.ALIAS_LOG.clear()
    loader = dataloader_mod.get_train_dataloader(consumed_train_samples_stage=4, **common)
    assert npu_data.ALIAS_LOG, "P60 recorded no renaming at all (alias not adapted?)"
    assert npu_data.ALIAS_LOG[-1]["patch"] == "P60"
    assert npu_data.ALIAS_LOG[-1]["renamed"] == [("consumed_train_samples_stage", "consumed_train_samples")]
    assert isinstance(
        loader.sampler, SkipBatchSampler
    ), f"the alias value must really reach upstream get_sampler, observed sampler={type(loader.sampler).__name__}"
    assert loader.sampler.skip_batches == 4, f"the forwarded value was altered: {loader.sampler.skip_batches}"

    # (b) the canonical name works as usual and produces **no** renaming record (zero extra behaviour).
    npu_data.ALIAS_LOG.clear()
    loader_canonical = dataloader_mod.get_train_dataloader(consumed_train_samples=0, **common)
    assert npu_data.ALIAS_LOG == [], f"a canonical-name call must not trigger alias rewriting: {npu_data.ALIAS_LOG}"
    assert not isinstance(loader_canonical.sampler, SkipBatchSampler)

    # (c) alias and canonical name together -> passed through as is, so upstream / P37's signature.bind
    #     errors out (never silently drop a kwarg).
    with pytest.raises(TypeError):
        dataloader_mod.get_train_dataloader(consumed_train_samples_stage=4, consumed_train_samples=0, **common)

    assert npu_registry.validate() == [], f"registry.validate() reported problems: {npu_registry.validate()}"
