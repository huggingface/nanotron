"""Auditable registry of every NPU shim and monkeypatch (D1 hard limit ②).

D1 requires that *every* behaviour change an NPU process receives is explicitly
registered so the set is auditable.  Each entry records:

* **target** -- the symbol being replaced / wrapped (``file::symbol``, a ``sys.modules``
  key, or a torch API);
* **kind** -- *how* it is applied (``REPL`` / ``WRAP`` / ``WRAP-PROXY`` / ``WRAP-COERCE`` /
  ``DICT-VALUE`` / ``ENV`` / ``GLOBAL-WRAP``);
* **condition** -- when it takes effect.  D1 ① pins this to ``NANOTRON_DEVICE==npu``
  for every entry: nothing is active on a CUDA/CPU process;
* **risk** -- what can go wrong (upstream drift, global blast radius, ...);
* **test** -- the ``tests_npu/`` case that proves it.

Design rules
------------
* This module is **torch-free** and never imports the patched modules: registering an
  entry must not have any side effect, so ``import nanotron`` stays side-effect free on
  CUDA/CPU (D1 ①, C2).
* An entry is only *applied* when ``enabled`` is true.  Entries that are registered but
  disabled (e.g. the two global torch patches, not enabled by default per v4.1 V4-05)
  carry a mandatory ``disabled_reason`` and can never be marked applied --
  :func:`validate` and :func:`mark_applied` enforce this.
* D1 ① also forbids import hooks (``sitecustomize`` / ``sys.meta_path`` /
  ``builtins.__import__``): this registry only *describes* patches, it never installs
  anything.
* A ``REPL`` entry **must** carry an ``upstream_fingerprint`` (v4.1 V4-08 / W11b): a REPL
  copies the upstream body, so a silent upstream change is the one failure mode an
  applier cannot detect.  :meth:`PatchSpec.__post_init__` refuses to build such an entry,
  :func:`validate` re-checks it, and :func:`nanotron.npu.bootstrap.selfcheck` compares the
  pinned value with the live source (``repl-fingerprint-match``, C7' / C17').  An AST
  mismatch fails fast; a blob-only mismatch (file changed, target AST unchanged) is a
  WARNING.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

from nanotron.npu import fingerprint as _fingerprint

__all__ = [
    "CONDITION_NPU",
    "PATCH_KINDS",
    "RegistryError",
    "PatchSpec",
    "ShimSpec",
    "register_patch",
    "register_shim",
    "dump",
    "dump_patches",
    "dump_shims",
    "get",
    "enabled_patches",
    "enabled_shims",
    "mark_applied",
    "is_applied",
    "applied_ids",
    "reset_applied",
    "mark_skipped",
    "is_skipped",
    "skipped_ids",
    "skipped_reasons",
    "reset_skipped",
    "validate",
    "format_table",
]


#: The only activation condition allowed by D1 ①.
CONDITION_NPU = "NANOTRON_DEVICE==npu"

#: How a patch is applied (plan §1.4 "three patch forms" + env / global variants).
#: ``WRAP`` = plain call wrapper that changes the *context* of the upstream call (e.g. the
#: autograd mode) without copying the body and without rewriting any argument -- P02 wraps
#: ``initial_sync`` in ``torch.no_grad()``.
PATCH_KINDS = ("REPL", "WRAP", "WRAP-PROXY", "WRAP-COERCE", "DICT-VALUE", "ENV", "GLOBAL-WRAP")


class RegistryError(RuntimeError):
    """A registry invariant was violated (duplicate id, disabled entry applied, ...)."""


def _require(entry_id: str, field_name: str, value: object) -> None:
    if value is None or (isinstance(value, str) and not value.strip()):
        raise RegistryError(f"registry entry {entry_id!r}: field {field_name!r} must be non-empty")


@dataclass(frozen=True)
class PatchSpec:
    """One monkeypatch: what is replaced, how, when, how risky, which test proves it."""

    id: str
    target: str
    kind: str
    summary: str
    risk: str
    test: str
    work_item: str
    condition: str = CONDITION_NPU
    enabled: bool = False
    disabled_reason: str = ""
    upstream_fingerprint: Optional[str] = None

    def __post_init__(self) -> None:
        for name in ("id", "target", "kind", "summary", "risk", "test", "work_item", "condition"):
            _require(self.id, name, getattr(self, name))
        if self.kind not in PATCH_KINDS:
            raise RegistryError(f"registry entry {self.id!r}: unknown kind {self.kind!r} (expected {PATCH_KINDS})")
        if self.condition != CONDITION_NPU:
            raise RegistryError(
                f"registry entry {self.id!r}: condition must be {CONDITION_NPU!r} (D1 ①), got {self.condition!r}"
            )
        if not self.enabled and not self.disabled_reason.strip():
            raise RegistryError(f"registry entry {self.id!r}: a disabled entry must carry a disabled_reason")
        if self.kind == "REPL":
            # v4.1 V4-08 / W11b: a REPL copies the upstream body, so an upstream change is
            # the one drift an applier cannot notice.  The fingerprint is mandatory and
            # must be parsable (bootstrap.selfcheck compares it with the live source).
            _require(self.id, "upstream_fingerprint", self.upstream_fingerprint)
            try:
                _fingerprint.parse(self.upstream_fingerprint)
            except _fingerprint.FingerprintError as exc:
                raise RegistryError(
                    f"registry entry {self.id!r}: upstream_fingerprint is not a valid "
                    f"{_fingerprint.FORMAT_VERSION} value: {exc}"
                ) from exc


@dataclass(frozen=True)
class ShimSpec:
    """One ``sys.modules`` shadow module (plan §1.3)."""

    id: str
    sys_modules_key: str
    provider: str
    symbols: Tuple[str, ...]
    risk: str
    test: str
    work_item: str
    condition: str = CONDITION_NPU
    enabled: bool = False
    disabled_reason: str = ""

    def __post_init__(self) -> None:
        for name in ("id", "sys_modules_key", "provider", "risk", "test", "work_item", "condition"):
            _require(self.id, name, getattr(self, name))
        if not self.symbols:
            raise RegistryError(f"registry entry {self.id!r}: symbols must be non-empty")
        if self.condition != CONDITION_NPU:
            raise RegistryError(
                f"registry entry {self.id!r}: condition must be {CONDITION_NPU!r} (D1 ①), got {self.condition!r}"
            )
        if not self.enabled and not self.disabled_reason.strip():
            raise RegistryError(f"registry entry {self.id!r}: a disabled entry must carry a disabled_reason")


Entry = Union[PatchSpec, ShimSpec]

_ENTRIES: "Dict[str, Entry]" = {}
_APPLIED: "Dict[str, bool]" = {}
#: ``id -> reason`` for entries that were *deliberately not* installed in this process
#: (W10: a shadow shim whose real package is importable is skipped, never overridden).
_SKIPPED: "Dict[str, str]" = {}


def _register(spec: Entry) -> Entry:
    if spec.id in _ENTRIES:
        raise RegistryError(f"duplicate registry id: {spec.id!r}")
    _ENTRIES[spec.id] = spec
    return spec


def register_patch(spec: PatchSpec) -> PatchSpec:
    """Register a monkeypatch entry (id must be unique)."""
    return _register(spec)  # type: ignore[return-value]


def register_shim(spec: ShimSpec) -> ShimSpec:
    """Register a ``sys.modules`` shadow-module entry (id and key must be unique)."""
    for other in _ENTRIES.values():
        if isinstance(other, ShimSpec) and other.sys_modules_key == spec.sys_modules_key:
            raise RegistryError(f"duplicate sys.modules key {spec.sys_modules_key!r} (already used by {other.id!r})")
    return _register(spec)  # type: ignore[return-value]


def dump() -> List[Entry]:
    """All registered entries (patches + shims) in registration order -- the audit view."""
    return list(_ENTRIES.values())


def dump_patches() -> List[PatchSpec]:
    return [entry for entry in _ENTRIES.values() if isinstance(entry, PatchSpec)]


def dump_shims() -> List[ShimSpec]:
    return [entry for entry in _ENTRIES.values() if isinstance(entry, ShimSpec)]


def get(entry_id: str) -> Optional[Entry]:
    return _ENTRIES.get(entry_id)


def enabled_patches() -> Tuple[PatchSpec, ...]:
    return tuple(entry for entry in _ENTRIES.values() if isinstance(entry, PatchSpec) and entry.enabled)


def enabled_shims() -> Tuple[ShimSpec, ...]:
    return tuple(entry for entry in _ENTRIES.values() if isinstance(entry, ShimSpec) and entry.enabled)


def mark_applied(*entry_ids: str) -> Tuple[str, ...]:
    """Record that an entry has been applied.  Disabled entries can never be applied."""
    for entry_id in entry_ids:
        spec = _ENTRIES.get(entry_id)
        if spec is None:
            raise RegistryError(f"cannot mark unknown registry id {entry_id!r} as applied")
        if not spec.enabled:
            raise RegistryError(
                f"registry entry {entry_id!r} is disabled ({spec.disabled_reason!r}) and must not be applied"
            )
        _APPLIED[entry_id] = True
    return applied_ids()


def is_applied(entry_id: str) -> bool:
    return bool(_APPLIED.get(entry_id, False))


def applied_ids() -> Tuple[str, ...]:
    """Ids of the entries that are actually in effect in this process, in registry order."""
    return tuple(entry_id for entry_id in _ENTRIES if _APPLIED.get(entry_id, False))


def reset_applied() -> None:
    """Forget every applied mark (test helper)."""
    _APPLIED.clear()


def mark_skipped(entry_id: str, reason: str) -> None:
    """Record that an entry was deliberately *not* installed in this process.

    Used by the W10 shim layer: a shadow module whose real package is importable must not
        be installed (plan §1.3 "do not override an existing real package"), so the entry stays registered but is
    neither applied nor counted as missing by
    :func:`nanotron.npu.bootstrap.selfcheck`.
    """
    spec = _ENTRIES.get(entry_id)
    if spec is None:
        raise RegistryError(f"cannot mark unknown registry id {entry_id!r} as skipped")
    if not reason or not reason.strip():
        raise RegistryError(f"registry entry {entry_id!r}: a skip needs a non-empty reason")
    _SKIPPED[entry_id] = reason


def is_skipped(entry_id: str) -> bool:
    return entry_id in _SKIPPED


def skipped_ids() -> Tuple[str, ...]:
    """Ids of the entries that were deliberately not installed, in registry order."""
    return tuple(entry_id for entry_id in _ENTRIES if entry_id in _SKIPPED)


def skipped_reasons() -> Dict[str, str]:
    """``id -> reason`` for every skipped entry (audit view)."""
    return {entry_id: _SKIPPED[entry_id] for entry_id in skipped_ids()}


def reset_skipped() -> None:
    """Forget every skip mark (test helper)."""
    _SKIPPED.clear()


def validate() -> List[str]:
    """Return the list of violated registry invariants (empty list == healthy).

    Purely registry-local (no disk / no import of the patched modules): the *live* source
    comparison belongs to :func:`nanotron.npu.bootstrap.selfcheck`
    (``repl-fingerprint-match``).  Here we only check that every ``REPL`` entry carries a
    well-formed ``upstream_fingerprint`` (v4.1 V4-08 / W11b, C7').
    """
    problems: List[str] = []
    seen_keys: Dict[str, str] = {}
    for spec in _ENTRIES.values():
        if spec.condition != CONDITION_NPU:
            problems.append(f"{spec.id}: condition {spec.condition!r} != {CONDITION_NPU!r} (D1 ①)")
        if not spec.enabled and not spec.disabled_reason.strip():
            problems.append(f"{spec.id}: disabled without a disabled_reason")
        if isinstance(spec, ShimSpec):
            if spec.sys_modules_key in seen_keys:
                problems.append(
                    f"{spec.id}: duplicate sys.modules key {spec.sys_modules_key!r} (also {seen_keys[spec.sys_modules_key]})"
                )
            seen_keys[spec.sys_modules_key] = spec.id
        elif spec.kind == "REPL":
            if not spec.upstream_fingerprint or not spec.upstream_fingerprint.strip():
                problems.append(f"{spec.id}: REPL entry without an upstream_fingerprint (v4.1 W11b)")
            else:
                try:
                    _fingerprint.parse(spec.upstream_fingerprint)
                except _fingerprint.FingerprintError as exc:
                    problems.append(f"{spec.id}: malformed upstream_fingerprint: {exc}")
    for entry_id in _APPLIED:
        spec = _ENTRIES.get(entry_id)
        if spec is None:
            problems.append(f"{entry_id}: marked applied but not registered")
        elif not spec.enabled:
            problems.append(f"{entry_id}: disabled entry marked applied ({spec.disabled_reason!r})")
    return problems


def format_table() -> str:
    """Human-readable audit export (id / kind / target / condition / status / risk / test)."""
    lines = [
        f"{'ID':<6} {'KIND':<12} {'STATUS':<10} {'CONDITION':<22} TARGET / RISK / TEST",
        "-" * 100,
    ]
    for spec in _ENTRIES.values():
        status = (
            "applied"
            if is_applied(spec.id)
            else ("skipped" if is_skipped(spec.id) else ("enabled" if spec.enabled else "disabled"))
        )
        if isinstance(spec, PatchSpec):
            kind = spec.kind
            target = spec.target
        else:
            kind = "SHIM"
            target = f"sys.modules[{spec.sys_modules_key!r}] -> {spec.provider}"
        detail = f"risk={spec.risk} | test={spec.test} | work_item={spec.work_item}"
        if isinstance(spec, PatchSpec) and spec.upstream_fingerprint:
            detail += f" | upstream_fingerprint={spec.upstream_fingerprint}"
        if not spec.enabled:
            detail += f" | disabled_reason={spec.disabled_reason}"
        if is_skipped(spec.id):
            detail += f" | skipped_reason={_SKIPPED[spec.id]}"
        lines.append(f"{spec.id:<6} {kind:<12} {status:<10} {spec.condition:<22} {target}")
        lines.append(f"{'':<6} {'':<12} {'':<10} {'':<22} {detail}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Registered entries (B0 skeleton).
#
# Only the two *global* torch patches are registered here, both **disabled**: they
# touch process-wide torch APIs.  v4.1 V4-05 replaced the old "awaiting user decision
# X-2 / X-3" status: they stay **not enabled by default** and are gated on a separate
# decision plus the §4 re-run obligation; the substitutes are a windowed
# ``torch.Tensor.to`` patch / REPL (G01) and a ``torch.optim.AdamW`` call-window
# interception inside ``helpers.init_optimizer_and_grad_accumulator`` (G02).
# Every other shim / patch is registered by the work item that implements it
# (W10 shims, W11+ patches).
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="G01",
        target="torch.Tensor::to",
        kind="GLOBAL-WRAP",
        summary="wrap torch.Tensor.to: coerce device='cuda' / torch.device('cuda') to 'npu'",
        risk="medium-high: touches the global torch API (NPU processes have no CUDA, to('cuda') always fails, rewriting is a strict fix)",
        # W22: the old pointer tests_npu/test_p1_patches.py::test_tensor_to_coercion pointed to a never-created test;
        # G01 is not implemented and disabled by default, so the behavioural test does not exist before enabling; point to the "disabled entries must not be applied" audit test.
        test="tests_npu/test_p1_registry.py::test_disabled_entries_are_not_applied",
        work_item="not enabled (v4.1 V4-05)",
        enabled=False,
        disabled_reason=(
            "v4.1 V4-05: disabled by default (a process-wide torch patch needs a separate decision + §4 re-run);"
            "alternative = windowed Tensor.to patch / REPL"
        ),
    )
)

register_patch(
    PatchSpec(
        id="G02",
        target="torch.optim::AdamW",
        kind="GLOBAL-WRAP",
        summary="wrap torch.optim.AdamW: fused=True -> torch_npu.optim.NpuFusedAdamW, otherwise delegate",
        risk="medium: touches the global torch API (calls inside helpers.py closures cannot be patched separately)",
        # W22: the old pointer tests_npu/test_p1_patches.py::test_fused_adamw_mapping pointed to a never-created test;
        # G02 is not implemented and disabled by default, so the behavioural test does not exist before enabling; point to the "disabled entries must not be applied" audit test.
        test="tests_npu/test_p1_registry.py::test_disabled_entries_are_not_applied",
        work_item="W19",
        enabled=False,
        disabled_reason=(
            "v4.1 V4-05: disabled by default; alternative = WRAP-PROXY around helpers.init_optimizer_and_grad_accumulator,"
            "intercepting torch.optim.AdamW inside its call window"
        ),
    )
)

# v4.1 V4-05 (a) reservation: the *windowed* ``torch.Tensor.to`` patch.  W11 deliberately
# does **not** implement it -- ``nanotron.npu.patches._torch_proxy`` never rewrites a
# Tensor method (``to`` resolves through ``type(tensor)``, a module-level ``torch`` proxy
# cannot reach it).  The entry is registered so the decision is auditable, with
# ``enabled=False`` and no applier.
register_patch(
    PatchSpec(
        id="G01-windowed",
        target="torch.Tensor::to (call-window)",
        kind="WRAP-PROXY",
        summary="reserved: only rewrite .to('cuda') / .to(torch.device('cuda')) inside some WRAP-PROXY call window; W11 not implemented",
        risk="high: Tensor method resolution goes through type(tensor); must replace torch.Tensor.to inside the window and fully restore it",
        # W22: the old test field was descriptive text ("none: W11 not implemented"), not a parseable test pointer;
        # changed to point to the "disabled entries must not be applied" audit test. Before enabling, a behavioural test + §4 re-run is still required.
        test="tests_npu/test_p1_registry.py::test_disabled_entries_are_not_applied",
        work_item="W11 (reserved only, not implemented)",
        enabled=False,
        disabled_reason=(
            "v4.1 V4-05 (a): disabled by default; W11's call-scoped proxy explicitly does not rewrite Tensor methods,"
            "enabling windowed Tensor.to needs a separate decision + §4 re-run"
        ),
    )
)


# --------------------------------------------------------------------------- #
# W10 -- sys.modules shadow shims (plan §1.3: 3 module families / 16 keys).
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu **and** the real package is not importable. When the real package is importable the whole family
# is skipped (registry.mark_skipped); never override environments that already have flash-attn / grouped_gemm / triton installed.
#
# Each entry's `symbols` is the complete set of symbols exposed by that sys.modules entry -- the shim installer binds
# them one by one and runs selfcheck (nanotron.npu.shims.selfcheck), so this table is both an **audit list** and
# a **loading contract**.
# --------------------------------------------------------------------------- #

_SHIM_TEST = "tests_npu/test_p1_registry.py::test_shim_entries"


register_shim(
    ShimSpec(
        id="S1",
        sys_modules_key="flash_attn",
        provider="nanotron.npu.shims.flash_attn",
        symbols=(
            "__version__",
            "bert_padding",
            "layers",
            "flash_attn_interface",
            "modules",
            "ops",
            "flash_attn_func",
            "flash_attn_varlen_func",
            "flash_attn_varlen_kvpacked_func",
            "flash_attn_with_kvcache",
        ),
        risk=(
            "medium: __version__ must be >=2.1.0 (otherwise nn/attention.py:39 does not import flash_attn_func "
            "-> flash_attention_forward NameError); when the real package exists the whole family is skipped"
        ),
        test=_SHIM_TEST,
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S1b",
        sys_modules_key="flash_attn.bert_padding",
        provider="nanotron.npu.kernels.bert_padding",
        symbols=("index_first_axis", "unpad_input", "pad_input"),
        risk="low: torch-equivalent implementation of unpad/pad (W05 numerically verified)",
        # W22: the old pointer tests_npu/test_p1_kernels.py::test_bert_padding_roundtrip pointed to a never-created test;
        # changed to the symbol-level audit test (provider importable + shadow module ownership + declared symbols present).
        test="tests_npu/test_p1_registry.py::test_shim_entries",
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S2",
        sys_modules_key="flash_attn.layers",
        provider="nanotron.npu.shims.flash_attn",
        symbols=("rotary",),
        risk="low: pure package shell (__path__=[]), only so that from flash_attn.layers.rotary import ... works",
        test=_SHIM_TEST,
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S3",
        sys_modules_key="flash_attn.layers.rotary",
        provider="nanotron.npu.kernels.rotary",
        symbols=("apply_rotary_emb", "RotaryEmbedding"),
        risk=(
            "medium: covers nn/rotary.py:2,4 and models/llama.py:343; RotaryEmbedding.forward positional-argument sniffing"
            "fixes the upstream bug where base bound kv to seqlen_offset -> CUDA/NPU rotary results therefore differ (documented)"
        ),
        test="tests_npu/test_p1_rotary.py::test_rotary_init_npu",
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S4",
        sys_modules_key="flash_attn.flash_attn_interface",
        provider="nanotron.npu.kernels.attention",
        symbols=(
            "flash_attn_func",
            "flash_attn_varlen_func",
            "flash_attn_varlen_kvpacked_func",
            "flash_attn_with_kvcache",
            "_flash_attn_varlen_forward",
            "_flash_attn_varlen_backward",
        ),
        risk=(
            "medium: flash_attn_varlen_func signature must include window_size (starcoder2.py:225 probes it with inspect.signature);"
            "flash_attn_with_kvcache / _flash_attn_varlen_* directly raise NotImplementedError (inference / ring not restored)"
        ),
        # W22: the old pointer tests_npu/test_p1_attention.py::test_varlen_signature_has_window_size pointed to a never-created test;
        # changed to the symbol-level audit test (provider importable + shadow module ownership + declared symbols present).
        test="tests_npu/test_p1_registry.py::test_shim_entries",
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S5",
        sys_modules_key="flash_attn.modules",
        provider="nanotron.npu.shims.flash_attn",
        symbols=("mha",),
        risk="low: pure package shell (__path__=[])",
        test=_SHIM_TEST,
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S6",
        sys_modules_key="flash_attn.modules.mha",
        provider="nanotron.npu.kernels.attention",
        symbols=("flash_attn_varlen_kvpacked_func",),
        risk="medium: covers models/qwen.py:4; qwen.py:309 passes positionally, so the signature order must match flash-attn",
        # W22: the old pointer tests_npu/test_p1_attention.py::test_kvpacked_varlen pointed to a never-created test;
        # changed to the symbol-level audit test (provider importable + shadow module ownership + declared symbols present).
        test="tests_npu/test_p1_registry.py::test_shim_entries",
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S7",
        sys_modules_key="flash_attn.ops",
        provider="nanotron.npu.shims.flash_attn",
        symbols=("triton",),
        risk="low: pure package shell (__path__=[])",
        test=_SHIM_TEST,
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S7b",
        sys_modules_key="flash_attn.ops.triton",
        provider="nanotron.npu.shims.flash_attn",
        symbols=("layer_norm",),
        risk="low: pure package shell (__path__=[])",
        test=_SHIM_TEST,
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S8",
        sys_modules_key="flash_attn.ops.triton.layer_norm",
        provider="nanotron.npu.kernels.layer_norm",
        symbols=("layer_norm_fn",),
        risk="medium: covers nn/layer_norm.py:2 (TritonLayerNorm / TritonRMSNorm go through it)",
        # W22: the old pointer tests_npu/test_p1_kernels.py::test_layer_norm_vs_torch pointed to a never-created test;
        # changed to the symbol-level audit test (provider importable + shadow module ownership + declared symbols present).
        test="tests_npu/test_p1_registry.py::test_shim_entries",
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S9",
        sys_modules_key="grouped_gemm",
        provider="nanotron.npu.shims.grouped_gemm",
        symbols=("ops",),
        risk="low: pure package shell; nn/moe.py:19's `import grouped_gemm.ops as ops` needs the top-level package to have an ops attribute",
        test=_SHIM_TEST,
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S9b",
        sys_modules_key="grouped_gemm.ops",
        provider="nanotron.npu.kernels.moe_grouped",
        symbols=("gmm", "permute", "unpermute"),
        risk=(
            "medium: makes nn/moe.py:19's try-import succeed -> upstream except ImportError: raise RuntimeError stays byte-identical and is never entered;"
            "gmm falls back to the torch implementation when the fused precondition is not met and records a fallback event"
        ),
        test="tests_npu/test_p1_moe.py::test_gmm_matches_per_expert_matmul",
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S10",
        sys_modules_key="triton",
        provider="nanotron.npu.shims.triton",
        symbols=("jit", "heuristics", "autotune", "Config", "cdiv", "next_power_of_2", "language"),
        risk=(
            "medium: only satisfies the module-level import + decorator evaluation in nn/ring_attention.py:293 and nn/llama3_ring_attention.py:511;"
            "every call raises NotImplementedError (ring/CP attention not restored); when real triton exists the whole family is skipped"
        ),
        test="tests_npu/test_p1_registry.py::test_triton_stub_decorators",
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S11",
        sys_modules_key="triton.language",
        provider="nanotron.npu.shims.triton",
        symbols=(
            "constexpr",
            "tensor",
            "dtype",
            "float16",
            "bfloat16",
            "float32",
            "float64",
            "int1",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "program_id",
            "num_programs",
            "load",
            "store",
            "arange",
            "zeros",
            "full",
            "dot",
            "exp",
            "log",
            "sqrt",
            "sum",
            "max",
            "min",
            "where",
            "cdiv",
            "atomic_add",
            "atomic_max",
            "debug_barrier",
            "multiple_of",
            "maximum",
            "minimum",
            "sigmoid",
            "static_range",
            "math",
            "extra",
        ),
        risk=(
            "medium: tl.constexpr must be evaluable as an **annotation** (ring_attention*.py has no from __future__ import annotations);"
            "unimplemented tl names fall back to _Unavailable via PEP 562 __getattr__ (usable as annotation, raises NotImplementedError when called)"
        ),
        test="tests_npu/test_p1_registry.py::test_triton_stub_decorators",
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S12",
        sys_modules_key="triton.language.extra",
        provider="nanotron.npu.shims.triton",
        symbols=("libdevice",),
        risk="low: pure package shell; nn/ring_attention_lucidrain.py:739's from triton.language.extra import libdevice",
        test=_SHIM_TEST,
        work_item="W10",
        enabled=True,
    )
)

register_shim(
    ShimSpec(
        id="S12b",
        sys_modules_key="triton.language.extra.libdevice",
        provider="nanotron.npu.shims.triton",
        symbols=("exp", "log", "sqrt", "cos", "sin", "fma", "pow", "abs", "floor", "ceil"),
        risk="low: all _Unavailable placeholders (only satisfy the import surface, raise NotImplementedError when called)",
        test=_SHIM_TEST,
        work_item="W10",
        enabled=True,
    )
)


# --------------------------------------------------------------------------- #
# W13 / W15 -- symbol-level monkeypatches (plan §1.4).
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu. CUDA/CPU processes return at
# step 1 of `bootstrap.install()`, so none of the three entries below is applied (`registry.applied_ids()` is empty).
#
# Load order = registration order (`enabled_patches()` returns registration order, `patches.apply_all` applies in
# the given order): P06 before P19 -- `nanotron.distributed` must be imported before any module that imports `nanotron.utils`
# (utils <-> distributed have a circular import; distributed must start first for safe resolution).
#
# appliers are mapped by `nanotron.npu.patches.APPLIER_MODULES`; `registry.mark_applied` refuses
# to mark disabled entries, so P20's opt-in path is never recorded as "applied" (audit stays truthful).
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P06",
        target="distributed.py::initialize_torch_distributed",
        kind="REPL",
        summary=(
            "NPU-side rewrite of the whole function: torch.npu.set_device(torch.npu.device(local_rank)) + backend='hccl';"
            "port / init_method / timeout / return True preserved verbatim"
        ),
        risk=(
            "medium: REPL copies the upstream function body -> upstream drift risk (the applier fails fast when the target symbol is missing, but semantic drift "
            "cannot be detected automatically); parallel/context.py uses module attribute lookup so the patch works; CUDA side unaffected"
        ),
        # W22: the old pointer tests_npu/test_p1_distributed.py pointed to a never-created file; changed to the real test
        # test_get_synced_random_state_proxy -- its npu_process_group fixture builds the group via this REPL's
        # initialize_torch_distributed() and broadcasts across ranks; if P06 breaks it fails.
        test="tests_npu/test_p1_random.py::test_get_synced_random_state_proxy",
        work_item="W13",
        enabled=True,
        # v4.1 V4-08 / W11b: mandatory for kind=="REPL".  Pinned against
        # ``git rev-parse HEAD:src/nanotron/distributed.py`` at base a1d47c7e; the blob id
        # below equals ``git hash-object src/nanotron/distributed.py`` and the AST digest
        # covers ``initialize_torch_distributed`` only.  bootstrap.selfcheck
        # (``repl-fingerprint-match``) fails fast when the target AST drifts; a blob-only
        # drift (file changed elsewhere) is a WARNING.
        upstream_fingerprint=(
            "replfp1::nanotron/distributed.py::initialize_torch_distributed"
            "::blob=3aa484aa79f3d52b139b4876dee8a9e65a6a2959::ast=d6c1e6e2e7e30995"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P19",
        target="nn/attention.py::ALL_ATTENTION_FUNCTIONS",
        kind="DICT-VALUE",
        summary=(
            "4 value replacements, keys and order unchanged: flex_attention -> dense SDPA;"
            "ring_flash_triton / ring / llama3_ring_attention -> NotImplementedError raiser"
        ),
        risk=(
            "medium: flex uses dense SDPA (no Triton); document masking (flex_attention_mask='document' / "
            "document_ids / position_ids) is handled by W14/P16; this entry explicitly raises NotImplementedError without silent downgrade;"
            "changing keys would silently break the AttentionImplementation Literal, so apply asserts the keys are unchanged"
        ),
        # W22: the old pointer tests_npu/test_p1_attention.py::test_dispatch_table pointed to a never-created test;
        # changed to the real test test_qwen_dense_backend_npu (asserts npu_attention.is_applied() and that all
        # ring keys in ALL_ATTENTION_FUNCTIONS raise NotImplementedError).
        test="tests_npu/test_p1_models.py::test_qwen_dense_backend_npu",
        work_item="W15",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P20",
        target="nn/layer_norm.py::LlamaRMSNorm.forward",
        kind="WRAP-COERCE",
        summary="output dtype invariant fix: cast back to input.dtype when output.dtype != input.dtype (upstream function body not copied)",
        risk=(
            "low: only takes effect when weight dtype != activation dtype (measured weight fp32 x input bf16 -> output fp32);"
            "no-op when dtypes match, fp32 path bitwise unchanged"
        ),
        # W22: the old pointer tests_npu/test_p1_attention.py::test_rmsnorm_dtype pointed to a never-created test;
        # P20 is disabled by default (enabled=False), the behavioural test does not exist before enabling; point to the "disabled entries must not be applied" audit test.
        test="tests_npu/test_p1_registry.py::test_disabled_entries_are_not_applied",
        work_item="W15",
        enabled=False,
        disabled_reason=(
            "plan §1.4 P20: default enabled=False (enable only when a measured dtype drift exists); implementation delivered with W15,"
            "explicit opt-in entry = nanotron.npu.patches.layer_norm_.apply() (still guarded by NANOTRON_DEVICE==npu)"
        ),
    )
)


# --------------------------------------------------------------------------- #
# W12 -- parallel patches (plan §1.4 rows P01-P04).
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu; applier = nanotron.npu.patches.parallel
# (one module implements four entries, so it uses the `APPLYERS` mapping, see patches.apply_patch).
#
# Load order: still after P06 -- the applier imports `nanotron.parallel.context` /
# `nanotron.parallel.utils`, both of which import `nanotron.distributed` / `nanotron.utils` at module level,
# so P06 (which lets `nanotron.distributed` finish initializing first) must land first.
#
# E01 (CUDA_DEVICE_MAX_CONNECTIONS) is **not** in this group: v4.1 V4-10 pins its single landing point to
# `nanotron.npu.bootstrap._install_npu`; G01 / G02 are not in this group either (V4-05 disabled by default).
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P01",
        target="parallel/context.py::ParallelContext.set_device",
        kind="REPL",
        summary=(
            "NPU-side rewrite of the whole method: get_device_module().set_device(get_device_module().device(local_rank));"
            "base's torch.cuda.set_device raises AttributeError on this CPU torch (torch._C has no _cuda_setDevice)"
        ),
        risk=(
            "low: REPL copies ~7 upstream lines; ParallelContext.__init__ looks up self.set_device() dynamically,"
            "so the patch works; CUDA side install() returns directly, method stays the upstream object"
        ),
        test="tests_npu/test_p1_parallel.py::test_set_device_npu",
        work_item="W12",
        enabled=True,
        # v4.1 V4-08 / W11b: mandatory for kind=="REPL".  Pinned against the live
        # `src/nanotron/parallel/context.py` (blob id == `git hash-object
        # src/nanotron/parallel/context.py`); bootstrap.selfcheck (`repl-fingerprint-match`)
        # fails fast when the target method AST drifts (blob-only drift is a WARNING).
        upstream_fingerprint=(
            "replfp1::nanotron/parallel/context.py::ParallelContext.set_device"
            "::blob=04fb4c66f342168fed5ff7001c307d11db227b70::ast=5a1f893b5f486517"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P02",
        target="parallel/utils.py::initial_sync",
        kind="WRAP",
        summary=(
            "WRAP: wraps the whole upstream call window in torch.no_grad() (HCCL rejects in-place all_reduce on a leaf param "
            "with requires_grad; upstream function body not copied)"
        ),
        risk=(
            "low: only changes the call window's grad mode; initial_sync is pure synchronization (all_reduce AVG), builds no graph,"
            "no_grad does not change numeric semantics; upstream drift cannot affect this entry (function body not copied)."
            "**Note (step 7b measurement)**: `grep -rn 'initial_sync(' src/nanotron --include=*.py` in upstream"
            "**has zero callers** (only the patch itself matches) -> this entry protects a **dead path**; the real training-path all_reduce"
            "is in `trainer.py:1067` (`_load_model_checkpoint`), covered by **P55**. This entry is kept unchanged (registered,"
            "applied, semantically correct) for audit documentation only"
        ),
        test="tests_npu/test_p1_parallel.py::test_initial_sync_no_grad",
        work_item="W12",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P03",
        target="parallel/utils.py::MemoryBuffer.get",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: inside the call window swap nanotron.parallel.utils's torch global for the W11 proxy,"
            "torch.cuda.current_device() -> torch.npu.current_device() (upstream function body not copied)"
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; the device argument is an int (current_device()),"
            "torch.empty(..., device=<int>) resolves to npu:<idx> on NPU (measured)"
        ),
        test="tests_npu/test_p1_parallel.py::test_memory_buffer_device",
        work_item="W12",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P04",
        target="parallel/context.py::ParallelContext.__init__",
        kind="REPL",
        summary=(
            "REPL (copies ~45 upstream lines): only change = add the expert_parallel_size factor to the world_size assert"
            "(tp*pp*cp*dp*ep == world_size), making EP>1 topologies usable; _init_parallel_groups's (ep,pp,dp,cp,tp) "
            "reshape already requires that product; the backend=='nccl' assert is kept verbatim per v3 §4.1"
        ),
        risk=(
            "high: REPL copies ~45 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "EP>1 dp/ep semantics (upstream TODO: ep should be a subset of dp) are still not finalised upstream,"
            "this entry only relaxes the assert and does not change _init_parallel_groups grouping logic"
        ),
        test="tests_npu/test_p1_parallel.py::test_ep_world_size_assert",
        work_item="W12",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/parallel/context.py::ParallelContext.__init__"
            "::blob=04fb4c66f342168fed5ff7001c307d11db227b70::ast=616c86145cd0e88a"
        ),
    )
)


# --------------------------------------------------------------------------- #
# W14 -- rotary + models patches (plan §1.4 rows P07-P13).
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu; applier =
# `nanotron.npu.patches.rotary` (P07, single-patch module) and
# `nanotron.npu.patches.models` (P08-P13, multi-patch module exposing the `APPLYERS` mapping).
#
# Load order: still after P06 / P19 / P01-P04 -- the applier imports
# ``nanotron.nn.rotary`` / ``nanotron.models.llama`` / ``nanotron.models.starcoder2``,
# these modules import `nanotron.distributed` / `nanotron.parallel` at module level, so P06 and
# W12 must land first; the `flash_attn` shadow modules (S1-S9b) must also be installed (bootstrap step 4 before step 5).
#
# Form notes:
#   * P08 / P12 are REPL -- both contain `assert ...device.type == "cuda"` (runtime string comparison,
#     the W11 proxy does not rewrite it per v3 §1.4); P08 also has `.to("cuda")` (**Tensor instance method**, module-level torch
#     proxy cannot resolve it, G01 / G01-windowed disabled by default per V4-05), so it must be REPL.
#   * P09 / P10 / P11 / P13 are WRAP-PROXY -- use the single re-entrant W11 engine, upstream function body not copied.
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P07",
        target="nn/rotary.py::RotaryEmbedding.__init__",
        kind="REPL",
        summary=(
            'NPU-side rewrite of __init__: freqs_cis torch.arange(..., device="cuda") changed to '
            'get_device_str() ("npu"); remove the assert at nn/rotary.py:37'
            'assert self.freqs_cis.device.type == "cuda" (the proxy does not rewrite runtime string comparisons)'
        ),
        risk=(
            "medium: REPL copies ~20 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "after removing the device assert, 'buffer on accelerator' is guaranteed by construction (explicit device=get_device_str()),"
            "CUDA side install() returns directly, __init__ stays the upstream object"
        ),
        test="tests_npu/test_p1_rotary.py::test_rotary_init_npu",
        work_item="W14",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/nn/rotary.py::RotaryEmbedding.__init__"
            "::blob=109e59f037fe839c01bfb00221162b4c8ed583d7::ast=ae628d63fbbd7b20"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P08",
        target="models/llama.py::RotaryEmbedding.init_rotary_embeddings",
        kind="REPL",
        summary=(
            'NPU-side rewrite of the whole method: 3 device="cuda" sites (:72 torch.empty / :83 Tensor .to("cuda") / '
            ":85 torch.arange) changed to get_device_str(); remove :75's assert self.freqs_cis.device.type "
            '== "cuda"; CPU-side freqs computation preserved verbatim'
        ),
        risk=(
            "medium: REPL copies ~25 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            'must be REPL because :83 .to("cuda") is a Tensor instance method (type(tensor) resolution),'
            "neither the W11 proxy nor G01-windowed (disabled by default) covers it"
        ),
        test="tests_npu/test_p1_models.py::test_llama_rotary_init",
        work_item="W14",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/models/llama.py::RotaryEmbedding.init_rotary_embeddings"
            "::blob=db8206448c2b9fdbf473114eacf24b1cf6baf4fa::ast=ca88797bbb993813"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P09",
        target="models/llama.py::LlamaRotaryEmbedding.__init__",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: inside the call window swap nanotron.models.llama's torch global for the W11 proxy,"
            'covering :140 torch.empty(..., device="cuda") in the nested init_rotary_embeddings()'
            "(upstream function body not copied)"
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; the window covers nested method calls (same module torch global),"
            "signature default binding (G-E) has no side effect on this entry"
        ),
        test="tests_npu/test_p1_models.py::test_proxy_wrap_llama",
        work_item="W14",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P10",
        target="models/llama.py::LlamaModel.__init__",
        kind="WRAP-PROXY",
        summary=(
            'WRAP-PROXY: covers :827 P2P(parallel_context.pp_pg, device=torch.device("cuda"))'
            "(torch.device value form, G-F); P2P.__init__ immediately allocates metadata buffers on that device"
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; only rewrites the device argument, module construction otherwise unchanged"
        ),
        test="tests_npu/test_p1_models.py::test_proxy_wrap_llama",
        work_item="W14",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P11",
        target="models/starcoder2.py::StarcoderRotaryEmbedding.__init__",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: swap in the W11 proxy inside the call window (covers inv_freq's device); upstream register_buffer "
            "writes torch.empty(head_dim//2, dtype=torch.float) (**no device** -> CPU),"
            "so after upstream __init__ returns, the wrapper moves the inv_freq buffer to the active backend device"
        ),
        risk=(
            "low: inv_freq is a persistent=False buffer and is then replaced wholesale by P12; moving devices has no checkpoint side effect;"
            "purpose = avoid cos_sin() mixing CPU inv_freq and NPU t before init_rotary_embeddings()"
        ),
        test="tests_npu/test_p1_models.py::test_proxy_wrap_starcoder",
        work_item="W14",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P12",
        target="models/starcoder2.py::StarcoderRotaryEmbedding.init_rotary_embeddings",
        kind="REPL",
        summary=(
            'NPU-side rewrite of the whole method: remove :120 assert self.inv_freq.device.type == "cuda";'
            ':127 torch.arange(..., device="cuda") changed to get_device_str(); both dtype asserts preserved verbatim'
        ),
        risk=(
            "medium: REPL copies ~15 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "device assert removed (the input buffer's device is not decided by this method, P11 handles it)"
        ),
        test="tests_npu/test_p1_models.py::test_starcoder_rotary_init",
        work_item="W14",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/models/starcoder2.py::StarcoderRotaryEmbedding.init_rotary_embeddings"
            "::blob=7100351de5a405d10b15b09ac732ed49a85089b5::ast=a5eca36adad63955"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P13",
        target="models/starcoder2.py::GPTModel.__init__",
        kind="WRAP-PROXY",
        summary=(
            'WRAP-PROXY: covers :1270 P2P(parallel_context.pp_pg, device=torch.device("cuda"))'
            "(torch.device value form, G-F); upstream function body not copied"
        ),
        risk="low: single re-entrant W11 engine, fully restored on exit; only rewrites the device argument",
        test="tests_npu/test_p1_models.py::test_proxy_wrap_starcoder",
        work_item="W14",
        enabled=True,
    )
)


# --------------------------------------------------------------------------- #
# W14 (second half) -- qwen / base / moe patches (plan §1.4 rows P14-P18).
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu.
#
# applier:
#   * `nanotron.npu.patches.qwen`       -- P14 / P15 / P16 (multi-id, exposes `APPLYERS`)
#   * `nanotron.npu.patches.models_base`-- P17 (single-id, `PATCH_ID` + `apply()`)
#   * `nanotron.npu.patches.moe`        -- P18 (single-id)
#
# Load order: still after P06 / P19 / P01-P04 / P07-P13 -- the applier imports
# `nanotron.models.qwen` / `nanotron.models.base` / `nanotron.nn.moe`; the latter imports
# `import grouped_gemm.ops` at module level (shims S9/S9b must be installed, bootstrap step 4 before step 5),
# and `nanotron.models.qwen` imports `nanotron.distributed` / `nanotron.parallel` at module level.
#
# Form notes:
#   * P14 is WRAP-PROXY (`P2P(device=torch.device("cuda"))` value form, G-F) -- no copying.
#   * P15 / P16 are REPL -- P15 must add an `isinstance(position_ids, TensorPointer)` branch
#     (PP>1, the proxy cannot add branches); P16 must add the dense early-return (proxy cannot add branches).
#     Both pin `upstream_fingerprint` (W11b).
#   * P17 is WRAP -- must use `inspect.signature(orig).bind(*a, **k).apply_defaults()`,
#     otherwise `base.py:192`'s default `torch.device("cuda")` is not bound -> silently ineffective (G-E).
#   * P18 is WRAP-PROXY (`torch.randn(..., device="cuda")` inside
#     the `ignore_init_on_device_and_dtype()` window; the proxy is the only low-cost landing point).
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P14",
        target="models/qwen.py::Qwen2Model.__init__",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: inside the call window swap nanotron.models.qwen's torch global for the W11 proxy, covering :692's "
            'P2P(parallel_context.pp_pg, device=torch.device("cuda")) (torch.device value form, G-F);'
            "P2P.__init__ immediately allocates metadata buffers on that device; upstream function body not copied"
        ),
        risk="low: single re-entrant W11 engine, fully restored on exit; only rewrites the device argument",
        test="tests_npu/test_p1_models.py::test_proxy_wrap_qwen",
        work_item="W14",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P15",
        target="models/qwen.py::Qwen2Model.forward",
        kind="REPL",
        summary=(
            "REPL (copies upstream qwen.py:758-811, ~54 lines): only change = before `if position_ids.numel() > 0:` "
            "add `if isinstance(position_ids, TensorPointer): cu_seqlens = TensorPointer("
            "group_rank=position_ids.group_rank)` branch (required for PP>1: non-first stages receive TensorPointer,"
            "which has no numel(); the upstream body would raise AttributeError before any computation); cu_seqlens computation / llama3 ring "
            "prep block / decoder loop / final norm / lm_head preserved verbatim"
        ),
        risk=(
            "high: REPL copies ~54 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "the new branch only takes effect on non-first PP>1 stages, PP=1 path is verbatim equivalent to upstream"
        ),
        test="tests_npu/test_p1_models.py::test_qwen_pp_cu_seqlens",
        work_item="W14",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/models/qwen.py::Qwen2Model.forward"
            "::blob=a18ff7042f5a6922020ccb135fbe252dc58e5443::ast=b9d7e56bef1f35ad"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P16",
        target="models/qwen.py::Qwen2Attention.forward",
        kind="REPL",
        summary=(
            "REPL (copies upstream qwen.py:221-264, ~44 lines): only change = **before** self._forward_packed(...) "
            "(ring / flash-attn branch) insert a dense early-return -- "
            "when _attn_implementation is in {sdpa, flex_attention} run packed qkv -> rotary -> dense "
            "scaled_dot_product_attention -> o_proj and return immediately; document masking "
            "(flex_attention_mask with document / _use_doc_masking / cu_seqlens multi-document) explicitly raises "
            "NotImplementedError instead of silently degrading to plain causal"
        ),
        risk=(
            "high: REPL copies ~44 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "the dense path is not numerically equivalent to flash-attn varlen (no varlen packing, no attn probs logging);"
            "the ring branch is untouched by this entry and still raises NotImplementedError via P19 / flash_attn shim;"
            "dense combinations with _use_qkv_packed=False are explicitly unsupported"
        ),
        test="tests_npu/test_p1_models.py::test_qwen_dense_backend_npu",
        work_item="W14",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/models/qwen.py::Qwen2Attention.forward"
            "::blob=a18ff7042f5a6922020ccb135fbe252dc58e5443::ast=193ceb34465b3d3b"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P17",
        target="models/base.py::build_model",
        kind="WRAP",
        summary=(
            "WRAP: after inspect.signature(orig).bind(*a, **k).apply_defaults(), rewrite CUDA device specs in the device "
            'argument to the active backend device; the signature default torch.device("cuda") (base.py:192)'
            "is therefore bound and rewritten (without apply_defaults it would be silently ineffective, G-E); also rebinds "
            "nanotron.models' same-object re-export (trainer.py uses from nanotron.models import build_model)"
        ),
        risk=(
            "low: upstream function body not copied (no drift risk); only rewrites the device argument; explicit cpu / None forwarded verbatim;"
            "re-export rebinding only happens when it is still the same function object, never overrides someone else's replacement"
        ),
        test="tests_npu/test_p1_models.py::test_build_model_device_coerce",
        work_item="W14",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P18",
        target="nn/moe.py::Router.__init__",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: inside the call window swap nanotron.nn.moe's torch global for the W11 proxy, covering :44's "
            'torch.randn(self.num_experts, config.hidden_size, dtype=torch.float32, device="cuda")'
            "(that allocation is inside ignore_init_on_device_and_dtype(); device is determined solely by the literal);"
            "upstream function body not copied"
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; only rewrites the device argument;"
            "nn/moe.py's module-level import grouped_gemm.ops depends on shims S9/S9b being installed (bootstrap step 4)"
        ),
        test="tests_npu/test_p1_moe.py::test_router_device",
        work_item="W14",
        enabled=True,
    )
)


# --------------------------------------------------------------------------- #
# P49 -- s3_checkpoints (v3 §4.1 assigns it to W12; 4a leftover, completed in this step).
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P49",
        target="s3_checkpoints/s3_mover.py::S3Mover.distributed_wait_for_completion",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: inside the call window swap nanotron.s3_checkpoints.s3_mover's torch global for the W11 proxy,"
            'covering :206 and :223 torch.tensor([...], device=torch.device("cuda"))'
            "(torch.device value form, G-F); upstream function body not copied"
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; only rewrites the device argument;"
            "module depends on datasets / filelock (no boto3); if missing the applier fails fast instead of silently skipping"
        ),
        test="tests_npu/test_p1_s3.py::test_s3_mover_proxy",
        work_item="W12",
        enabled=True,
    )
)


# --------------------------------------------------------------------------- #
# W16 -- random patches (plan §1.4 rows P21-P24).
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu; applier = `nanotron.npu.patches.random`
# (one module implements four entries, exposing the `APPLYERS` mapping).
#
# Form notes:
#   * P21 / P22 / P23 are REPL -- all three hardcode `torch.cuda` (:76-77 / :86-87 / :98),
#     and P22's `set_rng_state(state, "cuda")` second argument is a **positional string**; the W11 proxy
#     (only rewrites the device parameter and `torch.device` objects, and resolves `torch.cuda` to native
#     `torch.npu` without rewriting its arguments) cannot cover it -> must be REPL. All three pin
#     ``upstream_fingerprint`` (W11b).
#   * P24 is WRAP-PROXY -- :143's `device=torch.device("cuda")` is value form (G-F),
#     covered by the proxy without copying.
#   * Also: `set_random_seed` / `get_current_random_state` / `get_synced_random_state`
#     are captured by name at import time by `nanotron.trainer` / `nanotron.data.dataloader` / `nanotron.helpers`,
#     so the applier only rebinds when the re-export is still the same upstream object (otherwise the training path silently fails).
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P21",
        target="random.py::set_random_seed",
        kind="REPL",
        summary=(
            "NPU-side rewrite of the whole function: besides torch.manual_seed, use get_device_module().manual_seed(seed)"
            " to explicitly seed the Ascend generator (torch.manual_seed only covers CPU/CUDA); np.random / random preserved verbatim"
        ),
        risk=(
            "medium: REPL copies ~5 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "import-time captures in trainer / dataloader need rebinding (only when still the same upstream object)"
        ),
        test="tests_npu/test_p1_random.py::test_set_random_seed_npu",
        work_item="W16",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/random.py::set_random_seed"
            "::blob=383ab25d070fb5b5556776d942c42698e0ed338e::ast=2dccaf74f258fb25"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P22",
        target="random.py::set_random_state",
        kind="REPL",
        summary=(
            "NPU-side rewrite of the whole function: random / numpy / torch.set_rng_state preserved verbatim; accelerator side changed to"
            " get_device_module().set_rng_state(random_state.torch_cuda.cpu()) (torch.npu only accepts"
            " host ByteTensor); the assert in the no-accelerator branch is preserved verbatim"
        ),
        risk=(
            "medium: REPL copies ~8 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            'the upstream second argument is the positional string "cuda", which the proxy cannot rewrite, so it must be REPL'
        ),
        test="tests_npu/test_p1_random.py::test_set_random_state_npu",
        work_item="W16",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/random.py::set_random_state"
            "::blob=383ab25d070fb5b5556776d942c42698e0ed338e::ast=52c9f9f2b08f7503"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P23",
        target="random.py::get_current_random_state",
        kind="REPL",
        summary=(
            "NPU-side rewrite of the whole function: torch_cuda=get_device_module().get_rng_state() (the upstream argument expression"
            "is replaced wholesale; torch.npu.get_rng_state returns a host uint8 buffer, field names stay checkpoint-compatible)"
        ),
        risk=(
            "medium: REPL copies ~7 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "import-time captures in helpers need rebinding"
        ),
        test="tests_npu/test_p1_random.py::test_get_current_random_state_npu",
        work_item="W16",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/random.py::get_current_random_state"
            "::blob=383ab25d070fb5b5556776d942c42698e0ed338e::ast=568fdaa770b93e38"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P24",
        target="random.py::get_synced_random_state",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: inside the call window swap nanotron.random's torch global for the W11 proxy, covering :143's"
            ' dist.broadcast_object_list(..., device=torch.device("cuda")) (value form, G-F);'
            "upstream function body not copied"
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; import-time captures in helpers need rebinding"
        ),
        test="tests_npu/test_p1_random.py::test_get_synced_random_state_proxy",
        work_item="W16",
        enabled=True,
    )
)


# --------------------------------------------------------------------------- #
# W17 -- optim patches (plan §1.4 rows P25/P26/P28 + v4.1 V4-06 gap G-C's P26b).
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu; applier = `nanotron.npu.patches.optim`
# (one module implements four entries, exposing the `APPLYERS` mapping).
#
# **P26b** is the landing point for v4.1 V4-06 G-C: `gradient_accumulator.py:174` is inside
# `build_grad_buffers`(:159); P26 only wraps `__init__` and cannot cover it; registered separately
# under "one ID one target", **without extending P26**. It is a staticmethod and the applier keeps it a staticmethod.
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P25",
        target="optim/clip_grads.py::clip_grad_norm",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: inside the call window swap nanotron.optim.clip_grads's torch global for the W11 proxy,"
            'covering :60 and :72 torch.zeros([], dtype=torch.float, device=torch.device("cuda"))'
            "(torch.device value form, G-F); upstream function body not copied"
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; import-time captures in trainer need rebinding"
        ),
        test="tests_npu/test_p1_optim.py::test_clip_grad_norm_matches_torch",
        work_item="W17",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P26",
        target="optim/gradient_accumulator.py::FP32GradientAccumulator.__init__",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: inside the call window swap nanotron.optim.gradient_accumulator's torch global for the W11 proxy,"
            'covering :95 torch.empty(length, dtype=torch.float, device="cuda"); upstream function body not copied'
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; **only covers literals inside __init__ itself**,"
            " :174 inside build_grad_buffers is handled separately by P26b"
        ),
        test="tests_npu/test_p1_optim.py::test_fp32_gradient_accumulator_init",
        work_item="W17",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P26b",
        target="optim/gradient_accumulator.py::FP32GradientAccumulator.build_grad_buffers",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY (v4.1 V4-06 gap G-C): covers :174 inside build_grad_buffers(:159)"
            ' torch.zeros(needed_buffer_size, dtype=torch.float, device="cuda"); P26 only wraps __init__'
            " and cannot cover it, so this entry is registered independently (one ID one target, no P26 extension); keeps staticmethod semantics"
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; must be restored as a staticmethod (otherwise self would be"
            "silently passed as the first argument and break the call convention)"
        ),
        test="tests_npu/test_p1_optim.py::test_build_grad_buffers_npu",
        work_item="W17",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P28",
        target="optim/zero.py::merge_dp_shard_in_zero1_optimizer",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: inside the call window swap nanotron.optim.zero's torch global for the W11 proxy, covering :453's"
            ' torch.zeros(unshard_dp_size, device="cuda"); upstream function body not copied'
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; import-time captures in nanotron.serialize.optimizer need rebinding"
        ),
        test="tests_npu/test_p1_optim.py::test_merge_dp_shard_proxy",
        work_item="W17",
        enabled=True,
    )
)


# --------------------------------------------------------------------------- #
# W18 -- serialize patches (plan §1.4 rows P29 / P31-P34).
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu; applier = `nanotron.npu.patches.serialize`
# (one module implements five entries, exposing the `APPLYERS` mapping).
#
# Form notes: all five are REPL (P29's :143 `== "cuda"` assert is a runtime string comparison, the proxy does not rewrite it;
# P31/P32 must change torch.save's payload and torch.load's weights_only; P33/P34 must add
# folder_accounting semantics and dynamically attach fields with dataclasses.setattr) -> all pin upstream_fingerprint.
#
# **P32's weights_only=False is an explicit NPU-conditional opt-in** (decision 8): first statement of the body is
# `require_npu_opt_in(P32)` + docstring marked trusted-only + an assertion that it must be inside a trusted checkpoint root;
# on the CUDA side the upstream `torch.load(filename)` stays verbatim, **no global relaxation**.
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P29",
        target="serialize/optimizer.py::state_dict_to_device",
        kind="REPL",
        summary=(
            "NPU-side rewrite of the whole function: 2 torch.cuda.empty_cache() sites -> get_device_module().empty_cache();"
            ':143 == "cuda" assert -> == get_device_str(); the device argument goes through the single W11 rewriter'
            '(trainer.py:706 passes "cuda"); @torch.no_grad() semantics match upstream verbatim'
        ),
        risk=(
            "medium: REPL copies ~15 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "import-time captures in nanotron.serialize / nanotron.trainer need rebinding"
        ),
        test="tests_npu/test_p1_serialize.py::test_state_dict_to_device_npu",
        work_item="W18",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/serialize/optimizer.py::state_dict_to_device"
            "::blob=f8cbcc6bb7ec063480b8fdfc24b680f1ac4a983e::ast=948c75d10a22b97e"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P31",
        target="serialize/random.py::save_random_states",
        kind="REPL",
        summary=(
            "NPU-side rewrite of the whole function: write a CheckpointRandomStates payload (mapping + GLOBAL_RNG_KEY process-wide RNG snapshot)"
            "instead of a bare RandomStates; file layout random/tp-.._dp-.._pp-...pt unchanged, checkpoints written by base remain readable"
        ),
        risk=(
            "medium: REPL copies ~15 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "the payload is a RandomStates subclass (pickle must resolve by qualname; already bound to the module global);"
            "import-time captures in nanotron.serialize / nanotron.trainer need rebinding"
        ),
        test="tests_npu/test_p1_serialize.py::test_save_load_random_states_roundtrip",
        work_item="W18",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/serialize/random.py::save_random_states"
            "::blob=790462487df231b7fb31e885bb2f36ae5e15c646::ast=a750fa2ee54fa459"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P32",
        target="serialize/random.py::load_random_states",
        kind="REPL",
        summary=(
            "NPU-side rewrite of the whole function: torch.load(filename, weights_only=False) (**NPU-conditional explicit opt-in**,"
            "first statement require_npu_opt_in + docstring marked trusted-only + an assertion that it must be inside a trusted checkpoint root);"
            "on return strip GLOBAL_RNG_KEY and normalise legacy RandomStates / dict payloads;"
            "cross-topology resume explicitly raises CrossTopologyRandomStatesError"
        ),
        risk=(
            "high: weights_only=False executes code in the file (trusted-only, limited to checkpoints you produced yourself);"
            "REPL copies ~10 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "on the CUDA side the upstream torch.load(filename) stays verbatim, **no global relaxation**"
        ),
        test="tests_npu/test_p1_serialize.py::test_load_random_states_weights_only_opt_in",
        work_item="W18",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/serialize/random.py::load_random_states"
            "::blob=790462487df231b7fb31e885bb2f36ae5e15c646::ast=1cca2384606f77b2"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P33",
        target="serialize/metadata.py::DataStageMetadata.__post_init__",
        kind="REPL",
        summary=(
            "NPU-side rewrite of __post_init__: add folder_accounting semantics (False -> skip the strict per-folder assert),"
            "fields are attached at **runtime** with dataclasses.setattr (without changing the dataclass definition); sequence_length fallback preserved verbatim"
        ),
        risk=(
            "medium: REPL copies ~3 upstream lines + new assert call -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "folder_accounting is not a dataclass field -> upstream save_meta's asdict will not write it and load_meta's dacite will drop it,"
            "so the NPU side must use load_meta_with_legacy_migration (legacy metadata migration);"
            "legacy (None) keeps the strict per-folder assert; dummy/HF stages must migrate explicitly"
        ),
        test="tests_npu/test_p1_serialize.py::test_folder_accounting_semantics",
        work_item="W18",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/serialize/metadata.py::DataStageMetadata.__post_init__"
            "::blob=18865e9618fad74bd1dba0230e83a803bc8afb78::ast=c8fa8ba0c967e14b"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P34",
        target="serialize/metadata.py::TrainingMetadata.__post_init__",
        kind="REPL",
        summary=(
            "NPU-side rewrite of __post_init__: stage rollup semantics depend on stage.folder_accounting"
            "(False -> consumed_train_samples * sequence_length global semantics); upstream's three asserts/assignments preserved verbatim;"
            "rollup fields are also attached at runtime with dataclasses.setattr"
        ),
        risk=(
            "medium: REPL copies ~10 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "depends on P33 having attached folder_accounting to each stage (getattr fallback None = strict semantics)"
        ),
        test="tests_npu/test_p1_serialize.py::test_training_metadata_folder_accounting",
        work_item="W18",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/serialize/metadata.py::TrainingMetadata.__post_init__"
            "::blob=18865e9618fad74bd1dba0230e83a803bc8afb78::ast=738e46f05d8c6aaf"
        ),
    )
)


# --------------------------------------------------------------------------- #
# W19 -- data + helpers patches (v3 §1.4 rows P36-P41 + v4.1 V4-06 gap G-D's P53).
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu; applier = `nanotron.npu.patches.data`
# (P36/P37/P38/P53, exposes `APPLYERS`) and `nanotron.npu.patches.helpers`
# (P39/P40/P41, exposes `APPLYERS`).
#
# Load order: still after P06 / P19 / P01-P04 / P07-P18 / P21-P34 -- the applier imports
# `nanotron.data.dataloader` / `nanotron.helpers`; the latter imports at module level
# `nanotron.random` / `nanotron.serialize` / `nanotron.optim.*` (W16/W17/W18 must land first).
#
# **P53 is the landing point for v4.1 V4-06 gap G-D** (10 `device="cuda"` sites in the inner closure `data_generator`:
# ``:134`` ``torch.Generator(device="cuda")`` + ``:143,149,159,172,181,194,203,212,221``).
# `dummy_infinite_data_generator` **returns** a closure instead of a generator, so the call-scoped proxy has already exited at `next()`
# -> P53 must be **generator-aware** (re-enter the scope on every `next()`). P36 and P53
# have different targets (outer function vs inner closure), **one ID one target, no duplicate registration**.
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P36",
        target="data/dataloader.py::dummy_infinite_data_generator",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: inside the call window swap nanotron.data.dataloader's torch global for the W11 proxy,"
            "covering the outer function body (:100-130); the 10 device literals in the inner closure data_generator are handled by P53;"
            "upstream function body not copied"
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; this entry only covers the **outer call window**,"
            "if only P36 is installed and P53 is missing, iteration still falls back to cuda literals (so P53 must land in the same batch);"
            "import-time captures in nanotron.data need rebinding"
        ),
        test="tests_npu/test_p1_data.py::test_inner_generator_iterates_on_npu",
        work_item="W19",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P37",
        target="data/dataloader.py::get_train_dataloader",
        kind="WRAP-COERCE",
        summary=(
            "WRAP-COERCE: after inspect.signature(orig).bind(*a, **k).apply_defaults(), resolve "
            "dataloader_pin_memory via is_pin_memory_supported() (the upstream signature default bool=True is unchanged,"
            "without apply_defaults it would be silently ineffective, G-E); explicit False forwarded verbatim; actual bound/resolved values recorded in "
            "patches.data.COERCION_LOG for audit"
        ),
        risk=(
            "low: upstream function body not copied; only rewrites the dataloader_pin_memory argument;"
            "pin_memory resolution is a **measured probe** (can be forced with NANOTRON_NPU_PIN_MEMORY), never enables pin out of thin air;"
            "import-time captures in nanotron.data need rebinding"
        ),
        test="tests_npu/test_p1_data.py::test_pin_memory_default_is_bound_and_resolved",
        work_item="W19",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P38",
        target=(
            "data/dataloader_builder.py::build_nanoset_dataloader" " | data/tokenized_bytes.py::get_tb_dataloader"
        ),
        kind="WRAP-COERCE",
        summary=(
            "WRAP-COERCE: same as P37 (bind + apply_defaults then resolve dataloader_pin_memory, signature bool=True unchanged);"
            "both target modules depend on the optional package datatrove; when missing the applier **records patches.data.SKIPPED_TARGETS "
            "and installs no wrapper**, and patches.data.is_applied('P38') truthfully returns False (never pretends coverage)"
        ),
        risk=(
            "low-medium: upstream function body not copied; this host lacks datatrove -> both targets are not importable, so this entry **does not install here**"
            "(bootstrap still marks applied, applier-level is_applied is False, deviation recorded);"
            "after installing datatrove, rerun tests_npu/test_p1_data.py::test_p38_targets"
        ),
        test="tests_npu/test_p1_data.py::test_p38_targets",
        work_item="W19",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P53",
        target="data/dataloader.py::dummy_infinite_data_generator.<locals>.data_generator",
        kind="WRAP-PROXY",
        summary=(
            "generator-aware WRAP-PROXY (v4.1 V4-06 gap G-D): chain-wrap P36's wrapper,"
            "wrapping its **returned inner closure** data_generator(:132) once more so that **every next()** re-enters "
            'TorchProxyEngine.scope -- covering :134 torch.Generator(device="cuda") and '
            ':143,149,159,172,181,194,203,212,221, 10 device="cuda" sites in total;'
            "the scope is closed before the batch is handed to the consumer; upstream function body not copied"
        ),
        risk=(
            "medium: the generator enters/leaves the scope on every next() (one scope overhead per next(), negligible);"
            "the scope is only open during next()'s resume-and-run window and is already closed when the consumer receives the batch;"
            "P36 and P53 have different targets (one ID one target); missing either leaves cuda literals behind"
        ),
        test="tests_npu/test_p1_data.py::test_inner_generator_iterates_on_npu",
        work_item="W19",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P39",
        target="helpers.py::test_all_pair_to_pair",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: inside the call window swap nanotron.helpers's torch global for the W11 proxy, covering :592's "
            'torch.zeros(..., device=torch.device("cuda")) (value form, G-F) and :595/:600 '
            "torch.cuda.synchronize(), :604's torch.cuda.empty_cache() (torch.cuda->torch.npu);"
            "upstream function body not copied"
        ),
        risk="low: single re-entrant W11 engine, fully restored on exit; only rewrites the device argument and torch.cuda resolution",
        test="tests_npu/test_p1_helpers.py::test_pair_to_pair_proxy",
        work_item="W19",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P40",
        target="helpers.py::create_table_log",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: swap in the W11 proxy inside the call window, covering :635 torch.cuda.device_count() and "
            ":643/:644 torch.cuda.max_memory_allocated() / max_memory_reserved();"
            "upstream function body not copied (log_throughput looks up globals in the same module, so this entry works naturally)"
        ),
        risk="low: single re-entrant W11 engine, fully restored on exit; only rewrites torch.cuda resolution, no return-structure changes",
        test="tests_npu/test_p1_helpers.py::test_create_table_log_proxy",
        work_item="W19",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P41",
        target="helpers.py::get_profiler",
        kind="REPL",
        summary=(
            "NPU-side rewrite of the whole function: activities changed from [ProfilerActivity.CPU, ProfilerActivity.CUDA] to "
            "torch_npu.profiler's [CPU, NPU]; profile / tensorboard_trace_handler also go through "
            "torch_npu.profiler; torch.profiler.schedule and the nullcontext branch preserved verbatim;"
            "when torch_npu.profiler is unavailable it **explicitly refuses** (no silent downgrade to nullcontext)"
        ),
        risk=(
            "medium: REPL copies ~25 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "activities is an enum-member list that neither the proxy nor the torch.cuda mapping can cover -> must be REPL;"
            "import-time captures in nanotron.trainer need rebinding"
        ),
        test="tests_npu/test_p1_helpers.py::test_profiler_backend_npu",
        work_item="W19",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/helpers.py::get_profiler"
            "::blob=339fc78e052f8d615bb4d4647f1d1da6100c66be::ast=eb11b7cda37ac63f"
        ),
    )
)


# --------------------------------------------------------------------------- #
# W20 -- logging patches (v3 §1.4 rows P43-P46).
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu; applier = `nanotron.npu.patches.logging_`
# (one module implements four entries, exposing the `APPLYERS` mapping).
#
# Load order: after W19 -- the applier imports `nanotron.logging.base` /
# `nanotron.logging.timers`, and pulls trainer in when rebinding `nanotron.trainer`'s re-exports.
#
# Form notes:
#   * P43 is WRAP-PROXY -- `torch.cuda.reset_peak_memory_stats()` (base.py:292) raises directly on this CPU
#     torch; the proxy resolves `torch.cuda` to `torch.npu` and covers the 4 call sites.
#   * P44 is WRAP-COERCE (v3 §1.4 form column) -- implemented as "call upstream verbatim first, then append one line
#     torch_npu version", **without changing upstream imports** (shims make `import flash_attn` succeed).
#   * P45 is REPL -- start/end `torch.cuda.is_available()` is an if on a runtime method-call result,
#     the proxy cannot rewrite it; elapsed is a property and stays a property when restored. **Fingerprint pinned on TimerRecord.start**
#     (the fingerprint format addresses only one symbol; blob= covers the whole timers.py, so end/elapsed drift also fails fast).
#   * P46 is WRAP-COERCE -- after bind + apply_defaults map the `"npu"` alias to TimerType.CUDA
#     (v3 §1.4: TimerType.NPU needs no new member, use a sentinel); trainer.py's 8
#     `nanotron_timer(..., "cuda")` call sites remain untouched.
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P43",
        target="logging/base.py::log_memory",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY: inside the call window swap nanotron.logging.base's torch global for the W11 proxy, covering "
            ":285/:286/:287 torch.cuda.memory_allocated() / max_memory_allocated() / "
            "max_memory_reserved() and :292 torch.cuda.reset_peak_memory_stats()"
            "(the latter raises directly on this CPU torch, so log_memory is unreachable without the patch); upstream function body not copied"
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; only rewrites torch.cuda resolution;"
            "import-time captures in nanotron.logging / nanotron.trainer need rebinding"
        ),
        test="tests_npu/test_p1_logging.py::test_log_memory_npu",
        work_item="W20",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P44",
        target="logging/base.py::log_libraries_versions",
        kind="WRAP-COERCE",
        summary=(
            "wrapper calls upstream **verbatim** first (without changing upstream import flash_attn), then appends one line "
            "torch_npu version (rank0); when torch_npu is not importable it records a fallback event and prints None,"
            "never swallowing it silently"
        ),
        risk=(
            "low: upstream function body not copied, zero import changes; only appends one log line on rank0;"
            "when torch_npu is not importable it records a fallback event (does not raise); import-time captures in nanotron.logging / nanotron.trainer "
            "need rebinding"
        ),
        test="tests_npu/test_p1_logging.py::test_log_libraries_versions_appends_torch_npu",
        work_item="W20",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P45",
        target="logging/timers.py::TimerRecord.start|end|elapsed",
        kind="REPL",
        summary=(
            "NPU-side rewrite of three members: torch.cuda.is_available() / synchronize() / Event(enable_timing=True) "
            "all changed to get_device_module() (torch.npu); dummy / disabled short-circuits, CPU fallback branch,"
            "_cpu_total_time accounting preserved verbatim; elapsed is still a property"
        ),
        risk=(
            "medium: REPL copies ~75 upstream lines (three members) -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "the fingerprint addresses only one symbol and is pinned on TimerRecord.start; blob= covers the whole timers.py so end/elapsed "
            "drift also fails fast; the _cuda_events annotation List[tuple[torch.cuda.Event, ...]] stays as is"
            "(torch.cuda.Event class objects still exist on torch without CUDA, so annotation evaluation passes)"
        ),
        test="tests_npu/test_p1_logging.py::test_npu_timer",
        work_item="W20",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/logging/timers.py::TimerRecord.start"
            "::blob=e3603f1189c85fecd5e53d389d0d43f185841b78::ast=69fd8447b9b6da7a"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P46",
        target="logging/timers.py::Timers.__call__",
        kind="WRAP-COERCE",
        summary=(
            "WRAP-COERCE: after bind + apply_defaults (the default timer_type=TimerType.CUDA is therefore bound),"
            'map the "npu" string alias to TimerType.CUDA (P45\'s NPU-aware TimerRecord reads it as an'
            "accelerator event timer); **no new upstream enum member**, unknown strings still raise via upstream TimerType();"
            'trainer.py\'s 8 nanotron_timer(..., "cuda") call sites remain untouched.'
            "**The same applier also installs a lenient Timers.__new__** (only forwards to upstream __new__, ignoring extra args):"
            "upstream declares `def __new__(cls)`; the frozen v3 §2 W20 acceptance command `t = Timers('x')` raises "
            "TypeError on base (unrelated to NPU patches, also reproduced with `NANOTRON_DEVICE=cuda`); after installing, the command works;"
            "singleton semantics are preserved verbatim, `Timers()` is unaffected"
        ),
        risk=(
            "low: upstream function body not copied; only rewrites the timer_type argument; what is restored is the Timers class __call__,"
            "the process-wide singleton nanotron_timer takes effect naturally; unknown timer_type strings are not swallowed;"
            "the lenient __new__ is a **strict relaxation** (only accepts more args, changes no existing call behaviour), NPU-only, zero upstream file changes"
        ),
        test="tests_npu/test_p1_logging.py::test_timers_call_coerce",
        work_item="W20",
        enabled=True,
    )
)


# --------------------------------------------------------------------------- #
# W21 -- trainer patches (v3 §1.4 rows P47/P48 + v4.1 V4-06 gaps G-A/G-B's P51/P52).
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu; applier = `nanotron.npu.patches.trainer`
# (one module implements four entries, exposing the `APPLYERS` mapping).
#
# Enumerating all 8 Trainer sites once (v4.1 V4-06: G-A and G-B merged):
#   :549 (train's torch.cuda.empty_cache())           -> P52
#   :927 / :930 (memory_* in train_step_logs)         -> P52 (chained call window)
#   :1117 / :1118 (_init_model's torch.tensor(device="cuda")) -> P51
#   :1142 / :1143 / :1144 (_init_model's memory_*)    -> P51
#
# **P48 must land before P52**: P52 chain-wraps the current train_step_logs (i.e. P48's
# coerce wrapper), so P48's loss_avg coerce semantics stay on the call chain (P52 -> P48 -> upstream),
# never overridden by P52 (v4.1 §8 correction 9).
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P47",
        target="trainer.py::DistributedTrainer.__init__",
        kind="WRAP",
        summary=(
            "WRAP (after): run upstream __init__ verbatim, then append -- 1. [NPU] determinism log line;"
            "2. self._load_checkpoint_random_states() (base saves RNG in save_checkpoint but resume "
            "never restores it; this entry restores it on the NPU side, can be disabled with NANOTRON_NPU_RESTORE_RNG=0);"
            "3. self.configured_lrs snapshot (param_groups[i]['initial_lr'], the configured value before scheduling);"
            "4. self._restore_configured_lrs() (restore base_lrs only when the loaded scheduler drifted,"
            "current lr is recomputed by the scheduler's own get_lr()); both methods are attached to the instance with types.MethodType,"
            "without changing the upstream class definition"
        ),
        risk=(
            "medium: upstream function body not copied; but 2 adds resume-side RNG restore that base lacks (**semantic addition**,"
            "C15' resume bitwise must be re-run to confirm), 3/4 only act when base_lrs drift (no-op when consistent);"
            "all four append steps are try/except friendly and degrade to no-op when attributes are missing"
        ),
        test="tests_npu/test_p1_trainer.py::test_after_init_wraps",
        work_item="W21",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P48",
        target="trainer.py::DistributedTrainer.train_step_logs",
        kind="WRAP-COERCE",
        summary=(
            "WRAP-COERCE: after bind + apply_defaults, when loss_avg is None (PP>1 non-last stage has no loss)"
            "pass torch.zeros((), device=get_device()) instead, avoiding upstream loss_avg.item() crash;"
            "upstream function body not copied"
        ),
        risk=(
            "medium: PP>1 non-last stage lm_loss log value is therefore 0 (instead of crashing); PP=1 / last stage behaviour verbatim unchanged;"
            "after P52 this entry is still on the call chain (P52 -> P48 -> upstream), coerce semantics not overridden"
        ),
        test="tests_npu/test_p1_trainer.py::test_pp_nonlast_stage_logs",
        work_item="W21",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P51",
        target="trainer.py::DistributedTrainer._init_model",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY (v4.1 V4-06 gap G-A): inside the call window swap nanotron.trainer's torch global for the "
            'W11 proxy, covering :1117 / :1118 torch.tensor(num_params, device="cuda") / '
            'torch.tensor(size_params, device="cuda") (NPU training init hard crash) and :1142 / :1143 / :1144 '
            "torch.cuda.memory_allocated() / max_memory_allocated() / max_memory_reserved();"
            "upstream function body not copied"
        ),
        risk=(
            "low: single re-entrant W11 engine, fully restored on exit; only rewrites the device argument and torch.cuda resolution;"
            "torch.tensor is in DEVICE_FACTORIES, both string form and torch.device value form are covered"
        ),
        test="tests_npu/test_p1_trainer.py::test_init_model_sites_on_npu",
        work_item="W21",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P52",
        target="trainer.py::DistributedTrainer.train",
        kind="WRAP-PROXY",
        summary=(
            "WRAP-PROXY (v4.1 V4-06 gap G-B): swap in the W11 proxy inside the call window, covering :549 "
            "torch.cuda.empty_cache(); **the same applier** also chain-wraps the current "
            "train_step_logs (i.e. P48's coerce wrapper), covering :927 / :930 "
            "torch.cuda.memory_allocated() / max_memory_reserved();"
            "P48's loss_avg coerce therefore stays on the call chain (P52 -> P48 -> upstream) and is not overridden"
        ),
        risk=(
            "low-medium: single re-entrant W11 engine, fully restored on exit; registered target is DistributedTrainer.train"
            "(one ID one target); the train_step_logs window is chain-installed by the same applier,"
            "**so P52 must come after P48** (otherwise it would wrap the upstream function and lose coerce);"
            "the chained wrapper does bind + apply_defaults; the positional-argument signature of train_step_logs is unchanged"
        ),
        test="tests_npu/test_p1_trainer.py::test_train_and_step_logs_window",
        work_item="W21",
        enabled=True,
    )
)


# --------------------------------------------------------------------------- #
# Step 7b -- two blocking training-init fixes on the NPU side (v4.1 §6 R3: B-12 hit -> NPU-side REPL/WRAP only)
#
# Both root causes were measured by the step 7a C12'/C13'/C14'/C15' smoke runs:
#   * Root cause A (llama-specific): `models/llama.py:1095` passes `config.model` (ModelArgs) to
#     `StandardParametrizator(config: Config)` → `scaling/parametrization.py:51`
#     `self.std = config.model.init_method.std` → `AttributeError: 'ModelArgs' object has no
#     attribute 'model'`.  By contrast `models/qwen.py:961` passes the full `config`.
#     `git diff a1d47c7e..HEAD -- src/nanotron/models/llama.py src/nanotron/scaling/parametrization.py`
#     is empty -> public files are forbidden to change under R1 -> **P54 = REPL** (must change the call-argument semantics; WRAP cannot catch it).
#   * Root cause B (all models): `trainer.py:1067` performs an in-place operation on a **leaf param (requires_grad=True)**
#     `dist.all_reduce(..., op=AVG)` → `RuntimeError: a leaf Variable that requires grad is being
#     used in an in-place operation.`; `:1062`'s `@torch.no_grad()` belongs to
#     `llama.py:1081 init_model_randomly`'s decorator and **does not cover** :1067 (trainer.py has no no_grad at all).
#     Also reproduces on gloo/CPU -> not HCCL-specific. **P55 = WRAP** (zero-copy window, isomorphic to P02).
#
# P02 (the same kind of WRAP for `parallel/utils.py::initial_sync`) **is kept unchanged**, but its risk notes zero upstream callers.
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P54",
        target="models/llama.py::LlamaForTraining.init_model_randomly",
        kind="REPL",
        summary=(
            "REPL (copies ~58 upstream lines): **only change** = llama.py:1095's "
            "`parametrizator_cls(config=config.model)` → `parametrizator_cls(config=config)`"
            "(same as models/qwen.py:961), fixing `AttributeError: 'ModelArgs' object has no "
            "attribute 'model'` (StandardParametrizator reads config.model.init_method.std / "
            "config.parallelism.tp); the upstream `@torch.no_grad()` decorator (llama.py:1081) is re-entered equivalently"
            "under REPL as `with torch.no_grad():`"
        ),
        risk=(
            "medium: REPL copies ~58 upstream lines -> upstream drift risk (fingerprint pinned + selfcheck fail-fast);"
            "must be REPL because the defect is in a **call argument** in the middle of the function body (WRAP / WRAP-PROXY cannot reach it);"
            "CUDA side install() returns directly, method stays the upstream object (zero public-file changes)"
        ),
        test="tests_npu/test_p1_llama_init.py::test_llama_init_model_randomly_parametrizator",
        work_item="7b",
        enabled=True,
        # v4.1 V4-08 / W11b: mandatory for kind=="REPL".  Pinned against the live
        # `src/nanotron/models/llama.py` (blob id == `git hash-object src/nanotron/models/llama.py`);
        # bootstrap.selfcheck (`repl-fingerprint-match`) fails fast when the upstream file /
        # method drifts.
        upstream_fingerprint=(
            "replfp1::nanotron/models/llama.py::LlamaForTraining.init_model_randomly"
            "::blob=db8206448c2b9fdbf473114eacf24b1cf6baf4fa::ast=4417469f9632108a"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P55",
        target="trainer.py::DistributedTrainer._load_model_checkpoint",
        kind="WRAP",
        summary=(
            "WRAP: wrap the whole upstream call window in torch.no_grad(), making :1067's in-place dist.all_reduce(AVG) "
            "on a leaf param (requires_grad=True) legal (otherwise autograd raises "
            "`a leaf Variable that requires grad is being used in an in-place operation`);"
            "upstream function body not copied, semantics fully isomorphic to P02, but on a path that is **actually called**"
        ),
        risk=(
            "low: only changes the call window's grad mode, does not copy the function body (upstream drift cannot affect this entry);"
            "inside the window there is only weight loading (load_weights) / random init (already has no_grad) / parameter sync (all_reduce),"
            "none builds a graph, so no_grad does not change numeric semantics; P02 is kept unchanged (its target has zero upstream callers, noted in P02 risk)"
        ),
        test="tests_npu/test_p1_llama_init.py::test_load_model_checkpoint_no_grad_window",
        work_item="7b",
        enabled=True,
    )
)


# --------------------------------------------------------------------------- #
# Step 7b continued -- NPU-side REPL for the remaining 2 **Tensor instance method** `.to("cuda")` sites on the training path
# (v4.1 §2 V4-05 default route = NPU-side REPL, **do not enable G01 / G01-windowed**; §6 R3 forbids public-file changes)
#
# Root cause (7b measurement): `.to("cuda")` resolution goes through `type(tensor)`, which the W11 call-scoped proxy (only swaps the module-level
# `torch` global) **cannot catch**; G01 / G01-windowed are disabled by default per V4-05; P36/P37/P38/P53 do not cover
# `sanity_check_dataloader`, and P29/P31-P34 do not cover `serialize/main.py::save`.
#
# Whole-repo scan (base src, excluding npu/): only 4 Tensor-method `.to("cuda")` sites:
#   * `data/dataloader.py:58`        (training path, first micro-batch)      -> **P56**
#   * `serialize/main.py:184`        (training path, saving checkpoint)      -> **P57**
#   * `generation/decode.py:118/151` (inference path, not restored this round) -> **no patch**
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P56",
        target="data/dataloader.py::sanity_check_dataloader",
        kind="REPL",
        summary=(
            "REPL (copies upstream :25-99, **generator**, yield at :93): **only change** = :58's "
            '`v.to("cuda", memory_format=torch.contiguous_format, non_blocking=True)` → '
            "`v.to(get_device_str(), ...)`, fixing the first micro-batch's "
            "`AssertionError: Torch not compiled with CUDA enabled`);"
            "generator semantics and return structure (`yield micro_batch` / `except StopIteration: raise StopIteration`)"
            "preserved verbatim; `nanotron.data` re-export and `nanotron.trainer` (trainer.py:40 import-time capture)"
            "are both rebound"
        ),
        risk=(
            "medium: **copies the upstream function body -> drift risk, guarded by fingerprint fail-fast** (upstream_fingerprint pins "
            "data/dataloader.py blob + sanity_check_dataloader AST; bootstrap.selfcheck's "
            "repl-fingerprint-match fails fast on mismatch); must be REPL because :58 is a **Tensor instance method**"
            "that neither the W11 proxy nor WRAP can change; the generator must stay a generator function (REPL keeps yield);"
            "CUDA side install() returns directly, function stays the upstream object (zero public-file changes)"
        ),
        test="tests_npu/test_p1_tensor_to_repl.py::test_p56_sanity_check_dataloader_on_npu",
        work_item="7b2",
        enabled=True,
        # v4.1 V4-08 / W11b: mandatory for kind=="REPL".  Pinned against the live
        # `src/nanotron/data/dataloader.py` (blob id == `git hash-object src/nanotron/data/dataloader.py`).
        upstream_fingerprint=(
            "replfp1::nanotron/data/dataloader.py::sanity_check_dataloader"
            "::blob=2fc05226756492089f250c71484a131760f45442::ast=995817d7f6fdf151"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P57",
        target="serialize/main.py::save",
        kind="REPL",
        summary=(
            'REPL (copies upstream :49-205): **only change** = :184\'s `tensor = tensor.to("cuda")` -> '
            "`tensor = tensor.to(get_device_str())`, fixing tied-parameter optimizer-state sync when saving a checkpoint; "
            "`AssertionError: Torch not compiled with CUDA enabled`);"
            "upstream module-level names (save_weights / save_optimizer / save_lr_scheduler / save_meta / logger)"
            "are re-imported from the defining module inside the function, keeping the module torch-free at import time;"
            "`nanotron.serialize` (`import *` re-export) and `nanotron.trainer` (trainer.py:99 import-time capture)"
            "are both rebound"
        ),
        risk=(
            "medium: **copies the upstream function body -> drift risk, guarded by fingerprint fail-fast** (upstream_fingerprint pins "
            "serialize/main.py blob + save AST; bootstrap.selfcheck's repl-fingerprint-match "
            "fails fast on mismatch); must be REPL because :184 is a **Tensor instance method** that neither the W11 proxy nor WRAP can change;"
            ":184 only executes when sanity_checks=True and a tied NanotronParameter's optimizer state exists;"
            "CUDA side install() returns directly, function stays the upstream object (zero public-file changes)"
        ),
        test="tests_npu/test_p1_tensor_to_repl.py::test_p57_save_tied_optim_state_on_npu",
        work_item="7b2",
        enabled=True,
        # v4.1 V4-08 / W11b: mandatory for kind=="REPL".  Pinned against the live
        # `src/nanotron/serialize/main.py` (blob id == `git hash-object src/nanotron/serialize/main.py`).
        upstream_fingerprint=(
            "replfp1::nanotron/serialize/main.py::save"
            "::blob=e073aeaee897607e79a5371dda02be74d0d19ad4::ast=210ea0d9f6785aba"
        ),
    )
)


# --------------------------------------------------------------------------- #
# step 7b4 (C15') -- resume-path metadata load.
#
# Effective condition: NANOTRON_DEVICE==npu; applier = `nanotron.npu.patches.trainer`.
#
# Load order: **must come after P47** -- P58 chains on top of the current ``DistributedTrainer.__init__`` object
# (i.e. P47's after-wrap), so the rebinding window for ``nanotron.trainer.load_meta`` covers the whole upstream
# ``__init__`` body (including trainer.py:241's resume branch).
#
# Form notes: **WRAP (zero-copy)**. Not a single line of upstream ``__init__`` / ``load_meta`` is copied, so there is no
# REPL drift surface -> **no upstream_fingerprint needed** (registry only enforces it for kind=="REPL").
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P58",
        target="trainer.py::DistributedTrainer.__init__",
        kind="WRAP",
        summary=(
            "WRAP: inside the `DistributedTrainer.__init__` call window rebind `nanotron.trainer.load_meta`"
            "(trainer.py:96 import-time capture) to `npu_resume_load_meta`, so the resume branch"
            "(trainer.py:241) loads through `load_meta_with_legacy_migration`: parses `folder_accounting` from the current config's "
            "`data_stages` (P33 attaches it at runtime; dacite would drop the field),"
            "dummy/HF stages use global semantics instead of the strict per-folder assert; the module global is restored on window exit."
            "upstream `__init__` / `load_meta` function bodies **not copied**"
        ),
        risk=(
            "low: inside the window only one module global `nanotron.trainer.load_meta` is replaced (`finally` restores it;"
            "outside the window CUDA/CPU semantics are verbatim unchanged); upstream function body not copied -> no drift surface;"
            "no GPU branch, enum value or import is added or changed"
        ),
        test="tests_npu/test_p1_resume_load_meta.py::test_p58_resume_load_meta_migrates",
        work_item="7b4",
        enabled=True,
    )
)


# --------------------------------------------------------------------------- #
# step 7b5 -- CLM preprocessing on transformers >= 5.12.
#
# Effective condition: NANOTRON_DEVICE==npu; applier = `nanotron.npu.patches.data`.
#
# Form notes: **REPL**. Upstream ``data/processing.py::clm_process``'s ``:65`` calls
# ``tokenizer.batch_encode_plus(...)``, which transformers 5.12 removed (AttributeError);
# the whole training data preprocessing chain (run_train.py -> clm_process) must work on NPU, so the NPU side copies
# the function body and only replaces this one statement with the equivalent ``tokenizer(...)`` (same kwargs -> same
# ``{"input_ids": [[...]]}`` shape), all other statements preserved verbatim; drift is pinned by upstream_fingerprint.
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P59",
        target="data/processing.py::clm_process",
        kind="REPL",
        summary=(
            "REPL: `clm_process`'s `tokenizer.batch_encode_plus(texts, return_attention_mask=False, "
            "return_token_type_ids=False)` (processing.py:65) changed to the equivalent "
            "`tokenizer(texts, return_attention_mask=False, return_token_type_ids=False)`——"
            "transformers 5.12 removed `batch_encode_plus`; `__call__` is its official replacement and also returns "
            '`{"input_ids": [[...]]}`; `group_texts` / `_tokenize_and_group_texts` closures and '
            "the `raw_dataset.map(...)` call preserved verbatim; import-time captures in `nanotron.data` need rebinding"
        ),
        risk=(
            "medium: copies upstream function body -> drift risk, guarded by fingerprint fail-fast (upstream_fingerprint pins "
            "data/processing.py blob + clm_process AST; bootstrap.selfcheck's repl-fingerprint-match "
            "fails fast on mismatch); the only change is the tokenizer call statement, return structure unchanged;"
            "CUDA side install() returns directly, function stays the upstream object (zero public-file changes)"
        ),
        test="tests_npu/test_p1_data.py::test_p59_clm_process_equivalence",
        work_item="7b5",
        enabled=True,
        # v4.1 V4-08 / W11b: mandatory for kind=="REPL".  Pinned against the live
        # `src/nanotron/data/processing.py` (blob id == `git hash-object src/nanotron/data/processing.py`).
        upstream_fingerprint=(
            "replfp1::nanotron/data/processing.py::clm_process"
            "::blob=132cefe16f75c2046b840d0e0c8cd2f238e53daa::ast=1c7ab21348bc80da"
        ),
    )
)


# --------------------------------------------------------------------------- #
# step 7b6 -- the two upstream, public-file defects that block the REAL-DATA training path.
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu. Both are **device-independent** upstream bugs (`origin/main`
# has them too), so after NPU-side compensation **NPU works while CUDA keeps the upstream bug** -- this fork is explicitly
# recorded in src/nanotron/npu/patches/data.py (P59/P60/P61 notes).
#
# Form notes: both are **WRAP / WRAP-COERCE (zero-copy)**; not a single line of upstream function bodies is copied -> no REPL drift surface ->
# **no upstream_fingerprint needed** (registry only enforces it for kind=="REPL").
#
# Load order: P60 **must come after P37** -- it chains on top of the current `get_train_dataloader` object (i.e. P37's
# pin-memory wrapper), so P37's `signature.bind` never sees the alias; call chain = P60 -> P37 -> upstream.
# (P60 is registered last in this file; registry order == apply order, so this is satisfied automatically.)
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P60",
        target="data/dataloader.py::get_train_dataloader",
        kind="WRAP-COERCE",
        summary=(
            "WRAP-COERCE (upstream bug #1): `run_train.py:170` calls with `consumed_train_samples_stage=`,"
            "while `src/nanotron/data/dataloader.py:276` declares the parameter name `consumed_train_samples` -> "
            "a bare call raises `TypeError: got an unexpected keyword argument 'consumed_train_samples_stage'`"
            "(after P37 is installed it surfaces earlier in P37's signature.bind as `missing a required argument: "
            "'consumed_train_samples'`). The wrapper only renames the alias to the canonical name and forwards (value unchanged),"
            "**upstream function body not copied**; if both alias and canonical name appear, forward verbatim (upstream/P37 raises, never silently drops an argument);"
            "renames are recorded in patches.data.ALIAS_LOG; chained on top of P37 (P60 -> P37 -> upstream),"
            "`nanotron.data` re-exports and name captures in already-imported modules are both rebound"
        ),
        risk=(
            "low: upstream function body not copied (no drift surface); only rewrites the **name** of one kwarg, value forwarded verbatim;"
            "no-op when the canonical name already exists (no argument swallowing); CUDA/CPU processes return at install(),"
            "**keeping the upstream TypeError** (NPU-only compensation, fork recorded)"
        ),
        test="tests_npu/test_p1_data.py::test_p60_kwarg_alias_is_forwarded",
        work_item="7b6",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P61",
        target="trainer.py::DistributedTrainer._update_dataloader_based_on_training_stages",
        kind="WRAP",
        summary=(
            "WRAP (after, upstream bug #2): `trainer.py:576` calls `current_base_dl.dataset.get_consumption_stats()` "
            "**without hasattr protection** (the adjacent :565 `update_consumption_metrics` "
            "has protection; train_step_logs :887 also lacks it), and only `BlendableDataset` implements it -> "
            "CLM/SFT `datasets.Dataset` raises `AttributeError` at the first training step. The wrapper, after the upstream call "
            "**returns**, attaches a module-level stand-in to `self.current_base_dl.dataset` (the only assignment points are :436/:517),"
            "**only when the dataset itself lacks this method**; the stand-in returns `{}` -- the same shape as `BlendableDataset` "
            '`Dict[str, Dict[str, int]]` (`{folder_path: {"tokens": int}}`) but with zero entries (HF datasets have no '
            "folder_path), so the :580 loop writes nothing and `consumed_tokens_per_dataset_folder` stays `{}`,"
            "verbatim identical to the upstream hasattr-guarded result, without fabricating folder keys; datasets that already implement it "
            "(Nanoset's BlendableDataset) are **never touched**; the dummy path (no dataset attribute) is unaffected;"
            "the stand-in is a module-level function -> the dataset remains picklable for DataLoader workers"
        ),
        risk=(
            "low: upstream function body not copied (no drift surface); only adds one instance attribute, and only when the target method is missing;"
            "per-folder accounting semantics unchanged (HF stages already use the `folder_accounting=False` global semantics,"
            "see patches.serialize.build_stage_folder_accounting / P33 / P34 / P58);"
            "CUDA/CPU processes return at install(), **keeping the upstream AttributeError** (NPU-only compensation, fork recorded)"
        ),
        test="tests_npu/test_p1_trainer.py::test_p61_consumption_stats_guard",
        work_item="7b6",
        enabled=True,
    )
)


# --------------------------------------------------------------------------- #
# P2 generation -- ``position_ids`` wiring for the **generation** path.
#
# Effective condition (same for every entry): NANOTRON_DEVICE==npu; applier = `nanotron.npu.patches.position_ids`
# (one module implements six entries, exposing `APPLYERS`).
#
# Root cause (measured): ``generation/decode.py`` passes ``position_ids=`` at three call sites (:297 / :309 / :619),
# while the upstream model entry ``models/llama.py:907`` has signature
# ``LlamaModel.forward(self, input_ids, input_mask)`` -> text generation at ``decode.py:309``
# directly raises ``TypeError: LlamaModel.forward() got an unexpected keyword argument 'position_ids'``.
# The rotary layer **itself** already supports it (``llama.py:92-123``'s ``freqs_cis[position_ids]`` branch /
# ``llama.py:147-165``'s cos-sin); no layer simply forwarded it down -- the upstream feature was only half-wired.
#
# Form notes: all six are **REPL** (copy upstream function body + add optional parameters), so each pins
# ``upstream_fingerprint`` (v4.1 V4-08 / W11b; bootstrap.selfcheck's repl-fingerprint-match
# fails fast on mismatch). Must be REPL because it adds **new parameters** to existing functions -- WRAP cannot change signatures.
#
# Training path verbatim unchanged: training calls (``LlamaForTraining.forward`` -> ``self.model(input_ids=,
# input_mask=)``, llama.py:1067-1070) always pass ``position_ids=None``; in that case every REPL executes the same statements
# as upstream (including ``_forward_training``'s ``self.flash_rotary_embedding(...)``).
#
# Load order: the applier imports ``nanotron.models.llama`` (module-level ``from flash_attn import
# bert_padding``), so the shims (S1-S9b, bootstrap step 4) must already be installed; this group is registered at the end of the file,
# after P08/P09/P10 (entries also touching llama.py); the two modify **different attributes** and do not override each other.
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P62",
        target="models/llama.py::LlamaModel.forward",
        kind="REPL",
        summary=(
            "REPL (copies upstream :907-912, body is one delegating line): signature adds optional ``position_ids``,"
            "and makes ``input_mask`` optional (generation paths decode.py:297/:309/:619 **never pass input_mask**,"
            "so the upstream required parameter would TypeError before position_ids); both new parameters are forwarded verbatim to "
            "``forward_with_hidden_states``"
        ),
        risk=(
            "low: REPL copies 1 upstream line (fingerprint pinned + selfcheck fail-fast); training call "
            "``self.model(input_ids=, input_mask=)`` arguments unchanged and semantics unchanged;"
            "``input_mask=None`` can only come from the generation path (derives an all-True mask, see P63)"
        ),
        test="tests_npu/test_p2_position_ids.py::test_model_forward_accepts_position_ids",
        work_item="P2-generation",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/models/llama.py::LlamaModel.forward"
            "::blob=db8206448c2b9fdbf473114eacf24b1cf6baf4fa::ast=7c9a5fbc3221c52c"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P63",
        target="models/llama.py::LlamaModel.forward_with_hidden_states",
        kind="REPL",
        summary=(
            "REPL (copies upstream :914-936): **only change** = 1. when ``input_mask=None`` derive "
            "``ones_like(input_ids, dtype=bool)`` (generation paths do not pass a mask, pads remain in the sequence -- which is exactly "
            "the premise for ``decode.get_position_ids`` forcing positions before the last pad to 0);"
            "2. normalise ``position_ids`` to ``torch.long`` (get_position_ids returns int32, decode.py:182;"
            "shape [batch, seq] unchanged, decode.py:314 only uses shape) and pass it down layer by layer: when ``position_ids is None`` "
            "the decoder loop is **verbatim** upstream's ``encoder_block(**hidden_encoder_states)``;"
            "when non-None bypass ``PipelineBlock.forward``'s exact key-set assert (block.py:69-71,"
            "module_input_keys={'hidden_states','sequence_mask'}, llama.py:866) and call ``pp_block`` directly;"
            "non-compute stages of this rank / TensorPointer inputs always raise **NotImplementedError (never silently drop arguments)**"
        ),
        risk=(
            "medium: REPL copies ~20 upstream lines (fingerprint pinned + selfcheck fail-fast); bypassing PipelineBlock only happens in the "
            "``position_ids is not None`` generation branch, and only when this rank is the block's compute rank and "
            "both inputs are real tensors (PP=1 single card); PP>1 raises NotImplementedError instead of degrading;"
            "training path (position_ids=None) statements are verbatim identical to upstream"
        ),
        test="tests_npu/test_p2_position_ids.py::test_position_ids_is_threaded_to_every_decoder_block",
        work_item="P2-generation",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/models/llama.py::LlamaModel.forward_with_hidden_states"
            "::blob=db8206448c2b9fdbf473114eacf24b1cf6baf4fa::ast=371defce54744f1c"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P64",
        target="models/llama.py::LlamaDecoderLayer.forward",
        kind="REPL",
        summary=(
            "REPL (copies upstream :768-782): add optional ``position_ids`` and pass it down to ``_core_forward``;"
            "when ``position_ids is None`` keep upstream's ``self._checkpointed_forward(...)`` call verbatim;"
            "when non-None (generation, no backward) bypass the recompute wrapper and call ``_core_forward`` directly"
        ),
        risk=(
            "low: REPL copies ~15 upstream lines (fingerprint pinned + selfcheck fail-fast); recompute bypass only happens in the generation branch"
            "(no backward, recompute is meaningless); training path verbatim unchanged"
        ),
        test="tests_npu/test_p2_position_ids.py::test_decoder_layer_forwards_position_ids",
        work_item="P2-generation",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/models/llama.py::LlamaDecoderLayer.forward"
            "::blob=db8206448c2b9fdbf473114eacf24b1cf6baf4fa::ast=ff693c3c6dad7059"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P65",
        target="models/llama.py::LlamaDecoderLayer._core_forward",
        kind="REPL",
        summary=(
            "REPL (copies upstream :742-759): **only change** = ``self.attn(...)`` passes one extra "
            "``position_ids=`` (None in training); residual / layernorm / mlp statements preserved verbatim"
        ),
        risk=(
            "low: REPL copies ~17 upstream lines (fingerprint pinned + selfcheck fail-fast); upstream "
            "``_checkpointed_forward`` calls ``CheckpointFunction.apply(self._core_forward, True, "
            "hidden_states, sequence_mask)`` (llama.py:766); the new parameter has a default, training unaffected"
        ),
        test="tests_npu/test_p2_position_ids.py::test_core_forward_passes_position_ids_to_attention",
        work_item="P2-generation",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/models/llama.py::LlamaDecoderLayer._core_forward"
            "::blob=db8206448c2b9fdbf473114eacf24b1cf6baf4fa::ast=2a14c3900dd8d8f8"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P66",
        target="models/llama.py::CausalSelfAttention.forward",
        kind="REPL",
        summary=(
            "REPL (copies upstream :437-481, qkv projection + GQA/non-GQA split + store dispatch preserved verbatim):"
            "add optional ``position_ids`` and pass it to ``_forward_training``; the KV-cache branch"
            "(``store is not None`` -> ``_forward_inference``) is **not extended**; that branch receiving position_ids "
            "raises NotImplementedError directly (it derives positions from the store itself, never silently ignores them)"
        ),
        risk=(
            "medium: REPL copies ~45 upstream lines (fingerprint pinned + selfcheck fail-fast); training path (position_ids=None)"
            "statements verbatim unchanged; KV-cache branch behaviour unchanged (decode.py:293-294 already rejects use_cache=True)"
        ),
        test="tests_npu/test_p2_position_ids.py::test_attention_forward_threads_position_ids",
        work_item="P2-generation",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/models/llama.py::CausalSelfAttention.forward"
            "::blob=db8206448c2b9fdbf473114eacf24b1cf6baf4fa::ast=bd967ac29946e59a"
        ),
    )
)

register_patch(
    PatchSpec(
        id="P67",
        target="models/llama.py::CausalSelfAttention._forward_training",
        kind="REPL",
        summary=(
            "REPL (copies upstream :675-717): when ``position_ids is None`` follow upstream verbatim "
            "``self.flash_rotary_embedding(query_states, kv=key_value_states)`` (:683);"
            "when non-None switch to the **position_ids-aware** ``self.rotary_embedding`` -- "
            "``rope_interleaved=True`` hits the ``freqs_cis[position_ids]`` branch (:116-120),"
            "``rope_interleaved=False`` lets ``LlamaRotaryEmbedding.forward`` build "
            "cos/sin from position_ids (:154-165) then ``apply_rotary_pos_emb``; mask passing / flatten / "
            "``self.attention(...)`` / ``o_proj`` preserved verbatim"
        ),
        risk=(
            "medium: REPL copies ~42 upstream lines (fingerprint pinned + selfcheck fail-fast); the generation branch's rotary uses "
            "nanotron's own implementation instead of flash-attn's; they are semantically equivalent but not bitwise identical (docs/ascend_npu_training.md section 6 records the CUDA/NPU "
            "rotary difference); training path (position_ids=None) verbatim unchanged"
        ),
        test="tests_npu/test_p2_position_ids.py::test_rotary_receives_position_ids",
        work_item="P2-generation",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/models/llama.py::CausalSelfAttention._forward_training"
            "::blob=db8206448c2b9fdbf473114eacf24b1cf6baf4fa::ast=667317316084fd24"
        ),
    )
)


# --------------------------------------------------------------------------- #
# W1 generation -- make the **official** generation entry able to run at batch=1.
#
# Effective condition: NANOTRON_DEVICE==npu; applier = `nanotron.npu.patches.generation`
# (single-id module, `PATCH_ID` + `apply()`).
#
# Root cause (measured): ``run_generate.py:186`` **hardcodes** ``max_micro_batch_size=2`` in the ``decode_text(...)`` branch,
# and ``get_args()`` (``run_generate.py:60-68``) has **no** CLI flag to change it;
# the ``decode_tokenized`` branch (``:226``, batch=1) is only reached when ``AutoTokenizer is None``
# (``:157``). The official entry therefore always hits the batch>1 axis bug in ``decode.py:314`` (output out of order);
# "correct generation output" is unreachable through the delivery entry. Upstream files are forbidden to change (zero upstream diff hard constraint).
#
# Form notes: **WRAP (zero-copy)**. Not a single line of the upstream function body is copied -> no REPL drift surface -> **no
# upstream_fingerprint needed** (registry only enforces it for kind=="REPL").
#
# Payload chain: ``nanotron.npu.generate_entry`` parses the NPU-only flag ``--max-micro-batch-size`` ->
# strips it from argv (run_generate.py never sees it) -> writes ``NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE`` ->
# this entry reads it inside the ``decode_text`` call window and overrides the ``max_micro_batch_size`` kwarg.
# **No flag / variable not exported => forward verbatim => default behaviour byte-identical.**
#
# Load order: this entry is registered at the end of the file (registry order == apply order), after P06 / P01-P04 /
# P07-P18 / P62-P67 -- the applier eagerly imports ``nanotron.generation.decode``, which at module level imports
# ``from nanotron.models.llama import LlamaModel`` (llama.py already patched by P08/P09/P10/P54/P62-P67)
# and ``from flash_attn import bert_padding`` (shims S1/S1b, bootstrap step 4 before step 5).
# Training path unaffected: ``decode_text`` is only called on the generation path and forwards verbatim when the variable is unset.
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P68",
        target="generation/decode.py::decode_text",
        kind="WRAP",
        summary=(
            "WRAP (zero-copy): only when ``NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE`` is present and legal,"
            "override the ``max_micro_batch_size`` kwarg of ``decode_text`` (upstream run_generate.py:186 "
            "hardcodes 2 with no CLI flag, so the official entry can never reach batch=1); variable unset => "
            "``*args``/``**kwargs`` **forwarded verbatim** (default behaviour byte-identical); all other kwargs untouched;"
            "``decode_tokenized`` untouched; the returned generator returned verbatim (``@torch.inference_mode()`` "
            "decorated generator function, lazy semantics unchanged); variable present but illegal (0 / negative / non-integer)"
            "raises PatchError, **never silently falls back** to the upstream value"
        ),
        risk=(
            "low: upstream function body not copied (no drift surface); only rewrites the **value** of one kwarg, all other arguments forwarded verbatim;"
            "pure forwarding when the variable is unset (zero behaviour change); CUDA/CPU processes return at install(),"
            "``decode_text`` stays the upstream object (zero public-file changes); the applier eagerly imports "
            "``nanotron.generation.decode`` during install (its dependencies tqdm / nanotron.models.llama / flash_attn shim "
            "are all existing training-path dependencies, no new third-party library introduced)"
        ),
        test="tests_npu/test_p1_generate_batch_size.py::test_wrapper_overrides_only_max_micro_batch_size",
        work_item="W1-generation",
        enabled=True,
    )
)


# --------------------------------------------------------------------------- #
# PR-A2 -- StarCoder2 config gate: derived ``num_key_value_heads`` property.
#
# Root cause (measured): ``config/config.py::Config.__post_init__`` (:559-566) unconditionally reads
# ``self.model.model_config.num_key_value_heads`` for four head-count assertions, while
# ``config/models_config.py::Starcoder2Config`` (dataclass) only has ``num_kv_heads`` and
# ``multi_query`` / ``grouped_query`` switches, with no ``num_key_value_heads`` ->
# loading a StarCoder2 config raises ``AttributeError`` (upstream public file, R1 forbids changes).
#
# Form notes: **DICT-VALUE** (adds a derived read-only value on the class attribute table, without changing upstream dataclass fields,
# without changing ``Config.__post_init__`` and without copying any upstream function body => not REPL, no
# ``upstream_fingerprint``). applier = ``nanotron.npu.patches.starcoder2_config``
# (single-id module, `PATCH_ID` + `apply()`).
#
# Semantics (matching the actual attention in ``models/starcoder2.py``):
#   * ``multi_query is True`` -> 1 (``CausalSelfMQA`` uses a single KV head, ``kv_out_features =
#     d_qk + d_v``);
#   * otherwise ``num_kv_heads is not None`` -> ``num_kv_heads`` (``CausalSelfGQA`` uses
#     ``config.num_kv_heads`` as the KV head count; ``__post_init__`` for ``grouped_query=True``
#     requires ``num_kv_heads`` to be present);
#   * otherwise fall back to ``num_attention_heads`` (plain MHA case).
#   ``Starcoder2Config.__post_init__`` sets ``multi_query`` to True when ``multi_query=False`` and ``grouped_query=False``,
#   so the default instance takes the "MQA -> 1" branch.
#
# Idempotent: repeated apply detects the marked property already installed and returns immediately; if upstream later defines
# ``num_key_value_heads`` itself (already on the class attribute table) it fails fast (never overrides upstream semantics).
# --------------------------------------------------------------------------- #

register_patch(
    PatchSpec(
        id="P69",
        target="config/models_config.py::Starcoder2Config.num_key_value_heads",
        kind="DICT-VALUE",
        summary=(
            "Dynamically add a read-only derived property ``num_key_value_heads`` on ``Starcoder2Config``:"
            "``multi_query is True`` -> 1; otherwise ``num_kv_heads is not None`` -> ``num_kv_heads``;"
            "otherwise -> ``num_attention_heads``. Compensates for upstream ``Config.__post_init__`` unconditionally reading "
            "``model_config.num_key_value_heads`` while ``Starcoder2Config`` only has ``num_kv_heads``,"
            "which raises ``AttributeError``; does not change the upstream dataclass / ``Config.__post_init__``"
        ),
        risk=(
            "low: only affects attribute reads on ``Starcoder2Config`` instances (zero overlap with other model configs);"
            "the property is read-only (assignment raises AttributeError) and does not change the dataclass field set;"
            "if upstream adds ``num_key_value_heads`` in a future version -> applier fails fast at install time,"
            "never overrides it; no REPL copy, no upstream function-body drift surface"
        ),
        test="tests_npu/test_p1_starcoder2_config.py::test_property_semantics_after_apply",
        work_item="PR-A2",
        enabled=True,
    )
)

register_patch(
    PatchSpec(
        id="P70",
        target="models/starcoder2.py::Starcoder2ForTraining.init_model_randomly",
        kind="REPL",
        summary=(
            "REPL (copies upstream init_model_randomly): adds the MQA ``qkv.q`` / ``qkv.kv`` "
            "``nn.ParameterDict`` parameter branch (upstream only matches ``MQAColumnLinears`` itself, but "
            "named_parameters yields its child ParameterDict, causing every StarCoder2 training run to fail with "
            "``Parameter ... was not initialized``); the rest of the init logic preserved verbatim"
        ),
        risk=(
            "medium: REPL copies ~65 upstream lines (fingerprint pinned + selfcheck fail-fast);"
            "only adds the ParameterDict branch, other module init semantics unchanged;"
            "CUDA/CPU processes do not activate install(), StarCoder2 upstream behaviour unchanged"
        ),
        test="tests_npu/test_p1_starcoder2_config.py::test_p70_registered",
        work_item="PR-A2",
        enabled=True,
        upstream_fingerprint=(
            "replfp1::nanotron/models/starcoder2.py::Starcoder2ForTraining.init_model_randomly"
            "::blob=7100351de5a405d10b15b09ac732ed49a85089b5::ast=f7ab3710acc6ee3e"
        ),
    )
)
