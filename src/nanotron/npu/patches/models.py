"""W14 (models half) -- NPU patches for ``nanotron.models.llama`` / ``nanotron.models.starcoder2``.

Targets (plan §1.4 rows P08-P13)
--------------------------------
=========  ==================  ==========================================================
id         kind                target
=========  ==================  ==========================================================
``P08``    **REPL**            ``models/llama.py::RotaryEmbedding.init_rotary_embeddings``
``P09``    WRAP-PROXY          ``models/llama.py::LlamaRotaryEmbedding.__init__``
``P10``    WRAP-PROXY          ``models/llama.py::LlamaModel.__init__``
``P11``    WRAP-PROXY          ``models/starcoder2.py::StarcoderRotaryEmbedding.__init__``
``P12``    **REPL**            ``models/starcoder2.py::StarcoderRotaryEmbedding.init_rotary_embeddings``
``P13``    WRAP-PROXY          ``models/starcoder2.py::GPTModel.__init__``
``P54``    **REPL**            ``models/llama.py::LlamaForTraining.init_model_randomly``
=========  ==================  ==========================================================

Why each one is needed on NPU
-----------------------------
* **P08 (REPL)** -- ``init_rotary_embeddings`` has three CUDA device literals
  (``llama.py:72`` factory, ``llama.py:83`` ``.to("cuda")``, ``llama.py:85`` factory) and
  the assert ``self.freqs_cis.device.type == "cuda"`` (``llama.py:75``).  ``.to("cuda")``
  is a **Tensor instance method** -- it resolves through ``type(tensor)``, so the W11
  call-scoped proxy (which only swaps a module's ``torch`` global) can never reach it,
  and v4.1 V4-05 keeps G01 / ``G01-windowed`` disabled.  A REPL is therefore the only
  shape that can cover this function, exactly as plan §1.4 row P08 says.
* **P09 (WRAP-PROXY)** -- ``LlamaRotaryEmbedding.__init__`` immediately calls
  ``self.init_rotary_embeddings()``, which allocates ``torch.empty(..., device="cuda")``
  (``llama.py:140``).  The proxy scope is opened on the ``nanotron.models.llama`` module
  for the duration of ``__init__``, and because the nested method resolves ``torch``
  through that same module global, the literal is rewritten with **zero copy** of the
  upstream body.
* **P10 (WRAP-PROXY)** -- ``LlamaModel.__init__`` builds ``P2P(..., device=torch.device("cuda"))``
  (``llama.py:827``).  ``P2P.__init__`` allocates its metadata buffers on that device
  immediately, so this must be ``torch.device("npu")`` before the constructor runs.
  This is the **value form** (``torch.device`` object) of v4.1 G-F.
* **P11 (WRAP-PROXY)** -- ``StarcoderRotaryEmbedding.__init__`` registers the ``inv_freq``
  buffer.  The upstream body writes ``torch.empty(head_dim // 2, dtype=torch.float)``
  **without any device**, so the buffer lands on CPU; plan §1.4 row P11 asks this patch to
  "cover ``inv_freq``'s device".  The wrapper therefore does two things: it opens the W11
  proxy scope over ``nanotron.models.starcoder2`` (so any device literal inside the call
  window -- none today -- is rewritten) and, after the upstream ``__init__`` returned, it
  moves the freshly registered ``inv_freq`` buffer onto the active backend device.  Without
  that, ``cos_sin()`` could mix a CPU ``inv_freq`` with an NPU ``t`` before
  ``init_rotary_embeddings()`` (P12) has replaced it.
* **P12 (REPL)** -- ``init_rotary_embeddings`` asserts ``self.inv_freq.device.type == "cuda"``
  (``starcoder2.py:120``) and allocates ``torch.arange(..., device="cuda")``
  (``starcoder2.py:127``).  The assert is a runtime string comparison the proxy never
  rewrites -> REPL (assert deleted, ``device`` -> active backend, dtype asserts kept).
* **P13 (WRAP-PROXY)** -- ``GPTModel.__init__`` builds ``P2P(..., device=torch.device("cuda"))``
  (``starcoder2.py:1270``), same value-form case as P10.
* **P54 (REPL)** -- ``llama.LlamaForTraining.init_model_randomly`` passes ``config.model``
  (a :class:`~nanotron.config.ModelArgs`) to a parametrizator whose signature is
  ``(config: Config)``: ``StandardParametrizator.__init__`` reads ``config.model.init_method.std``
  (``scaling/parametrization.py:51``) and ``config.parallelism.tp`` (``:53``), so **every**
  ``RandomInit`` llama run dies with ``AttributeError: 'ModelArgs' object has no attribute
  'model'``.  The sibling ``models/qwen.py:961`` passes the **full** ``config`` -- that is the
  fix.  A REPL is required because the defect is a *call argument* in the middle of the body:
  no call-window wrapper can reach it without copying the body (v4.1 §6 R3 -- public file,
  ``git diff a1d47c7e..HEAD`` is empty, so only an npu-side REPL/WRAP is allowed).

Explicitly **not** implemented here
-----------------------------------
* **P14-P18** (qwen / base / moe) -- outside this step's scope.
* **G01 / G02** -- global torch patches stay disabled (v4.1 V4-05).  P08 is a REPL
  precisely *because* the windowed ``Tensor.to`` patch is not enabled.
* **E01** -- single landing point is ``bootstrap._install_npu`` (v4.1 V4-10); not duplicated.

REPL drift protection (v4.1 V4-08 / W11b)
-----------------------------------------
``P08``, ``P12`` and ``P54`` copy upstream bodies, so all three registry entries pin an
``upstream_fingerprint``; ``bootstrap.selfcheck`` (``repl-fingerprint-match``) fails fast
when the upstream file / target function drifts.

Activation guard
----------------
Every applier calls :func:`nanotron.npu.patches.require_npu_opt_in` **before** anything
else (including before ``torch`` and the target modules are imported), so a CUDA/CPU
process that calls ``apply_patch`` is refused with
:class:`~nanotron.npu.patches.PatchError` and nothing is patched.  This module is
**torch-free at import time** (D1 ①, C2' / C4').

Multi-patch module
------------------
This module implements seven registry ids, so it exposes the :data:`APPLYERS` mapping
consumed by :func:`nanotron.npu.patches.apply_patch`.
"""

from __future__ import annotations

import functools
import importlib
from typing import Any, Callable, Dict, Optional, Tuple

from nanotron.npu import coverage as _coverage
from nanotron.npu.patches import PatchError, require_npu_opt_in

__all__ = [
    "PATCH_IDS",
    "APPLYERS",
    "P08",
    "P09",
    "P10",
    "P11",
    "P12",
    "P13",
    "P54",
    "LLAMA_MODULE",
    "STARCODER_MODULE",
    "UPSTREAM_TARGETS",
    "npu_llama_init_rotary_embeddings",
    "npu_starcoder_init_rotary_embeddings",
    "npu_llama_init_model_randomly",
    "apply_p08",
    "apply_p09",
    "apply_p10",
    "apply_p11",
    "apply_p12",
    "apply_p13",
    "apply_p54",
    "apply",
    "is_applied",
]


P08 = "P08"
P09 = "P09"
P10 = "P10"
P11 = "P11"
P12 = "P12"
P13 = "P13"
#: step 7b -- llama parametrizator argument fix (upstream base bug, v4.1 §6 R3).
P54 = "P54"

#: registry ids implemented by this module, in apply order.
PATCH_IDS = (P08, P09, P10, P11, P12, P13, P54)

LLAMA_MODULE = "nanotron.models.llama"
STARCODER_MODULE = "nanotron.models.starcoder2"

#: Marker attribute stamped on every wrapper installed by this module.
_PATCH_MARK = "__nanotron_npu_patch__"

#: ``patch id -> the upstream object that was replaced / wrapped`` (audit + test evidence).
UPSTREAM_TARGETS: "Dict[str, Any]" = {}


# --------------------------------------------------------------------------- #
# target resolution helpers
# --------------------------------------------------------------------------- #


def _import(module_name: str, patch_id: str):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - defensive
        raise PatchError(f"{patch_id}: target module {module_name} is not importable: {exc}") from exc


def _class_attr(module_name: str, class_name: str, attribute: str, patch_id: str) -> Tuple[Any, Any]:
    """Resolve ``module.class.attribute`` and return ``(cls, current_value)``."""
    module = _import(module_name, patch_id)
    cls = getattr(module, class_name, None)
    if cls is None:
        raise PatchError(f"{patch_id}: {module_name} does not provide {class_name}")
    current = getattr(cls, attribute, None)
    if current is None:
        raise PatchError(f"{patch_id}: {class_name} does not provide {attribute}()")
    return cls, current


def _already_applied(obj: Any, patch_id: str) -> bool:
    return getattr(obj, _PATCH_MARK, None) == patch_id


def _install_proxy_wrapper(
    patch_id: str,
    module_name: str,
    class_name: str,
    attribute: str,
    post_call: Optional[Callable[[Any], None]] = None,
) -> None:
    """Install a ``WRAP-PROXY`` wrapper on ``module.class.attribute`` (idempotent).

    The wrapper routes the upstream callable through the W11 engine
    (:func:`nanotron.npu.patches._torch_proxy.wrap_call`), i.e. the upstream body is
    **never copied** -- only the target module's ``torch`` global is swapped for the
    device-literal rewriting proxy for the duration of that one call.

    ``post_call`` (optional) runs on the instance **after** the upstream callable
    returned; it is how P11 lands the ``inv_freq`` buffer on the accelerator.
    """
    require_npu_opt_in(patch_id)
    from nanotron.npu.patches._torch_proxy import wrap_call

    module = _import(module_name, patch_id)
    cls, current = _class_attr(module_name, class_name, attribute, patch_id)
    if _already_applied(current, patch_id):
        return
    UPSTREAM_TARGETS[patch_id] = current

    proxied = wrap_call(current, module=module)
    # L3 observability: stamp the proxy wrapper too, so the hit counter of ``wrap_call``
    # attributes the call to this patch id even when an outer wrapper is installed below.
    setattr(proxied, _PATCH_MARK, patch_id)
    if post_call is None:
        wrapper = proxied
    else:

        @functools.wraps(current)
        def wrapper(*args: Any, **kwargs: Any) -> Any:  # noqa: F811 - deliberate rebinding
            result = proxied(*args, **kwargs)
            # ``args[0]`` is the instance for a plain method (``__init__`` included).
            post_call(args[0])
            return result

    setattr(wrapper, _PATCH_MARK, patch_id)
    wrapper.__nanotron_npu_wrapped__ = current  # type: ignore[attr-defined]
    setattr(cls, attribute, wrapper)


# --------------------------------------------------------------------------- #
# P08 -- llama.RotaryEmbedding.init_rotary_embeddings (REPL)
# --------------------------------------------------------------------------- #


def npu_llama_init_rotary_embeddings(self) -> None:
    """NPU replacement of ``nanotron.models.llama.RotaryEmbedding.init_rotary_embeddings``.

    Byte-for-byte the upstream body except that the three CUDA device literals become the
    active backend device (``"npu"``) and the ``assert self.freqs_cis.device.type == "cuda"``
    of ``llama.py:75`` is deleted.  ``llama.py:83`` is a **Tensor** ``.to("cuda")`` call,
    which no module-global ``torch`` proxy can reach -- this is exactly why the row is a
    REPL and not a WRAP-PROXY.

    The CPU-side computation of ``freqs`` (``torch.arange(..., device="cpu")``) is kept
    verbatim: upstream deliberately computes it on CPU "otherwise different results with
    Transformers".
    """
    # Imported inside the function on purpose: this module must stay torch-free at import.
    import torch

    from nanotron.npu.device import get_device_str

    _coverage.record_hit(P08)  # L3 observability (additive)
    if self._initialized_buffer is True:
        # Buffer if already initialized
        return
    device = get_device_str()
    self.register_buffer(
        "freqs_cis",
        torch.empty(self.end, self.dim // 2, 2, dtype=torch.float, device=device),
        persistent=False,
    )
    # P08: upstream asserts ``self.freqs_cis.device.type == "cuda"`` here (llama.py:75);
    # deleted per plan §1.4 row P08 -- the buffer is created on the active backend above.
    # TODO @nouamane: One we figure out how to do the DTypeInvariantTensor, this can be removed and changed to an assert
    if self.freqs_cis.dtype != torch.float:
        self.freqs_cis = self.freqs_cis.to(torch.float)
    assert self.freqs_cis.dtype == torch.float
    freqs = 1.0 / (
        self.theta ** (torch.arange(0, self.dim, 2, dtype=torch.float, device="cpu")[: (self.dim // 2)] / self.dim)
    ).to(
        device
    )  # should be computed on CPU, otherwise different results with Transformers.
    t = torch.arange(self.end, device=device)
    freqs = torch.outer(t, freqs).float()
    complex_freqs = torch.polar(torch.ones_like(freqs), freqs)
    freqs = torch.view_as_real(complex_freqs)
    self.freqs_cis.copy_(freqs)
    self._initialized_buffer = True


def apply_p08() -> None:
    """Replace ``llama.RotaryEmbedding.init_rotary_embeddings`` with the NPU version."""
    require_npu_opt_in(P08)
    cls, current = _class_attr(LLAMA_MODULE, "RotaryEmbedding", "init_rotary_embeddings", P08)
    if current is npu_llama_init_rotary_embeddings:
        return  # already applied
    UPSTREAM_TARGETS[P08] = current
    cls.init_rotary_embeddings = npu_llama_init_rotary_embeddings  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# P09 / P10 -- llama WRAP-PROXY
# --------------------------------------------------------------------------- #


def apply_p09() -> None:
    """Route ``llama.LlamaRotaryEmbedding.__init__`` through the W11 proxy (zero copy).

    The call window covers the nested ``self.init_rotary_embeddings()``, whose
    ``torch.empty(..., device="cuda")`` (``llama.py:140``) resolves ``torch`` through the
    ``nanotron.models.llama`` module global that the proxy replaces.
    """
    _install_proxy_wrapper(P09, LLAMA_MODULE, "LlamaRotaryEmbedding", "__init__")


def apply_p10() -> None:
    """Route ``llama.LlamaModel.__init__`` through the W11 proxy (zero copy).

    Covers ``P2P(parallel_context.pp_pg, device=torch.device("cuda"))`` (``llama.py:827``)
    -- the ``torch.device`` **value form** (v4.1 G-F).  ``P2P.__init__`` allocates its
    metadata buffers on that device immediately.
    """
    _install_proxy_wrapper(P10, LLAMA_MODULE, "LlamaModel", "__init__")


# --------------------------------------------------------------------------- #
# P11 -- starcoder2.StarcoderRotaryEmbedding.__init__ (WRAP-PROXY + device landing)
# --------------------------------------------------------------------------- #


def _land_inv_freq_on_active_device(instance: Any) -> None:
    """Move the freshly registered ``inv_freq`` buffer onto the active backend device.

    Upstream registers it as ``torch.empty(head_dim // 2, dtype=torch.float)`` -- **no
    device**, therefore CPU (plan §1.4 row P11: "cover the ``device`` of ``inv_freq``").  The
    buffer is ``persistent=False`` and is replaced wholesale by
    ``init_rotary_embeddings`` (P12), so moving it is side-effect free for checkpoints,
    and it keeps ``cos_sin()`` from mixing a CPU ``inv_freq`` with an NPU ``t``.
    """
    from nanotron.npu.device import get_device, get_device_str

    buffer = getattr(instance, "inv_freq", None)
    if buffer is None or not hasattr(buffer, "device"):
        return  # not a tensor (should not happen) -> leave the upstream state alone
    if buffer.device.type == get_device_str():
        return
    instance.inv_freq = buffer.to(get_device())


def apply_p11() -> None:
    """Route ``starcoder2.StarcoderRotaryEmbedding.__init__`` through the W11 proxy."""
    _install_proxy_wrapper(
        P11,
        STARCODER_MODULE,
        "StarcoderRotaryEmbedding",
        "__init__",
        post_call=_land_inv_freq_on_active_device,
    )


# --------------------------------------------------------------------------- #
# P12 -- starcoder2.StarcoderRotaryEmbedding.init_rotary_embeddings (REPL)
# --------------------------------------------------------------------------- #


def npu_starcoder_init_rotary_embeddings(self) -> None:
    """NPU replacement of ``StarcoderRotaryEmbedding.init_rotary_embeddings``.

    Byte-for-byte the upstream body except that (a) the ``assert self.inv_freq.device.type
    == "cuda"`` of ``starcoder2.py:120`` is deleted -- the incoming buffer's device is not
    ours to dictate (P11 lands it on the accelerator, but a directly constructed module may
    still hold a CPU buffer) and a device assert would be a *false* constraint on NPU --
    and (b) the ``torch.arange(..., device="cuda")`` of ``starcoder2.py:127`` becomes the
    active backend device.  The two dtype asserts are kept verbatim.
    """
    # Imported inside the function on purpose: this module must stay torch-free at import.
    import torch

    from nanotron.npu.device import get_device_str

    _coverage.record_hit(P12)  # L3 observability (additive)
    if self._initialized_buffer is True:
        # Buffer if already initialized
        return

    # P12: upstream asserts ``self.inv_freq.device.type == "cuda"`` here (starcoder2.py:120);
    # deleted per plan §1.4 row P12 (see docstring).
    # TODO @nouamane: One we figure out how to do the DTypeInvariantTensor, this can be removed and changed to an assert
    if self.inv_freq.dtype != torch.float:
        self.inv_freq = self.inv_freq.to(torch.float)
    assert self.inv_freq.dtype == torch.float

    self.inv_freq = 1.0 / (
        self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float, device=get_device_str()) / self.head_dim)
    )

    self._initialized_buffer = True


def apply_p12() -> None:
    """Replace ``StarcoderRotaryEmbedding.init_rotary_embeddings`` with the NPU version."""
    require_npu_opt_in(P12)
    cls, current = _class_attr(STARCODER_MODULE, "StarcoderRotaryEmbedding", "init_rotary_embeddings", P12)
    if current is npu_starcoder_init_rotary_embeddings:
        return  # already applied
    UPSTREAM_TARGETS[P12] = current
    cls.init_rotary_embeddings = npu_starcoder_init_rotary_embeddings  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# P13 -- starcoder2.GPTModel.__init__ (WRAP-PROXY)
# --------------------------------------------------------------------------- #


def apply_p13() -> None:
    """Route ``starcoder2.GPTModel.__init__`` through the W11 proxy (zero copy).

    Covers ``P2P(parallel_context.pp_pg, device=torch.device("cuda"))``
    (``starcoder2.py:1270``) -- the ``torch.device`` value form, same as P10.
    """
    _install_proxy_wrapper(P13, STARCODER_MODULE, "GPTModel", "__init__")


# --------------------------------------------------------------------------- #
# P54 -- llama.LlamaForTraining.init_model_randomly (REPL, parametrizator argument)
# --------------------------------------------------------------------------- #


def npu_llama_init_model_randomly(self, config) -> None:
    """NPU replacement of ``nanotron.models.llama.LlamaForTraining.init_model_randomly``.

    Byte-for-byte the upstream body **except** ``llama.py:1095``:

    * upstream -- ``parametrizator = parametrizator_cls(config=config.model)``
    * here     -- ``parametrizator = parametrizator_cls(config=config)``

    ``StandardParametrizator.__init__`` is annotated ``(config: Config)`` and reads
    ``config.model.init_method.std`` / ``config.model.model_config.*`` /
    ``config.parallelism.tp`` (``scaling/parametrization.py:51-55``); handing it the
    ``ModelArgs`` therefore raises ``AttributeError: 'ModelArgs' object has no attribute
    'model'``.  ``models/qwen.py:961`` passes the full ``config`` and works, which is the
    reference for this fix.

    The upstream ``@torch.no_grad()`` decorator (``llama.py:1081``) cannot survive a REPL
    (a plain function is assigned to the class), so the same autograd mode is re-entered
    explicitly here -- the body never builds a graph in either version.
    """
    # Imported inside the function on purpose: this module must stay torch-free at import.
    import logging as _stdlib_logging

    import torch

    from nanotron.config.models_config import RandomInit, SpectralMupInit
    from nanotron.logging import log_rank
    from nanotron.models import llama as _llama
    from nanotron.parallel.parameters import NanotronParameter
    from nanotron.scaling.parametrization import SpectralMupParametrizator, StandardParametrizator

    logger = _llama.logger

    _coverage.record_hit(P54)  # L3 observability (additive)
    with torch.no_grad():
        init_method = config.model.init_method
        if isinstance(init_method, RandomInit):
            parametrizator_cls = StandardParametrizator
        elif isinstance(init_method, SpectralMupInit):
            parametrizator_cls = SpectralMupParametrizator
        else:
            raise ValueError(f"Unknown init method {init_method}")

        # P54: the **only** change vs base -- the full ``config`` (models/qwen.py:961).
        parametrizator = parametrizator_cls(config=config)

        log_rank(
            f"Parametrizing model parameters using {parametrizator.__class__.__name__}",
            logger=logger,
            level=_stdlib_logging.INFO,
            rank=0,
        )

        model = self
        initialized_parameters = set()
        # Handle tensor parallelism
        module_id_to_prefix = {id(module): f"{module_name}." for module_name, module in model.named_modules()}
        # Fix the root_model
        module_id_to_prefix[id(model)] = ""

        for param_name, param in model.named_parameters():
            assert isinstance(param, NanotronParameter)

            module_name, param_name = param_name.rsplit(".", 1)

            if param.is_tied:
                tied_info = param.get_tied_info()
                full_param_name = tied_info.get_full_name_from_module_id_to_prefix(
                    module_id_to_prefix=module_id_to_prefix
                )
            else:
                full_param_name = f"{module_name}.{param_name}"

            if full_param_name in initialized_parameters:
                # Already initialized
                continue

            module = model.get_submodule(module_name)
            parametrizator.parametrize(param_name, module)

            assert full_param_name not in initialized_parameters
            initialized_parameters.add(full_param_name)

        assert initialized_parameters == {
            param.get_tied_info().get_full_name_from_module_id_to_prefix(module_id_to_prefix=module_id_to_prefix)
            if param.is_tied
            else name
            for name, param in model.named_parameters()
        }, f"Somehow the initialized set of parameters don't match:\n - Expected: { {name for name, _ in model.named_parameters()} }\n - Got: {initialized_parameters}"


def apply_p54() -> None:
    """Replace ``llama.LlamaForTraining.init_model_randomly`` with the NPU version."""
    require_npu_opt_in(P54)
    cls, current = _class_attr(LLAMA_MODULE, "LlamaForTraining", "init_model_randomly", P54)
    if current is npu_llama_init_model_randomly:
        return  # already applied
    UPSTREAM_TARGETS[P54] = current
    cls.init_model_randomly = npu_llama_init_model_randomly  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# applier wiring
# --------------------------------------------------------------------------- #

#: registry id -> applier, consumed by :func:`nanotron.npu.patches.apply_patch`.
APPLYERS: "Dict[str, Callable[[], None]]" = {
    P08: apply_p08,
    P09: apply_p09,
    P10: apply_p10,
    P11: apply_p11,
    P12: apply_p12,
    P13: apply_p13,
    P54: apply_p54,
}


def apply(patch_id: Optional[str] = None) -> None:
    """Apply one (or every) patch of this module -- convenience entry point.

    ``apply()`` applies P08..P54 in :data:`PATCH_IDS` order; ``apply("P10")`` applies one.
    Each applier runs its own :func:`require_npu_opt_in` guard first.
    """
    ids = PATCH_IDS if patch_id is None else (patch_id,)
    for entry_id in ids:
        applier = APPLYERS.get(entry_id)
        if applier is None:
            raise PatchError(f"unknown patch id {entry_id!r} (known: {list(PATCH_IDS)})")
        applier()


#: ``patch id -> (module, class, attribute)`` for the identity check below.
_TARGETS: "Dict[str, Tuple[str, str, str]]" = {
    P08: (LLAMA_MODULE, "RotaryEmbedding", "init_rotary_embeddings"),
    P09: (LLAMA_MODULE, "LlamaRotaryEmbedding", "__init__"),
    P10: (LLAMA_MODULE, "LlamaModel", "__init__"),
    P11: (STARCODER_MODULE, "StarcoderRotaryEmbedding", "__init__"),
    P12: (STARCODER_MODULE, "StarcoderRotaryEmbedding", "init_rotary_embeddings"),
    P13: (STARCODER_MODULE, "GPTModel", "__init__"),
    P54: (LLAMA_MODULE, "LlamaForTraining", "init_model_randomly"),
}


def is_applied(patch_id: str) -> bool:
    """True when the NPU version is the live target of ``patch_id``.

    Safe on any process: a target module that cannot be imported simply means "not applied".
    """
    target = _TARGETS.get(patch_id)
    if target is None:
        raise PatchError(f"unknown patch id {patch_id!r} (known: {list(PATCH_IDS)})")
    module_name, class_name, attribute = target
    try:
        _, current = _class_attr(module_name, class_name, attribute, patch_id)
    except PatchError:
        return False
    if patch_id == P08:
        return current is npu_llama_init_rotary_embeddings
    if patch_id == P12:
        return current is npu_starcoder_init_rotary_embeddings
    if patch_id == P54:
        return current is npu_llama_init_model_randomly
    return _already_applied(current, patch_id)
