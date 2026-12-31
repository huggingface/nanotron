"""Construction helpers for ``sys.modules`` shadow modules (plan §1.3, W10).

D1 ① forbids ``sitecustomize`` / ``sys.meta_path`` / ``builtins.__import__`` hooks, so a
shadow module is built **explicitly** and written into ``sys.modules``.  Nothing in this
module can make an import succeed that was not explicitly installed by
:func:`nanotron.npu.shims.install_all`.

Invariants enforced here
------------------------
* every shadow module carries :data:`nanotron.npu.bootstrap.SHIM_MARKER` (its registry
  shim id) in its ``__dict__``, so :func:`nanotron.npu.bootstrap.selfcheck` can prove
  that no *unregistered* shadow module exists in the process;
* a **real** module is never overridden: :func:`family_blocked` refuses a whole module
  family as soon as the real top-level package is importable, or as soon as one of the
  family keys already holds a non-shadow module;
* re-installing an already installed family is a no-op (idempotent), so
  ``bootstrap.install()`` can be called more than once.

A shadow module is a plain :class:`types.ModuleType` with a synthetic
:class:`importlib.machinery.ModuleSpec` (``loader=None``): CPython resolves ``import x.y``
and ``from x.y import z`` out of ``sys.modules`` before it ever touches the file system,
so a fully populated ``sys.modules`` is enough for the whole import surface -- no finder
is needed.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import sys
import types
from typing import Callable, Dict, Iterable, Mapping, Optional, Set, Tuple

from nanotron.npu.bootstrap import SHIM_MARKER
from nanotron.npu.registry import ShimSpec

__all__ = [
    "ShimError",
    "Resolver",
    "is_shadow_module",
    "shim_id_of",
    "real_package_available",
    "family_blocked",
    "package_keys",
    "make_shadow_module",
    "publish",
    "install_family",
]


class ShimError(RuntimeError):
    """A shadow module could not be built, or would violate a shim invariant."""


#: ``resolver(key, symbol) -> value`` -- how one exposed symbol of one key is produced.
Resolver = Callable[[str, str], object]


def is_shadow_module(module: object) -> bool:
    """True when ``module`` was created by this shim layer (carries the marker)."""
    # ``module.__dict__`` instead of ``getattr``: some third-party modules implement a
    # ``__getattr__`` that raises a non-AttributeError for unknown names.
    return SHIM_MARKER in getattr(module, "__dict__", {})


def shim_id_of(module: object) -> Optional[str]:
    """Registry shim id of ``module`` (``None`` when it is not a shadow module)."""
    marker = getattr(module, "__dict__", {}).get(SHIM_MARKER)
    return None if marker is None else str(marker)


def real_package_available(root: str) -> bool:
    """True when a *real* (non-shadow) top-level module named ``root`` is importable.

    ``sys.modules`` wins over the file system: an already imported real package must
    never be replaced, and an already installed shadow module is not a real package.
    """
    existing = sys.modules.get(root)
    if existing is not None:
        return not is_shadow_module(existing)
    try:
        return importlib.util.find_spec(root) is not None
    except (ImportError, ValueError):
        # A parent package that cannot be imported, or a module whose ``__spec__`` is
        # unusable: treat as "not available" and let the shim install.
        return False


def family_blocked(root: str, keys: Iterable[str]) -> Optional[str]:
    """Reason why the ``root`` family must **not** be installed, or ``None``.

    A family is skipped when the real top-level package is importable (plan §1.3: "do not
    override an existing real package"), or when one of its keys already holds a module this layer did not
    create.
    """
    if real_package_available(root):
        return f"the real package {root!r} is importable in this environment"
    for key in keys:
        existing = sys.modules.get(key)
        if existing is not None and not is_shadow_module(existing):
            return f"sys.modules[{key!r}] already holds a module that is not a nanotron NPU shim"
    return None


def package_keys(keys: Iterable[str]) -> Set[str]:
    """Keys that must be built as packages (they own at least one registered child)."""
    all_keys = set(keys)
    return {key for key in all_keys if any(other.startswith(f"{key}.") for other in all_keys)}


def make_shadow_module(key: str, shim_id: str, *, is_package: bool, doc: str = "") -> types.ModuleType:
    """Build an empty shadow module for ``sys.modules[key]`` carrying the shim marker."""
    module = types.ModuleType(key)
    module.__doc__ = doc or (
        f"nanotron NPU shadow module for {key!r} (registry shim {shim_id}, plan §1.3). "
        "Only installed when NANOTRON_DEVICE==npu and the real package is unavailable."
    )
    module.__dict__[SHIM_MARKER] = shim_id
    if is_package:
        # An empty ``__path__`` makes ``from pkg import submodule`` resolve through
        # ``sys.modules`` (see ``_handle_fromlist``) without ever hitting the file system.
        module.__path__ = []  # type: ignore[attr-defined]
    module.__spec__ = importlib.machinery.ModuleSpec(key, loader=None, is_package=is_package)
    module.__loader__ = None
    module.__package__ = key if is_package else key.rpartition(".")[0]
    return module


def publish(module: types.ModuleType) -> None:
    """Write ``module`` into ``sys.modules`` under its own name."""
    sys.modules[module.__name__] = module


def install_family(
    specs: Mapping[str, ShimSpec],
    resolver: Resolver,
    docs: Optional[Mapping[str, str]] = None,
) -> Tuple[str, ...]:
    """Build, publish and populate every shadow module of one module family.

    Args:
        specs: ``sys.modules`` key -> registry entry, for one family only.
        resolver: ``(key, symbol) -> value``; called once per symbol of ``spec.symbols``
            **after** every module of the family is in ``sys.modules``, so a resolver may
            hand out a sibling shadow module (e.g. ``flash_attn.bert_padding``).
        docs: optional per-key module docstring.

    Returns:
        The installed keys, in registry order.
    """
    keys = tuple(specs)
    packages = package_keys(keys)

    modules: Dict[str, types.ModuleType] = {}
    for key in keys:
        spec = specs[key]
        existing = sys.modules.get(key)
        if existing is not None and shim_id_of(existing) != spec.id:
            raise ShimError(
                f"refusing to rebuild sys.modules[{key!r}]: it already holds a module owned by "
                f"{shim_id_of(existing)!r}, not by registry shim {spec.id!r}"
            )
        modules[key] = make_shadow_module(
            key,
            spec.id,
            is_package=key in packages,
            doc=(docs or {}).get(key, ""),
        )

    # Publish first: resolvers may hand out a sibling shadow module.
    for key in keys:
        publish(modules[key])

    for key in keys:
        module = modules[key]
        for symbol in specs[key].symbols:
            try:
                value = resolver(key, symbol)
            except ShimError:
                raise
            except Exception as exc:  # noqa: BLE001 - re-raised with the full shim context
                raise ShimError(f"{specs[key].id}: cannot expose {symbol!r} on {key!r}: {exc}") from exc
            setattr(module, symbol, value)
    return keys
