"""REPL upstream fingerprint: drift detection for whole-function re-implementations (W11b).

Why this module exists
----------------------
A ``REPL`` patch copies the *upstream* function body into ``nanotron.npu.patches.*`` and
re-implements it for NPU.  The applier can prove that the target symbol still exists, but
it cannot notice that the upstream body **changed semantics** -- the copy silently rots.
v4.1 V4-08 / W11b therefore makes the fingerprint mandatory:

* :meth:`nanotron.npu.registry.PatchSpec.__post_init__` refuses a ``kind == "REPL"``
  entry without an ``upstream_fingerprint``;
* :func:`nanotron.npu.registry.validate` re-checks it (defence in depth against a
  hand-edited ``_ENTRIES``);
* :func:`nanotron.npu.bootstrap.selfcheck` adds the ``repl-fingerprint-match`` check and
  **fails fast** when the live source no longer matches the pinned value (C17').

Format
------
::

    replfp1::<path>::<symbol>::blob=<git-blob-sha1>::ast=<sha256-prefix>

===========================  ==================================================
field                        meaning
===========================  ==================================================
``replfp1``                  format version (bump when the digest definition changes)
``<path>``                   source file, written relative to the directory that
                             holds the ``nanotron`` package (``nanotron/distributed.py``)
``<symbol>``                 dotted symbol inside that file (``f`` / ``Cls.method``)
``blob=``                    **git blob object id** of the whole file
                             (``sha1("blob <len>\\0" + bytes)`` -- the exact value
                             ``git rev-parse HEAD:<path>`` prints, so a pinned
                             fingerprint can be audited against the base commit)
``ast=``                     first 16 hex chars of ``sha256`` over
                             ``ast.dump(<node>, annotate_fields=True,
                             include_attributes=False)`` of the target node
===========================  ==================================================

The two components answer two different questions: the blob id pins the **file** byte for
byte, the AST digest pins the **target function** independently of unrelated edits in the
same file.  The AST digest is the semantic gate: a mismatching AST (whether or not the
blob also changed) is AST drift and fails the check -- a REPL patch must be re-reviewed
whenever the upstream function moves.  A blob-only mismatch (the file changed, but the
target function's AST still matches) is reported as a WARNING and passes: unrelated edits
elsewhere in the same file are not semantic drift.

Design rules
------------
* **torch-free and side-effect free at import** -- only ``ast`` / ``hashlib`` / ``pathlib``
  are used, and nothing is read from disk until :func:`compute` / :func:`check_pinned` is
  called.  This module may therefore be imported by :mod:`nanotron.npu.registry` without
  breaking C2' / C3' (an ``import nanotron`` that never pulls ``torch``).
* **never imports the target module** -- the digest is computed from the *source file* on
  disk, so a CUDA/CPU process can run the check without importing ``torch`` /
  ``flash_attn`` (C4' / C10' stay side-effect free).
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

__all__ = [
    "FORMAT_VERSION",
    "FingerprintError",
    "Fingerprint",
    "parse",
    "format_fingerprint",
    "git_blob_sha",
    "ast_digest",
    "package_dir",
    "resolve_path",
    "compute",
    "check_pinned",
]


#: Bump when the digest definition changes (a bump invalidates every pinned value).
FORMAT_VERSION = "replfp1"


def package_dir() -> Path:
    """Directory of the ``nanotron`` package (``<...>/nanotron/npu/fingerprint.py`` -> parents[1])."""
    return Path(__file__).resolve().parents[1]


class FingerprintError(ValueError):
    """A fingerprint string is malformed, or the pinned source could not be read."""


@dataclass(frozen=True)
class Fingerprint:
    """A parsed ``replfp1`` fingerprint."""

    path: str
    symbol: str
    blob: str
    ast: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return format_fingerprint(self.path, self.symbol, self.blob, self.ast)


def format_fingerprint(path: str, symbol: str, blob: str, ast_digest: str) -> str:
    return f"{FORMAT_VERSION}::{path}::{symbol}::blob={blob}::ast={ast_digest}"


def parse(value: Optional[str]) -> Fingerprint:
    """Parse a pinned fingerprint string.

    Raises:
        FingerprintError: the value is empty, has the wrong version, or misses a field.
    """
    if value is None or not str(value).strip():
        raise FingerprintError("upstream_fingerprint is empty")
    parts = str(value).strip().split("::")
    if len(parts) != 5:
        raise FingerprintError(
            f"malformed upstream_fingerprint {value!r}: expected "
            f"'{FORMAT_VERSION}::<path>::<symbol>::blob=<sha1>::ast=<sha256>'"
        )
    version, path, symbol, blob_field, ast_field = parts
    if version != FORMAT_VERSION:
        raise FingerprintError(f"unsupported fingerprint version {version!r} (expected {FORMAT_VERSION!r})")
    if not path.strip() or not symbol.strip():
        raise FingerprintError(f"malformed upstream_fingerprint {value!r}: empty path/symbol")
    if not blob_field.startswith("blob=") or not blob_field[len("blob=") :].strip():
        raise FingerprintError(f"malformed upstream_fingerprint {value!r}: missing 'blob=<sha1>'")
    if not ast_field.startswith("ast=") or not ast_field[len("ast=") :].strip():
        raise FingerprintError(f"malformed upstream_fingerprint {value!r}: missing 'ast=<sha256>'")
    return Fingerprint(
        path=path.strip(),
        symbol=symbol.strip(),
        blob=blob_field[len("blob=") :].strip(),
        ast=ast_field[len("ast=") :].strip(),
    )


def git_blob_sha(data: bytes) -> str:
    """Git blob object id of ``data`` -- byte-identical to ``git hash-object``."""
    header = b"blob %d\0" % len(data)
    return hashlib.sha1(header + data).hexdigest()


def ast_digest(source: str, symbol: str) -> str:
    """First 16 hex chars of ``sha256(ast.dump(<target node>))``.

    ``include_attributes=False`` keeps the digest independent of line numbers / column
    offsets, so it pins the *structure* of the target function; the blob id covers the
    byte-exact file.

    Raises:
        FingerprintError: the file does not parse, or ``symbol`` is not in it.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise FingerprintError(f"cannot parse source: {exc}") from exc

    node = _find_node(tree, symbol)
    if node is None:
        raise FingerprintError(f"symbol {symbol!r} not found in the source file")
    dumped = ast.dump(node, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:16]


def _find_node(tree: ast.Module, symbol: str) -> Optional[ast.AST]:
    """Locate ``symbol`` (``f`` / ``Cls.method`` / ``CONSTANT``) in a parsed module."""
    node: Optional[ast.AST] = tree
    for index, segment in enumerate(symbol.split(".")):
        if node is None:
            return None
        last = index == len(symbol.split(".")) - 1
        node = _find_in_body(node, segment, allow_assign=last)
    return node


def _find_in_body(parent: ast.AST, name: str, allow_assign: bool) -> Optional[ast.AST]:
    body = getattr(parent, "body", None)
    if not isinstance(body, list):
        return None
    for child in body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == name:
            return child
        if allow_assign and isinstance(child, ast.Assign):
            for target in child.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return child
        if allow_assign and isinstance(child, ast.AnnAssign):
            if isinstance(child.target, ast.Name) and child.target.id == name:
                return child
    return None


def resolve_path(path: str) -> Path:
    """Resolve a pinned ``<path>`` (``nanotron/distributed.py``) to a real file.

    Tried in order: ``<dir holding the nanotron package>/<path>`` (the normal
    ``src/nanotron/...`` / ``site-packages/nanotron/...`` layout) and
    ``<nanotron package dir>/<path>``.

    Raises:
        FingerprintError: neither candidate exists.
    """
    pkg = package_dir()
    candidates = [pkg.parent / path, pkg / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FingerprintError(f"pinned source file {path!r} not found (tried: {[str(c) for c in candidates]})")


def compute(path: str, symbol: str) -> str:
    """Compute the fingerprint of ``symbol`` in ``path`` **as it is on disk right now**."""
    file_path = resolve_path(path)
    data = file_path.read_bytes()
    try:
        source = data.decode("utf-8")
    except UnicodeDecodeError as exc:  # pragma: no cover - upstream sources are utf-8
        raise FingerprintError(f"{path}: source is not valid utf-8: {exc}") from exc
    return format_fingerprint(path, symbol, git_blob_sha(data), ast_digest(source, symbol))


def check_pinned(pinned: Optional[str]) -> Tuple[bool, str]:
    """Compare a pinned fingerprint with the live source.

    The AST digest is the semantic gate:

    * exact match -> ``(True, <detail>)``;
    * blob differs but AST matches -> ``(True, "WARNING blob drift (AST matches) ...")``;
    * AST differs (regardless of the blob) -> ``(False, "DRIFT ...")``.

    Returns:
        ``(ok, detail)`` -- on a blob-only drift ``detail`` starts with ``"WARNING"``.

    Never raises: every failure (malformed value, missing file, missing symbol) is
    reported as ``ok=False`` so the caller can turn it into a single check entry.
    """
    try:
        parsed = parse(pinned)
    except FingerprintError as exc:
        return False, f"unparsable: {exc}"

    try:
        live = compute(parsed.path, parsed.symbol)
    except FingerprintError as exc:
        return False, f"cannot compute live fingerprint: {exc}"
    except OSError as exc:  # pragma: no cover - unreadable file
        return False, f"cannot read pinned source: {type(exc).__name__}: {exc}"

    if live == str(pinned).strip():
        return True, f"{parsed.path}::{parsed.symbol} blob={parsed.blob[:12]} ast={parsed.ast}"

    live_parsed = parse(live)
    blob_drift = live_parsed.blob != parsed.blob
    ast_drift = live_parsed.ast != parsed.ast
    if ast_drift:
        drifted = []
        if blob_drift:
            drifted.append(f"blob pinned={parsed.blob[:12]} live={live_parsed.blob[:12]}")
        drifted.append(f"ast pinned={parsed.ast} live={live_parsed.ast}")
        return False, f"DRIFT {parsed.path}::{parsed.symbol}: " + ", ".join(drifted)
    if blob_drift:
        return (
            True,
            f"WARNING blob drift (AST matches) {parsed.path}::{parsed.symbol} "
            f"blob pinned={parsed.blob[:12]} live={live_parsed.blob[:12]}",
        )
    return True, f"{parsed.path}::{parsed.symbol} blob={parsed.blob[:12]} ast={parsed.ast}"
