#!/usr/bin/env python3
"""Evidence digest emitter — vendored into ``tests_npu/tools/``.

Reads an **out-of-repo** reports root (given by an environment variable), walks every
evidence bundle it finds and emits one JSON digest containing, per bundle:

``run_id`` / ``kind`` / ``frozen_point`` / ``src_git_sha`` / ``repo_tree_sha1`` /
``manifest_sha256`` / ``config_sha256`` / ``per_target_counts`` / ``exit_code``

plus a **live registry snapshot** (taken from ``nanotron.npu.registry`` at emit time) and
the **environment versions** of the interpreter that produced the digest.

Hard rules
----------
* the reports root must resolve **outside** the repository;
* the output path must resolve **outside** the repository, **except** when it is under
  ``tests_npu/_evidence/`` (the single allow-listed in-repo evidence directory);
* nothing else is ever written into the repo; a refused path aborts before any write.

Environment
-----------
``NANOTRON_NPU_REPORTS_ROOT``   required, out-of-repo reports root (e.g. the driver root)
``NANOTRON_NPU_DIGEST_OUT``     optional, output path (default: stdout)

Usage (from the repo root)::

    NANOTRON_NPU_REPORTS_ROOT=<out-of-repo> python tests_npu/tools/emit_digest.py --out <out-of-repo>/digest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform as _stdlib_platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

#: ``tests_npu/tools/emit_digest.py`` -> tools -> tests_npu -> <repo>
REPO_ROOT = Path(__file__).resolve().parents[2]

REPORTS_ROOT_ENV_VAR = "NANOTRON_NPU_REPORTS_ROOT"
DIGEST_OUT_ENV_VAR = "NANOTRON_NPU_DIGEST_OUT"

#: The only in-repo directory a digest may be written to.
ALLOWED_IN_REPO_DIR = Path("tests_npu") / "_evidence"

#: Fixed bundle file names (the out-of-repo driver's naming rule).
BUNDLE_FILES = {
    "intent": "intent.json",
    "manifest": "manifest.json",
    "per_target": "per_target.json",
    "result": "result.json",
}

DIGEST_SCHEMA = "nanotron-npu-evidence-digest/1"


def _is_inside(path: Path, root: Path) -> bool:
    resolved = Path(os.path.realpath(str(path)))
    root_resolved = Path(os.path.realpath(str(root)))
    return resolved == root_resolved or root_resolved in resolved.parents


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _sha256(path: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fi:
            for chunk in iter(lambda: fi.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _first(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def discover_bundles(reports_root: Path) -> List[Path]:
    """Every directory under ``reports_root`` that carries a bundle ``result.json``."""
    bundles: List[Path] = []
    for result in sorted(reports_root.rglob(BUNDLE_FILES["result"])):
        bundles.append(result.parent)
    return bundles


def digest_bundle(bundle: Path) -> Dict[str, Any]:
    intent = _read_json(bundle / BUNDLE_FILES["intent"]) or {}
    manifest = _read_json(bundle / BUNDLE_FILES["manifest"]) or {}
    per_target = _read_json(bundle / BUNDLE_FILES["per_target"]) or {}
    result = _read_json(bundle / BUNDLE_FILES["result"]) or {}

    manifest_path = bundle / BUNDLE_FILES["manifest"]
    manifest_sha256 = _first(
        result.get("manifest_sha256"),
        _sha256(manifest_path) if manifest_path.is_file() else None,
    )

    per_target_counts = _first(result.get("per_target_counts"), per_target.get("counts"))

    return {
        "bundle": str(bundle),
        "run_id": _first(intent.get("run_id"), result.get("run_id"), per_target.get("run_id"), bundle.name),
        "kind": _first(intent.get("kind"), result.get("kind"), manifest.get("kind")),
        "frozen_point": _first(intent.get("frozen_point"), result.get("frozen_point"), manifest.get("frozen_point")),
        "src_git_sha": _first(intent.get("src_git_sha"), result.get("head_sha"), manifest.get("head_sha")),
        "repo_tree_sha1": _first(intent.get("repo_tree_sha1"), manifest.get("repo_tree_sha1")),
        "manifest_sha256": manifest_sha256,
        "config_sha256": _first(intent.get("config_sha256"), result.get("config_sha256")),
        "per_target_counts": per_target_counts,
        "exit_code": result.get("exit_code"),
    }


def registry_snapshot() -> Dict[str, Any]:
    """Live registry snapshot (torch-free); never fatal."""
    snapshot: Dict[str, Any] = {"available": False, "error": None}
    try:
        src = REPO_ROOT / "src"
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from nanotron.npu import registry

        entries = registry.dump()
        patches = registry.dump_patches()
        shims = registry.dump_shims()
        snapshot.update(
            {
                "available": True,
                "counts": {
                    "entries": len(entries),
                    "patches": len(patches),
                    "shims": len(shims),
                    "enabled": len([entry for entry in entries if entry.enabled]),
                    "disabled": len([entry for entry in entries if not entry.enabled]),
                    "applied": len(registry.applied_ids()),
                    "skipped": len(registry.skipped_ids()),
                },
                "ids": [entry.id for entry in entries],
                "disabled_ids": [entry.id for entry in entries if not entry.enabled],
                "kinds": {
                    kind: sorted(entry.id for entry in patches if entry.kind == kind)
                    for kind in sorted({entry.kind for entry in patches})
                },
                "shim_ids": [spec.id for spec in shims],
                "validate": registry.validate(),
            }
        )
    except Exception as exc:  # noqa: BLE001 - a digest must never crash on the snapshot
        snapshot["error"] = f"{type(exc).__name__}: {exc}"
    return snapshot


def env_versions() -> Dict[str, Any]:
    """Versions of the interpreter / stack that produced this digest (never fatal)."""
    versions: Dict[str, Any] = {
        "python": _stdlib_platform.python_version(),
        "implementation": _stdlib_platform.python_implementation(),
        "machine": _stdlib_platform.machine(),
        "platform": _stdlib_platform.platform(),
    }
    for name in ("torch", "torch_npu", "transformers", "einops", "psutil", "pyarrow", "triton", "datasets"):
        try:
            module = __import__(name)
        except Exception as exc:  # noqa: BLE001 - absent packages are recorded, not fatal
            versions[name] = f"unavailable: {type(exc).__name__}"
            continue
        versions[name] = getattr(module, "__version__", "unknown")

    try:  # CANN version is only readable through torch_npu
        from torch_npu.npu.utils import get_cann_version

        versions["cann"] = str(get_cann_version())
    except Exception as exc:  # noqa: BLE001
        versions["cann"] = f"unavailable: {type(exc).__name__}"

    return versions


def build_digest(reports_root: Path) -> Dict[str, Any]:
    bundles = discover_bundles(reports_root)
    return {
        "schema": DIGEST_SCHEMA,
        "reports_root": str(reports_root),
        "bundle_count": len(bundles),
        "bundles": [digest_bundle(bundle) for bundle in bundles],
        "registry": registry_snapshot(),
        "env": env_versions(),
    }


def _resolve_out(out: Optional[str]) -> Optional[Path]:
    raw = out or os.environ.get(DIGEST_OUT_ENV_VAR)
    if not raw or not raw.strip():
        return None
    path = Path(raw.strip()).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{DIGEST_OUT_ENV_VAR} must be an ABSOLUTE path, got {raw!r}")
    if _is_inside(path, REPO_ROOT):
        allowed = REPO_ROOT / ALLOWED_IN_REPO_DIR
        if not _is_inside(path, allowed):
            raise ValueError(
                f"refusing to write {path}: it resolves inside the repository ({REPO_ROOT}); "
                f"the only allow-listed in-repo target is {allowed}"
            )
    return path


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="emit a JSON digest of the out-of-repo evidence bundles")
    ap.add_argument("--out", default=None, help=f"output path (default: ${DIGEST_OUT_ENV_VAR} or stdout)")
    args = ap.parse_args(argv)

    raw_root = os.environ.get(REPORTS_ROOT_ENV_VAR, "").strip()
    if not raw_root:
        print(f"{REPORTS_ROOT_ENV_VAR} is not set (out-of-repo reports root required)", file=sys.stderr)
        return 2
    reports_root = Path(raw_root).expanduser()
    if not reports_root.is_dir():
        print(f"{REPORTS_ROOT_ENV_VAR}={reports_root} is not a directory", file=sys.stderr)
        return 2
    if _is_inside(reports_root, REPO_ROOT):
        print(
            f"refusing: reports root {reports_root} resolves inside the repository ({REPO_ROOT})",
            file=sys.stderr,
        )
        return 2

    try:
        out_path = _resolve_out(args.out)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    digest = build_digest(reports_root)
    payload = json.dumps(digest, indent=2, sort_keys=True, default=str)

    if out_path is None:
        print(payload)
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")
    print(f"digest written to {out_path} ({digest['bundle_count']} bundles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
