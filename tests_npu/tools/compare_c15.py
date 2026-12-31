#!/usr/bin/env python3
"""C15' bitwise checkpoint comparator — vendored into ``tests_npu/tools/``.

Equivalent to the out-of-repo diagnostic script the P1 evidence was produced with: it
compares a reference checkpoint (A) against a second checkpoint (B) and reports, per item
and without ever overstating what was measured.  ``--mode resume`` (default) labels B as a
resumed run; ``--mode determinism`` labels B as an independent same-seed rerun:

* model weights   -- tensor-by-tensor bitwise equality (``torch.equal``) + ``max_abs_diff``
* optimizer state -- tensor-by-tensor bitwise equality
* lr_scheduler    -- every state key, side by side
* random states   -- per-rank payload (random / numpy / torch_cpu / device RNG) + ``global_state``
* metadata        -- ``checkpoint_metadata.json`` "metas"
* file-level sha256 of every checkpoint file

Hard rules
----------
* **writes nothing into the repository**: ``--json-out`` must resolve **outside** the repo
  (a path inside the repo is refused before anything is computed);
* the component verdict keys are ``weights_bitwise_equal`` /
  ``optimizer_all_bitwise_equal`` / ``lr_scheduler_equal`` / ``rng_bitwise_equal`` /
  ``metadata_equal``; the aggregate key is ``resume_bitwise_identical_to_continuous_run``
  in resume mode (historical key kept for existing evidence JSONs) and
  ``determinism_bitwise_identical`` in determinism mode;
* **the exit code is the verdict, not "the script finished"**: a comparison that is *not*
  bitwise equivalent exits :data:`EXIT_NOT_EQUIVALENT` (non-zero) after writing the JSON and
  printing the report, so a driver that records run status from the process exit code can
  never file a non-equivalent resume as ``pass``.  Nothing claims "equal" unless
  ``torch.equal`` / ``sha256`` actually says so.

Usage (from the repo root)::

    python tests_npu/tools/compare_c15.py \\
        --a <out-of-repo>/checkpoints/a --b <out-of-repo>/checkpoints/b \\
        --json-out <out-of-repo>/c15_compare.json [--mode resume|determinism]

``--mode`` (default ``resume``) only changes the **labels / aggregate verdict key**:
``resume`` means B was produced by resuming from A; ``determinism`` means B is an
independent same-seed rerun (the comparison is then reported as a determinism check, never
as "resume from A").  The component verdicts are identical in both modes.

Exit codes
----------
``0``  the two checkpoints are bitwise identical (the mode's aggregate verdict key is true);
``2``  refused: ``--json-out`` resolves inside the repository (nothing was computed);
``3``  **not equivalent** (:data:`EXIT_NOT_EQUIVALENT`) -- the JSON and the printed report are
      still written, so the divergence stays auditable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

#: ``tests_npu/tools/compare_c15.py`` -> tools -> tests_npu -> <repo>
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Component verdict keys (shared by both modes).
_COMPONENT_VERDICT_KEYS: Tuple[str, ...] = (
    "weights_bitwise_equal",
    "optimizer_all_bitwise_equal",
    "lr_scheduler_equal",
    "rng_bitwise_equal",
    "metadata_equal",
)

#: Aggregate verdict key per comparison mode.  ``resume`` keeps the historical key for
#: backward compatibility with the existing evidence JSONs; ``determinism`` uses an
#: honest name so a fresh-vs-fresh comparison is never labelled as a resume.
AGGREGATE_VERDICT_KEY: Dict[str, str] = {
    "resume": "resume_bitwise_identical_to_continuous_run",
    "determinism": "determinism_bitwise_identical",
}

#: Verdict keys per mode.
VERDICT_KEYS: Tuple[str, ...] = _COMPONENT_VERDICT_KEYS + (AGGREGATE_VERDICT_KEY["resume"],)
DETERMINISM_VERDICT_KEYS: Tuple[str, ...] = _COMPONENT_VERDICT_KEYS + (AGGREGATE_VERDICT_KEY["determinism"],)

#: Allowed ``--mode`` values.
MODES: Tuple[str, ...] = tuple(AGGREGATE_VERDICT_KEY)


def _aggregate_key(mode: str) -> str:
    try:
        return AGGREGATE_VERDICT_KEY[mode]
    except KeyError:  # pragma: no cover - argparse restricts the value
        raise ValueError(f"unknown comparison mode {mode!r}; expected one of {MODES}") from None


#: Exit code of a comparison whose verdict is **not** bitwise equivalent.  Non-zero on
#: purpose: a driver that derives the run status from the process exit code must never be
#: able to record a non-equivalent resume as ``pass``.
EXIT_NOT_EQUIVALENT = 3

#: Exit code when ``--json-out`` resolves inside the repository (nothing was computed).
EXIT_REFUSED_IN_REPO = 2


def _is_inside(path: Path, root: Path) -> bool:
    resolved = Path(os.path.realpath(str(path)))
    root_resolved = Path(os.path.realpath(str(root)))
    return resolved == root_resolved or root_resolved in resolved.parents


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fi:
        for chunk in iter(lambda: fi.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flat_files(root: Path) -> List[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def load_weights(root: Path) -> Dict[str, Any]:
    from safetensors.torch import load_file

    out: Dict[str, Any] = {}
    for p in sorted((root / "model").rglob("*.safetensors")):
        sd = load_file(str(p))
        for k, v in sd.items():
            out["%s::%s" % (p.relative_to(root).as_posix(), k)] = v
    return out


def load_optim(root: Path) -> Dict[str, Any]:
    import torch

    out: Dict[str, Any] = {}
    for p in sorted((root / "optimizer").glob("*.pt")):
        sd = torch.load(p, map_location="cpu", weights_only=False)
        for idx, state in sd.get("state", {}).items():
            for sk, sv in state.items():
                out["%s::state[%s].%s" % (p.name, idx, sk)] = sv
    return out


def cmp_value(lv: Any, rv: Any) -> Tuple[bool, Optional[float]]:
    """Return ``(equal, max_abs_diff)``."""
    import torch

    if torch.is_tensor(lv) and torch.is_tensor(rv):
        if lv.shape != rv.shape or lv.dtype != rv.dtype:
            return False, None
        if torch.equal(lv, rv):
            return True, 0.0
        try:
            return False, float((lv.float() - rv.float()).abs().max().item())
        except Exception:
            return False, None
    try:
        return bool(lv == rv), None
    except Exception:
        return False, None


def numpy_state_eq(a: Any, b: Any) -> bool:
    try:
        if len(a) != len(b):
            return False
        for x, y in zip(a, b):
            if hasattr(x, "shape"):
                if not bool((x == y).all()):
                    return False
            elif x != y:
                return False
        return True
    except Exception:
        return False


def random_report(left: Path, right: Path) -> Dict[str, Any]:
    import torch

    rep: Dict[str, Any] = {"available": False, "error": None}
    try:
        src = REPO_ROOT / "src"
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from nanotron.npu.patches import serialize as npu_serialize

        npu_serialize.checkpoint_random_states_class()  # bind payload class for unpickling
    except Exception as exc:  # pragma: no cover - diagnostic only
        rep["error"] = "payload class binding failed: %s: %s" % (type(exc).__name__, exc)
        return rep

    try:
        lp = sorted((left / "random").glob("*.pt"))[0]
        rp = sorted((right / "random").glob("*.pt"))[0]
        lpay = torch.load(lp, map_location="cpu", weights_only=False)
        rpay = torch.load(rp, map_location="cpu", weights_only=False)
    except Exception as exc:
        rep["error"] = "random payload load failed: %s: %s" % (type(exc).__name__, exc)
        return rep

    rep["available"] = True
    rep["file"] = lp.name
    rep["mapping_keys"] = {"A": sorted(lpay), "B": sorted(rpay)}
    per_key: Dict[str, Any] = {}
    for k in sorted(set(lpay) & set(rpay)):
        a, b = lpay[k], rpay[k]
        per_key[k] = {
            "random_eq": bool(a.random == b.random),
            "numpy_eq": numpy_state_eq(a.numpy, b.numpy),
            "torch_cpu_eq": bool(torch.equal(a.torch_cpu, b.torch_cpu)),
            "device_rng_present": a.torch_cuda is not None and b.torch_cuda is not None,
            "device_rng_eq": (
                bool(torch.equal(a.torch_cuda, b.torch_cuda))
                if a.torch_cuda is not None and b.torch_cuda is not None
                else None
            ),
        }
    rep["per_key"] = per_key

    lg, rg = getattr(lpay, "global_state", None), getattr(rpay, "global_state", None)
    if lg is None or rg is None:
        rep["global_state"] = {"A_present": lg is not None, "B_present": rg is not None}
    else:
        rep["global_state"] = {
            "present": True,
            "random_eq": bool(lg.random == rg.random),
            "numpy_eq": numpy_state_eq(lg.numpy, rg.numpy),
            "torch_cpu_eq": bool(torch.equal(lg.torch_cpu, rg.torch_cpu)),
            "device_rng_eq": bool(torch.equal(lg.torch_cuda, rg.torch_cuda)),
        }
    return rep


def build_report(a: Path, b: Path, mode: str = "resume") -> Dict[str, Any]:
    """Compare checkpoint ``a`` with ``b``; never writes anything.

    ``mode`` is ``resume`` (B resumed from A) or ``determinism`` (B is an independent
    same-seed rerun).  It only changes the labels and the aggregate verdict key.
    """
    import torch

    aggregate_key = _aggregate_key(mode)
    report: Dict[str, Any] = {
        "A": str(a),
        "B": str(b),
        "mode": mode,
        "script": "tests_npu/tools/compare_c15.py (vendored comparator; writes nothing into the repository)",
    }

    # 0. file-level sha256 ---------------------------------------------------------
    lf, rf = flat_files(a), flat_files(b)
    same = [f for f in lf if f in rf and sha256(a / f) == sha256(b / f)]
    diff = [f for f in lf if f in rf and sha256(a / f) != sha256(b / f)]
    report["files"] = {
        "A_count": len(lf),
        "B_count": len(rf),
        "same_path_set": lf == rf,
        "sha_equal": same,
        "sha_diff": diff,
    }

    # 1. model weights -------------------------------------------------------------
    lw, rw = load_weights(a), load_weights(b)
    keys = sorted(set(lw) & set(rw))
    eq: List[str] = []
    neq: List[Dict[str, Any]] = []
    max_abs = 0.0
    for k in keys:
        ta, tb = lw[k], rw[k]
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            neq.append(
                {
                    "tensor": k,
                    "why": "shape/dtype",
                    "A": [list(ta.shape), str(ta.dtype)],
                    "B": [list(tb.shape), str(tb.dtype)],
                }
            )
            continue
        if torch.equal(ta, tb):
            eq.append(k)
        else:
            d = float((ta.float() - tb.float()).abs().max().item())
            max_abs = max(max_abs, d)
            n_diff = int((ta != tb).sum().item()) if ta.numel() else 0
            neq.append(
                {
                    "tensor": k,
                    "why": "value",
                    "max_abs_diff": d,
                    "n_diff_elements": n_diff,
                    "numel": int(ta.numel()),
                    "dtype": str(ta.dtype),
                }
            )
    report["model_weights"] = {
        "tensors": len(keys),
        "bitwise_equal": len(eq),
        "not_equal": len(neq),
        "all_bitwise_equal": len(neq) == 0 and len(keys) > 0,
        "max_abs_diff": max_abs,
        "not_equal_detail": neq,
    }

    # 2. optimizer state -----------------------------------------------------------
    lo, ro = load_optim(a), load_optim(b)
    okeys = sorted(set(lo) & set(ro))
    oeq: List[str] = []
    oneq: List[str] = []
    for k in okeys:
        e, _ = cmp_value(lo[k], ro[k])
        (oeq if e else oneq).append(k)
    report["optimizer"] = {
        "entries": len(okeys),
        "bitwise_equal": len(oeq),
        "not_equal": len(oneq),
        "all_equal": len(oneq) == 0 and len(okeys) > 0,
        "not_equal_keys": oneq[:60],
    }

    # 3. lr_scheduler --------------------------------------------------------------
    lp = sorted((a / "lr_scheduler").glob("*.pt"))[0]
    rp = sorted((b / "lr_scheduler").glob("*.pt"))[0]
    ls = torch.load(lp, map_location="cpu", weights_only=False)
    rs = torch.load(rp, map_location="cpu", weights_only=False)
    sched: Dict[str, Any] = {}
    for key in sorted(set(ls) | set(rs)):
        lv, rv = ls.get(key), rs.get(key)
        e, _ = cmp_value(lv, rv)
        sched[key] = {"A": repr(lv)[:200], "B": repr(rv)[:200], "equal": e}
    report["lr_scheduler"] = {
        "file": lp.name,
        "keys": sched,
        "all_equal": all(v["equal"] for v in sched.values()) if sched else False,
    }

    # 4. random states -------------------------------------------------------------
    report["random"] = random_report(a, b)

    # 5. metadata ------------------------------------------------------------------
    lm = json.loads((a / "checkpoint_metadata.json").read_text())
    rm = json.loads((b / "checkpoint_metadata.json").read_text())
    report["metadata"] = {
        "metas_equal": lm["metas"] == rm["metas"],
        "A_metas": lm["metas"],
        "B_metas": rm["metas"],
    }

    # 6. verdict (honest) ----------------------------------------------------------
    w = report["model_weights"]
    verdict = {
        "weights_bitwise_equal": bool(w["all_bitwise_equal"]),
        "optimizer_all_bitwise_equal": bool(report["optimizer"]["all_equal"]),
        "lr_scheduler_equal": bool(report["lr_scheduler"]["all_equal"]),
        "rng_bitwise_equal": bool(
            report["random"].get("available")
            and all(
                bool(v.get("random_eq"))
                and bool(v.get("numpy_eq"))
                and bool(v.get("torch_cpu_eq"))
                and (v.get("device_rng_eq") in (True, None))
                for v in report["random"]["per_key"].values()
            )
            and (
                not report["random"].get("global_state", {}).get("present")
                or all(
                    report["random"]["global_state"][k]
                    for k in ("random_eq", "numpy_eq", "torch_cpu_eq", "device_rng_eq")
                )
            )
        ),
        "metadata_equal": bool(report["metadata"]["metas_equal"]),
    }
    verdict[aggregate_key] = all(verdict.values())
    report["verdict"] = verdict
    expected_keys = VERDICT_KEYS if mode == "resume" else DETERMINISM_VERDICT_KEYS
    assert tuple(verdict) == expected_keys, f"verdict keys drifted: {tuple(verdict)}"
    return report


def _print(report: Dict[str, Any]) -> None:
    w = report["model_weights"]
    mode = str(report.get("mode", "resume"))
    if mode == "resume":
        title = "C15' BITWISE COMPARISON  A(continuous) vs B(resume from A)"
    else:
        title = "C15' BITWISE COMPARISON  A(run 1) vs B(run 2, same-seed fresh run; NOT a resume comparison)"
    print("=" * 78)
    print(title)
    print("mode = %s" % mode)
    print("A = %s" % report["A"])
    print("B = %s" % report["B"])
    print("=" * 78)
    files = report["files"]
    print(
        "0. files: A=%d B=%d same_path_set=%s sha_equal=%d sha_diff=%d"
        % (files["A_count"], files["B_count"], files["same_path_set"], len(files["sha_equal"]), len(files["sha_diff"]))
    )
    print("   sha_diff: %s" % files["sha_diff"])
    print(
        "1. model weights: tensors=%d bitwise_equal=%d not_equal=%d max_abs_diff=%.3e"
        % (w["tensors"], w["bitwise_equal"], w["not_equal"], w["max_abs_diff"])
    )
    for item in report["model_weights"]["not_equal_detail"][:20]:
        print(
            "     DIFF %s max_abs_diff=%s n_diff=%s/%s dtype=%s"
            % (
                item["tensor"],
                item.get("max_abs_diff"),
                item.get("n_diff_elements"),
                item.get("numel"),
                item.get("dtype"),
            )
        )
    print(
        "2. optimizer: entries=%d equal=%d not_equal=%d"
        % (
            report["optimizer"]["entries"],
            report["optimizer"]["bitwise_equal"],
            report["optimizer"]["not_equal"],
        )
    )
    print("3. lr_scheduler all_equal=%s" % report["lr_scheduler"]["all_equal"])
    for k, v in report["lr_scheduler"]["keys"].items():
        print("     %-14s A=%s | B=%s | equal=%s" % (k, v["A"][:60], v["B"][:60], v["equal"]))
    r = report["random"]
    print("4. random: available=%s error=%s" % (r.get("available"), r.get("error")))
    for k, v in (r.get("per_key") or {}).items():
        print(
            "     per-key %-12s random_eq=%s numpy_eq=%s torch_cpu_eq=%s device_rng_eq=%s"
            % (k, v["random_eq"], v["numpy_eq"], v["torch_cpu_eq"], v["device_rng_eq"])
        )
    print("     global_state: %s" % json.dumps(r.get("global_state"), sort_keys=True))
    print("5. metadata metas_equal=%s" % report["metadata"]["metas_equal"])
    print()
    print("VERDICT (honest, no claim beyond what was measured):")
    for k, v in report["verdict"].items():
        print("   %-48s = %s" % (k, v))
    print()
    aggregate_key = _aggregate_key(str(report.get("mode", "resume")))
    equivalent = bool(report["verdict"][aggregate_key])
    print(
        "EXIT VERDICT: %s=%s -> exit code %d" % (aggregate_key, equivalent, 0 if equivalent else EXIT_NOT_EQUIVALENT)
    )
    print()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C15' bitwise checkpoint comparator (writes nothing into the repo)")
    ap.add_argument("--a", required=True, help="reference checkpoint dir (continuous run / run 1)")
    ap.add_argument("--b", required=True, help="checkpoint dir to compare (resumed run / run 2)")
    ap.add_argument("--json-out", required=True, help="output json (MUST be outside the repository)")
    ap.add_argument(
        "--mode",
        choices=MODES,
        default="resume",
        help="resume: B resumed from A (default); determinism: B is an independent same-seed rerun",
    )
    args = ap.parse_args(argv)

    a, b = Path(args.a), Path(args.b)
    json_out = Path(args.json_out)

    if _is_inside(json_out, REPO_ROOT):
        print(
            "refusing to write %s: it resolves inside the repository (%s); "
            "this comparator must write nothing into the repo." % (json_out, REPO_ROOT),
            file=sys.stderr,
        )
        return EXIT_REFUSED_IN_REPO

    report = build_report(a, b, mode=args.mode)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")

    _print(report)
    print("JSON written to %s" % json_out)

    # The exit code IS the verdict: "not equivalent" must never be filable as a pass by a
    # driver that only looks at the process exit code.  The JSON / report above are still
    # written first so the divergence stays auditable.
    aggregate_key = _aggregate_key(args.mode)
    if not report["verdict"][aggregate_key]:
        failed = sorted(key for key, value in report["verdict"].items() if not value)
        print(
            "NOT EQUIVALENT (%s): %s -> exiting %d (a non-equivalent comparison must never "
            "be recorded as pass)" % (args.mode, ", ".join(failed), EXIT_NOT_EQUIVALENT),
            file=sys.stderr,
        )
        return EXIT_NOT_EQUIVALENT
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
