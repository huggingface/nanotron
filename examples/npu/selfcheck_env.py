#!/usr/bin/env python3
"""Environment self-check for the Ascend NPU training venv (examples/npu).

Exit code 0 **only** when every check below holds.  Every check prints ``PASS`` / ``FAIL``
(plus the observed value), so a failing run is self-explanatory.

Checks (all mandatory)
----------------------
1.  ``pyvenv.cfg`` declares ``include-system-site-packages = false``; ``sys.base_prefix`` is
    recorded.
2.  ``torch.__version__ == "2.14.0+cpu"``, ``torch_npu.__version__ == "2.14.0"`` and
    ``torch.npu.is_available()``.
3.  Triton ownership:
    * ``import triton; triton.__version__ == "3.2.0"`` (that is *triton_ascend*'s own
      ``triton/__init__.py``, not upstream Triton);
    * ``importlib.metadata.version("triton_ascend") == "3.2.1"``;
    * the set of ``*.dist-info`` directories whose ``RECORD`` claims
      ``site-packages/triton/__init__.py`` is exactly
      ``{triton-3.5.0.dist-info, triton_ascend-3.2.1.dist-info}`` **or**
      ``{triton_ascend-3.2.1.dist-info}``;
    * the on-disk sha256 of ``triton/__init__.py`` equals *triton_ascend*'s ``RECORD`` entry.
    Orphan files under ``site-packages/triton/`` are **reported, never fatal**.
4.  ``importlib.metadata.distribution("nanotron")`` declares **neither** ``pyarrow`` **nor**
    ``transformers`` as an *unconditional* ``Requires-Dist``.
5.  ``LD_LIBRARY_PATH`` contains the 4 load-bearing CANN/driver dirs, ``PYTHONPATH``
    contains the 4 CANN entries, ``ASCEND_HOME_PATH`` is set.  The expected directory
    lists are derived from ``ASCEND_HOME_PATH`` / ``ASCEND_DRIVER_HOME`` (or read from
    the ``NANOTRON_NPU_CANN_PYTHONPATH`` / ``NANOTRON_NPU_LD_LIBRARY_PATH`` overrides).
6.  ``pip freeze --path <venv site-packages>`` restricted to the names pinned in
    ``examples/npu/requirements-npu.txt`` equals that file exactly
    (names normalised with ``name.lower().replace("_", "-")``).

Recorded but **never** asserted
-------------------------------
* SoC name via ``torch.npu.get_device_name(0)``;
* CANN version via ``torch_npu.npu.utils.get_cann_version()``;
* the head of ``npu-smi info``.

Card occupancy is transient (another job can grab a card between two runs of this script),
so it is deliberately **not** a pass/fail criterion.

Optional fingerprint
--------------------
When ``NANOTRON_NPU_ENV_FINGERPRINT_OUT`` is set to an **absolute path outside the
repository**, a JSON fingerprint is written there.  A path inside the repository is refused
(this script must never write into the repo).
"""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# --------------------------------------------------------------------------- #
# expectations (kept here, next to the checks, so a reader sees both at once)
# --------------------------------------------------------------------------- #
EXPECTED_TORCH = "2.14.0+cpu"
EXPECTED_TORCH_NPU = "2.14.0"
EXPECTED_TRITON_MODULE_VERSION = "3.2.0"
EXPECTED_TRITON_ASCEND = "3.2.1"

#: ``*.dist-info`` directory names allowed to claim ``site-packages/triton/__init__.py``.
#: Names are compared after ``lower().replace("_", "-")``.
ALLOWED_TRITON_INIT_OWNERS = (
    frozenset({"triton-3.5.0.dist-info", "triton-ascend-3.2.1.dist-info"}),
    frozenset({"triton-ascend-3.2.1.dist-info"}),
)
TRITON_INIT_RELPATH = "triton/__init__.py"

#: No host-absolute CANN/driver path is built in: the expected directory lists are
#: derived from ``ASCEND_HOME_PATH`` / ``ASCEND_DRIVER_HOME`` at run time, or read from
#: the explicit ``NANOTRON_NPU_*`` overrides that ``setup_env.sh`` exports.
def _split_colon_paths(var: str) -> List[str]:
    return [p for p in os.environ.get(var, "").split(":") if p]


def _ascend_home_and_parent() -> Tuple[Optional[str], Optional[str]]:
    home = os.environ.get("ASCEND_HOME_PATH", "").strip()
    if not home:
        return None, None
    home = home.rstrip("/") or "/"
    return home, os.path.dirname(home)


def expected_ld_library_dirs() -> List[str]:
    """The 4 load-bearing CANN/driver dirs expected in ``LD_LIBRARY_PATH``.

    If ``NANOTRON_NPU_LD_LIBRARY_PATH`` (colon-separated) is set it is used verbatim.
    Otherwise the dirs are derived from ``ASCEND_HOME_PATH`` / ``ASCEND_DRIVER_HOME``
    (driver defaults to ``<parent of ASCEND_HOME_PATH>/driver``).
    """
    override = _split_colon_paths("NANOTRON_NPU_LD_LIBRARY_PATH")
    if override:
        return override
    home, parent = _ascend_home_and_parent()
    if not home or not parent:
        return []
    driver = os.environ.get("ASCEND_DRIVER_HOME", "").strip() or f"{parent}/driver"
    driver = driver.rstrip("/") or "/"
    return [
        f"{home}/lib64",
        f"{driver}/lib64",
        f"{driver}/lib64/common",
        f"{driver}/lib64/driver",
    ]


def expected_pythonpath_entries() -> List[str]:
    """The 4 CANN entries expected in ``PYTHONPATH``.

    If ``NANOTRON_NPU_CANN_PYTHONPATH`` (colon-separated) is set it is used verbatim.
    Otherwise the entries are derived from ``ASCEND_HOME_PATH``.
    """
    override = _split_colon_paths("NANOTRON_NPU_CANN_PYTHONPATH")
    if override:
        return override
    home, parent = _ascend_home_and_parent()
    if not home or not parent:
        return []
    return [
        f"{home}/python/site-packages",
        f"{home}/opp/built-in/op_impl/ai_core/tbe",
        f"{parent}/ascend-toolkit/latest/python/site-packages",
        f"{parent}/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe",
    ]


#: distributions that must NOT be an *unconditional* nanotron requirement.
FORBIDDEN_NANOTRON_REQUIRES = ("pyarrow", "transformers")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
REQUIREMENTS = HERE / "requirements-npu.txt"
PYVENV_CFG = Path(sys.prefix) / "pyvenv.cfg"


# --------------------------------------------------------------------------- #
# tiny check harness
# --------------------------------------------------------------------------- #
class Harness:
    def __init__(self) -> None:
        self.failures = 0
        self.records: Dict[str, Any] = {}

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        status = "PASS" if ok else "FAIL"
        if not ok:
            self.failures += 1
        suffix = f"  --  {detail}" if detail else ""
        print(f"[{status}] {name}{suffix}")
        return ok

    def record(self, name: str, value: Any) -> None:
        self.records[name] = value
        print(f"[INFO] {name} = {value}")


H = Harness()


def normalise(name: str) -> str:
    return name.lower().replace("_", "-")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_wheelhouse() -> Optional[str]:
    """Which wheelhouse installed this venv?  (never a hard-coded path)

    ``WH`` wins when exported (that is what ``setup_env.sh`` uses).  Otherwise the wheelhouse
    is *derived* from the ``direct_url.json`` of the installed ``torch`` wheel -- i.e. the
    directory the venv was actually built from, which is more honest than a literal default
    and keeps this file free of any user-specific absolute path.
    """
    env = os.environ.get("WH")
    if env:
        return env
    try:
        raw = importlib_metadata.distribution("torch").read_text("direct_url.json")
        if not raw:
            return None
        url = json.loads(raw).get("url", "")
        if not url.startswith("file://"):
            return None
        from urllib.parse import unquote, urlparse  # noqa: PLC0415

        local = Path(unquote(urlparse(url).path))
        if local.parent.is_dir():
            return str(local.parent)
    except Exception:  # pragma: no cover - best effort only
        return None
    return None


def urlsafe_b64_sha256(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")


# --------------------------------------------------------------------------- #
# 1. venv shape
# --------------------------------------------------------------------------- #
def check_venv_shape() -> None:
    H.record("sys.prefix", sys.prefix)
    H.record("sys.base_prefix", sys.base_prefix)
    H.record("python", sys.version.split()[0])

    if not PYVENV_CFG.is_file():
        H.check("pyvenv.cfg exists", False, f"missing: {PYVENV_CFG}")
        return
    text = PYVENV_CFG.read_text(encoding="utf-8", errors="replace")
    H.records["pyvenv_cfg"] = text
    declared = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("include-system-site-packages"):
            _, _, value = stripped.partition("=")
            declared = value.strip().lower()
            break
    H.check(
        "pyvenv.cfg include-system-site-packages = false",
        declared == "false",
        f"declared={declared!r} (file: {PYVENV_CFG})",
    )


# --------------------------------------------------------------------------- #
# 2. torch / torch_npu
# --------------------------------------------------------------------------- #
def check_torch() -> None:
    try:
        import torch  # noqa: PLC0415
    except Exception as exc:  # pragma: no cover - environment dependent
        H.check("import torch", False, f"{type(exc).__name__}: {exc}")
        return

    H.records["torch_version"] = torch.__version__
    H.check(
        f"torch.__version__ == {EXPECTED_TORCH!r}",
        torch.__version__ == EXPECTED_TORCH,
        f"got {torch.__version__!r}",
    )

    try:
        import torch_npu  # noqa: PLC0415
    except Exception as exc:
        H.check("import torch_npu", False, f"{type(exc).__name__}: {exc}")
        return

    H.records["torch_npu_version"] = getattr(torch_npu, "__version__", None)
    H.check(
        f"torch_npu.__version__ == {EXPECTED_TORCH_NPU!r}",
        getattr(torch_npu, "__version__", None) == EXPECTED_TORCH_NPU,
        f"got {getattr(torch_npu, '__version__', None)!r}",
    )

    try:
        available = bool(torch.npu.is_available())
    except Exception as exc:
        H.check("torch.npu.is_available()", False, f"{type(exc).__name__}: {exc}")
        return
    H.check("torch.npu.is_available()", available, f"got {available}")

    # ---- record-only (never a pass/fail criterion) ----
    try:
        H.record("soc_name", torch.npu.get_device_name(0))
    except Exception as exc:
        H.record("soc_name", f"<unavailable: {type(exc).__name__}: {exc}>")
    try:
        import torch_npu.npu.utils as npu_utils  # noqa: PLC0415

        H.record("cann_version", npu_utils.get_cann_version())
    except Exception as exc:
        H.record("cann_version", f"<unavailable: {type(exc).__name__}: {exc}>")


# --------------------------------------------------------------------------- #
# 3. triton ownership
# --------------------------------------------------------------------------- #
def _record_claimants(site_packages: Path, relpath: str) -> Dict[str, str]:
    """``{dist-info dir name: sha256=<b64>}`` for every RECORD claiming ``relpath``."""
    claimants: Dict[str, str] = {}
    for record in sorted(site_packages.glob("*.dist-info/RECORD")):
        try:
            text = record.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if not line:
                continue
            parts = line.split(",")
            if parts[0] != relpath:
                continue
            claimants[record.parent.name] = parts[1] if len(parts) > 1 else ""
            break
    return claimants


def _all_record_paths(site_packages: Path, prefix: str) -> set:
    claimed = set()
    for record in sorted(site_packages.glob("*.dist-info/RECORD")):
        try:
            text = record.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if not line:
                continue
            first = line.split(",", 1)[0]
            if first.startswith(prefix):
                claimed.add(first)
    return claimed


def check_triton() -> None:
    try:
        import triton  # noqa: PLC0415
    except Exception as exc:
        H.check("import triton", False, f"{type(exc).__name__}: {exc}")
        return

    version = getattr(triton, "__version__", None)
    H.records["triton_module_version"] = version
    H.check(
        f"triton.__version__ == {EXPECTED_TRITON_MODULE_VERSION!r} (triton_ascend's own module)",
        version == EXPECTED_TRITON_MODULE_VERSION,
        f"got {version!r}",
    )

    try:
        ascend_version = importlib_metadata.version("triton_ascend")
    except Exception as exc:
        ascend_version = None
        H.check(
            f"importlib.metadata.version('triton_ascend') == {EXPECTED_TRITON_ASCEND!r}",
            False,
            f"{type(exc).__name__}: {exc}",
        )
    else:
        H.records["triton_ascend_version"] = ascend_version
        H.check(
            f"importlib.metadata.version('triton_ascend') == {EXPECTED_TRITON_ASCEND!r}",
            ascend_version == EXPECTED_TRITON_ASCEND,
            f"got {ascend_version!r}",
        )

    site_packages = Path(sysconfig.get_path("purelib"))
    init_path = site_packages / TRITON_INIT_RELPATH
    if not init_path.is_file():
        H.check("site-packages/triton/__init__.py exists", False, f"missing: {init_path}")
        return

    claimants = _record_claimants(site_packages, TRITON_INIT_RELPATH)
    owner_set = frozenset(normalise(name) for name in claimants)
    H.records["triton_init_record_owners"] = sorted(claimants)
    H.check(
        "RECORD owner set of triton/__init__.py is one of the two allowed sets",
        owner_set in ALLOWED_TRITON_INIT_OWNERS,
        "owners="
        + (", ".join(sorted(claimants)) or "<none>")
        + " | allowed: "
        + " OR ".join("{" + ", ".join(sorted(s)) + "}" for s in ALLOWED_TRITON_INIT_OWNERS),
    )

    expected_b64 = None
    for name, digest in claimants.items():
        if normalise(name) == "triton-ascend-3.2.1.dist-info":
            expected_b64 = digest.split("=", 1)[1] if digest.startswith("sha256=") else None
    on_disk_b64 = urlsafe_b64_sha256(init_path.read_bytes())
    H.records["triton_init_sha256"] = hashlib.sha256(init_path.read_bytes()).hexdigest()
    H.check(
        "on-disk triton/__init__.py sha256 matches triton_ascend's RECORD",
        expected_b64 is not None and on_disk_b64 == expected_b64,
        f"on-disk(sha256={on_disk_b64}) expected(sha256={expected_b64})",
    )

    # ---- orphans: reported, never fatal ----
    try:
        claimed = _all_record_paths(site_packages, "triton/")
        on_disk = set()
        root = site_packages / "triton"
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(site_packages).as_posix()
            if "__pycache__/" in rel or rel.endswith(".pyc"):
                continue
            on_disk.add(rel)
        orphans = sorted(on_disk - claimed)
        H.record("triton_orphan_file_count", len(orphans))
        if orphans:
            H.record("triton_orphan_files_head", orphans[:10])
    except Exception as exc:  # pragma: no cover - defensive
        H.record("triton_orphan_file_count", f"<unavailable: {type(exc).__name__}: {exc}>")


# --------------------------------------------------------------------------- #
# 4. nanotron Requires-Dist hygiene
# --------------------------------------------------------------------------- #
def _requirement_name(spec: str) -> str:
    out = []
    for ch in spec.strip():
        if ch.isalnum() or ch in "-_.":
            out.append(ch)
        else:
            break
    return "".join(out)


def check_nanotron_requires() -> None:
    try:
        dist = importlib_metadata.distribution("nanotron")
    except Exception as exc:
        H.check("importlib.metadata.distribution('nanotron')", False, f"{type(exc).__name__}: {exc}")
        return

    requires = dist.requires or []
    unconditional: List[str] = []
    extra_gated: List[str] = []
    for raw in requires:
        spec, _, marker = raw.partition(";")
        name = _requirement_name(spec)
        if not name:
            continue
        if "extra ==" in marker or "extra==" in marker:
            extra_gated.append(name)
        else:
            unconditional.append(name)

    offenders = sorted({normalise(n) for n in unconditional} & {normalise(n) for n in FORBIDDEN_NANOTRON_REQUIRES})
    H.check(
        "nanotron Requires-Dist declares neither pyarrow nor transformers (unconditional)",
        not offenders,
        "unconditional offenders="
        + (", ".join(offenders) or "<none>")
        + " | extra-gated (informational, pyproject is out of scope for this script): "
        + (", ".join(sorted({normalise(n) for n in extra_gated})) or "<none>"),
    )


# --------------------------------------------------------------------------- #
# 5. CANN environment
# --------------------------------------------------------------------------- #
def _path_entries(var: str) -> List[str]:
    return [p for p in os.environ.get(var, "").split(":") if p]


def check_cann_env() -> None:
    ld = _path_entries("LD_LIBRARY_PATH")
    required_ld = expected_ld_library_dirs()
    if required_ld:
        missing_ld = [p for p in required_ld if p not in ld]
        ld_detail = "missing=" + (", ".join(missing_ld) or "<none>") + " | expected=" + ", ".join(required_ld)
    else:
        missing_ld = ["<cannot derive expected dirs>"]
        ld_detail = "cannot derive expected dirs: set ASCEND_HOME_PATH " "(or NANOTRON_NPU_LD_LIBRARY_PATH)"
    H.check(
        "LD_LIBRARY_PATH contains the 4 load-bearing CANN/driver dirs",
        not missing_ld,
        ld_detail,
    )

    pp = _path_entries("PYTHONPATH")
    required_pp = expected_pythonpath_entries()
    if required_pp:
        missing_pp = [p for p in required_pp if p not in pp]
        pp_detail = "missing=" + (", ".join(missing_pp) or "<none>") + " | expected=" + ", ".join(required_pp)
    else:
        missing_pp = ["<cannot derive expected dirs>"]
        pp_detail = "cannot derive expected dirs: set ASCEND_HOME_PATH " "(or NANOTRON_NPU_CANN_PYTHONPATH)"
    H.check(
        "PYTHONPATH contains the 4 CANN entries",
        not missing_pp,
        pp_detail,
    )

    ascend_home = os.environ.get("ASCEND_HOME_PATH", "")
    H.check("ASCEND_HOME_PATH is set", bool(ascend_home.strip()), f"value={ascend_home!r}")
    H.records["LD_LIBRARY_PATH"] = os.environ.get("LD_LIBRARY_PATH", "")
    H.records["PYTHONPATH"] = os.environ.get("PYTHONPATH", "")
    H.records["ASCEND_HOME_PATH"] = ascend_home


# --------------------------------------------------------------------------- #
# 6. pip freeze vs requirements-npu.txt
# --------------------------------------------------------------------------- #
def parse_pinned_requirements(path: Path) -> List[Tuple[str, str]]:
    pins: List[Tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        name, sep, version = stripped.partition("==")
        if not sep:
            continue
        pins.append((normalise(name.strip()), version.strip()))
    return pins


def parse_pip_freeze(stdout: str) -> Dict[str, str]:
    installed: Dict[str, str] = {}
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-e "):
            continue
        if " @ " in stripped:
            name = stripped.split(" @ ", 1)[0].strip()
            try:
                version = importlib_metadata.version(name)
            except Exception:
                continue
            installed[normalise(name)] = version
            continue
        for sep in ("===", "=="):
            if sep in stripped:
                name, _, version = stripped.partition(sep)
                installed[normalise(name.strip())] = version.strip()
                break
    return installed


def check_pip_freeze() -> None:
    if not REQUIREMENTS.is_file():
        H.check("examples/npu/requirements-npu.txt exists", False, f"missing: {REQUIREMENTS}")
        return

    site_packages = sysconfig.get_path("purelib")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "freeze", "--path", site_packages],
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
    except Exception as exc:
        H.check("pip freeze --path <site-packages>", False, f"{type(exc).__name__}: {exc}")
        return

    if proc.returncode != 0:
        H.check(
            "pip freeze --path <site-packages>",
            False,
            f"exit={proc.returncode} stderr={proc.stderr.strip()[:400]!r}",
        )
        return

    H.records["pip_freeze_sha256"] = hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest()
    installed = parse_pip_freeze(proc.stdout)
    pins = parse_pinned_requirements(REQUIREMENTS)

    missing = [(n, v) for n, v in pins if n not in installed]
    mismatched = [(n, v, installed[n]) for n, v in pins if n in installed and installed[n] != v]

    ok = not missing and not mismatched
    detail_parts = []
    if missing:
        detail_parts.append("missing=" + ", ".join(f"{n}=={v}" for n, v in missing))
    if mismatched:
        detail_parts.append("mismatched=" + ", ".join(f"{n}: want {v} got {got}" for n, v, got in mismatched))
    if not detail_parts:
        detail_parts.append(f"{len(pins)} pins matched")
    H.check(
        "pip freeze (restricted to pinned names) == requirements-npu.txt",
        ok,
        " | ".join(detail_parts),
    )


# --------------------------------------------------------------------------- #
# 7. record-only: npu-smi head
# --------------------------------------------------------------------------- #
def record_npu_smi() -> None:
    try:
        proc = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, check=False, timeout=120)
        head = "\n".join(proc.stdout.splitlines()[:20])
    except Exception as exc:
        head = f"<unavailable: {type(exc).__name__}: {exc}>"
    H.record("npu_smi_info_head", "\n" + head)


# --------------------------------------------------------------------------- #
# 8. optional fingerprint
# --------------------------------------------------------------------------- #
def maybe_write_fingerprint() -> None:
    out = os.environ.get("NANOTRON_NPU_ENV_FINGERPRINT_OUT")
    if not out:
        return

    path = Path(out)
    if not path.is_absolute():
        H.check("NANOTRON_NPU_ENV_FINGERPRINT_OUT is an absolute path", False, f"got {out!r}")
        return
    resolved = path.resolve()
    try:
        resolved.relative_to(REPO_ROOT)
    except ValueError:
        pass
    else:
        H.check(
            "NANOTRON_NPU_ENV_FINGERPRINT_OUT is outside the repository",
            False,
            f"{resolved} is inside {REPO_ROOT}; refusing to write into the repo",
        )
        return

    wheelhouse = discover_wheelhouse()
    sha256sums = Path(wheelhouse) / "SHA256SUMS" if wheelhouse else None
    fingerprint: Dict[str, Any] = {
        "pyvenv_cfg": H.records.get("pyvenv_cfg", ""),
        "sys_base_prefix": sys.base_prefix,
        "sys_prefix": sys.prefix,
        "python": sys.version.split()[0],
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "ASCEND_HOME_PATH": os.environ.get("ASCEND_HOME_PATH", ""),
        "pip_freeze_sha256": H.records.get("pip_freeze_sha256"),
        "requirements_npu_sha256": sha256_file(REQUIREMENTS) if REQUIREMENTS.is_file() else None,
        "wheelhouse": wheelhouse,
        "wheelhouse_sha256sums_sha256": (
            sha256_file(sha256sums) if sha256sums is not None and sha256sums.is_file() else None
        ),
        "torch_version": H.records.get("torch_version"),
        "torch_npu_version": H.records.get("torch_npu_version"),
        "triton_module_version": H.records.get("triton_module_version"),
        "triton_ascend_version": H.records.get("triton_ascend_version"),
        "triton_init_sha256": H.records.get("triton_init_sha256"),
        "triton_init_record_owners": H.records.get("triton_init_record_owners"),
        "triton_orphan_file_count": H.records.get("triton_orphan_file_count"),
        "soc_name": H.records.get("soc_name"),
        "cann_version": H.records.get("cann_version"),
        "npu_smi_info_head": H.records.get("npu_smi_info_head"),
        "checks_failed": H.failures,
    }

    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(json.dumps(fingerprint, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except Exception as exc:
        H.check("write env fingerprint", False, f"{resolved}: {type(exc).__name__}: {exc}")
        return
    H.check("write env fingerprint", True, str(resolved))


# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 78)
    print("nanotron NPU environment self-check")
    print("=" * 78)

    check_venv_shape()
    check_torch()
    check_triton()
    check_nanotron_requires()
    check_cann_env()
    check_pip_freeze()
    record_npu_smi()
    maybe_write_fingerprint()

    print("-" * 78)
    if H.failures:
        print(f"RESULT: FAIL ({H.failures} check(s) failed)")
        return 1
    print("RESULT: PASS (all checks held)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
