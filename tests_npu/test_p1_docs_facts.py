"""Documentation facts (docs / examples README) — derived consistency checks.

The numbers in the English user docs (versions, example counts, config table,
shim/registry counts, ULP bound) drift easily, so each of them is checked against the
live source / filesystem instead of being pinned here.

Running prerequisites
---------------------
* every test carries the registered ``cpu`` marker; module import touches no torch /
  torch_npu / nanotron state.
* environment probes only read version strings (``import torch`` / ``torch_npu`` ...);
  a missing dependency skips the version-table check with an explicit ``pytest.skip``.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_NPU = REPO_ROOT / "tests_npu"
EXAMPLES_NPU = REPO_ROOT / "examples" / "npu"
DOCS = REPO_ROOT / "docs" / "ascend_npu_training.md"
EXAMPLES_README = EXAMPLES_NPU / "README.md"
TIED_WEIGHTS_TEST = TESTS_NPU / "test_tied_weights_determinism.py"

ALLOW_LISTED_FILES = (
    EXAMPLES_NPU / "setup_env.sh",
    EXAMPLES_NPU / "selfcheck_env.py",
)

#: Constructed by concatenation so this file does not match its own scan.
_ABS_PREFIXES: Tuple[str, ...] = (
    "/" + "home/",
    "/" + "root/",
    "/usr/local/" + "Ascend",
)
_ABS_BOUNDARY = re.compile("(?<![A-Za-z0-9_.\\-])(?:" + "|".join(re.escape(prefix) for prefix in _ABS_PREFIXES) + ")")

_DANGLING_CITATION = "tests/" + "test_npu_sp_pp_assertions.py"

_ENV_TOKEN_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _cells(line: str) -> List[str]:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return []
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def _is_separator(cells: Sequence[str]) -> bool:
    return bool(cells) and all(set(cell) <= set("-: ") and cell for cell in cells)


def _markdown_tables(text: str) -> List[Tuple[List[str], List[List[str]]]]:
    tables: List[Tuple[List[str], List[List[str]]]] = []
    current: List[List[str]] = []
    for line in text.splitlines():
        cells = _cells(line)
        if cells:
            current.append(cells)
            continue
        if current:
            tables.append(_finish_table(current))
            current = []
    if current:
        tables.append(_finish_table(current))
    return [table for table in tables if table[0]]


def _finish_table(rows: List[List[str]]) -> Tuple[List[str], List[List[str]]]:
    header = rows[0]
    data = [row for row in rows[1:] if not _is_separator(row)]
    return header, data


def _headings(text: str) -> List[Tuple[int, int, str]]:
    out: List[Tuple[int, int, str]] = []
    for index, line in enumerate(text.splitlines()):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            out.append((index, level, stripped.lstrip("#").strip()))
    return out


def _section_lines(text: str, predicate) -> List[str]:
    lines = text.splitlines()
    collected: List[str] = []
    headings = _headings(text)
    for position, (index, level, title) in enumerate(headings):
        if not predicate(title):
            continue
        end = len(lines)
        for next_index, next_level, _ in headings[position + 1 :]:
            if next_level <= level:
                end = next_index
                break
        collected.extend(lines[index + 1 : end])
    return collected


def _clean_cell(cell: str) -> str:
    return cell.replace("`", "").replace("*", "").strip()


def _module_version(name: str) -> str:
    try:
        module = __import__(name)
    except Exception as exc:
        pytest.skip(
            f"probe dependency missing: `import {name}` failed ({type(exc).__name__}: {exc}); "
            "skipping the version-table check (allowed on a pure CPU host)"
        )
    version = getattr(module, "__version__", None)
    if not (isinstance(version, str) and version.strip()):
        pytest.skip(f"probe dependency abnormal: {name} has no usable __version__")
    return version


def _probes() -> Dict[str, str]:
    import platform as stdlib_platform

    return {
        "torch": _module_version("torch"),
        "torch_npu": _module_version("torch_npu"),
        "python": stdlib_platform.python_version(),
        "transformers": _module_version("transformers"),
        "einops": _module_version("einops"),
        "psutil": _module_version("psutil"),
        "pyarrow": _module_version("pyarrow"),
    }


def _version_table() -> List[List[str]]:
    text = _text(DOCS)
    for header, rows in _markdown_tables(text):
        joined = " ".join(header)
        if "version" in joined.lower():
            return rows
    raise AssertionError(f"{DOCS}: no version table found (header must contain 'Version')")


_PROBE_LABELS: Dict[str, Tuple[Tuple[str, ...], bool]] = {
    "torch": (("torch", "pytorch"), True),
    "torch_npu": (("torch_npu", "torchnpu"), True),
    "python": (("python",), True),
    "transformers": (("transformers",), True),
    "einops": (("einops",), False),
    "psutil": (("psutil",), False),
    "pyarrow": (("pyarrow",), False),
    "triton": (("triton",), False),
}


def _normalise(cell: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", cell.lower()).strip("_")


def _row_for(rows: Iterable[List[str]], name: str) -> List[List[str]]:
    aliases, exact = _PROBE_LABELS.get(name, ((name,), True))
    other_exact = {
        alias for other, (other_aliases, _) in _PROBE_LABELS.items() if other != name for alias in other_aliases
    }
    matched: List[List[str]] = []
    for row in rows:
        if not row:
            continue
        cell = _normalise(row[0])
        if not cell:
            continue
        tokens = set(cell.split("_"))
        if exact:
            if cell in aliases:
                matched.append(row)
        elif tokens & set(aliases):
            matched.append(row)
    if matched:
        return matched
    for row in rows:
        if not row:
            continue
        cell = _normalise(row[0])
        if not cell or (cell in other_exact and cell not in aliases):
            continue
        if set(cell.split("_")) & set(aliases):
            matched.append(row)
    return matched


# --------------------------------------------------------------------------- #
# 1. version table
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_version_table_matches_env():
    rows = _version_table()
    probes = _probes()
    for name, version in sorted(probes.items()):
        matching = _row_for(rows, name)
        assert matching, f"version table has no row for {name} (measured {version})"
        stated = [cell for row in matching for cell in row[1:]]
        assert any(version in cell for cell in stated), f"{name}: docs do not state measured version {version!r}"

    triton_version = _module_version("triton")
    triton_rows = _row_for(rows, "triton")
    assert triton_rows, f"version table has no triton row (measured module version {triton_version})"
    stated = [cell for row in triton_rows for cell in row[1:]]
    assert any(triton_version in cell for cell in stated), f"triton: docs do not state {triton_version!r}"

    text = _text(DOCS)
    lines = text.splitlines()
    owner = "triton_ascend-3.2.1.dist-info"
    markers = ("single owner", "sole", "only")
    windows = ["\n".join(lines[max(0, i - 2) : i + 3]) for i, line in enumerate(lines) if "RECORD" in line]
    assert windows, "docs do not mention RECORD (triton RECORD ownership must be stated)"
    assert any(
        owner in window and any(marker in window.lower() or marker in window for marker in markers)
        for window in windows
    ), f"docs do not state the single RECORD owner {owner}"


# --------------------------------------------------------------------------- #
# 2. example counts
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_example_counts_match_filesystem():
    filesystem = {
        "yaml": len(sorted(EXAMPLES_NPU.glob("*.yaml"))),
        "shell": len(sorted(EXAMPLES_NPU.glob("*.sh"))),
        "python": len(sorted(EXAMPLES_NPU.glob("*.py"))),
    }
    patterns = {
        "yaml": r"(\d+)\s+YAML\s+configs?\b",
        "shell": r"(\d+)\s+shell\s+scripts?\b",
        "python": r"(\d+)\s+Python\s+files?\b",
    }
    for path in (DOCS, EXAMPLES_README):
        text = _text(path)
        for key, pattern in patterns.items():
            claims = [int(m.group(1)) for m in re.finditer(pattern, text, re.IGNORECASE)]
            assert claims, f"{path.relative_to(REPO_ROOT)}: no '{key}' count claim found"
            bad = [c for c in claims if c != filesystem[key]]
            assert not bad, f"{path.relative_to(REPO_ROOT)}: {key} count {bad} != filesystem {filesystem[key]}"


# --------------------------------------------------------------------------- #
# 3. config table
# --------------------------------------------------------------------------- #


def _config_table() -> Tuple[List[str], List[List[str]]]:
    text = _text(EXAMPLES_README)
    for header, rows in _markdown_tables(text):
        normalised = [_clean_cell(cell).replace(" ", "") for cell in header]
        if any("dp/tp/pp/cp/ep" in cell for cell in normalised) and any("train_steps" in cell for cell in normalised):
            return header, rows
    raise AssertionError(f"{EXAMPLES_README}: no config table (header needs dp/tp/pp/cp/ep and train_steps)")


@pytest.mark.cpu
def test_config_table_matches_yaml():
    import yaml

    header, rows = _config_table()
    normalised_header = [_clean_cell(cell).replace(" ", "") for cell in header]
    file_index = next(index for index, cell in enumerate(normalised_header) if "config" in cell.lower())
    par_index = next(index for index, cell in enumerate(normalised_header) if "dp/tp/pp/cp/ep" in cell)
    steps_index = next(index for index, cell in enumerate(normalised_header) if "train_steps" in cell)

    assert rows, "config table has no data rows"
    problems: List[str] = []
    checked = 0
    for row in rows:
        name = _clean_cell(row[file_index])
        if not name:
            continue
        path = EXAMPLES_NPU / name
        if not path.is_file():
            problems.append(f"{name}: file does not exist ({path})")
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        parallelism = data.get("parallelism") or {}
        tokens = data.get("tokens") or {}
        actual_par = [
            parallelism.get("dp"),
            parallelism.get("tp"),
            parallelism.get("pp"),
            parallelism.get("context_parallel_size"),
            parallelism.get("expert_parallel_size"),
        ]
        stated_par = [part for part in _clean_cell(row[par_index]).split("/") if part != ""]
        if len(stated_par) != 5:
            problems.append(f"{name}: dp/tp/pp/cp/ep column is not 5 segments: {row[par_index]!r}")
            continue
        try:
            stated_values = [int(part) for part in stated_par]
        except ValueError:
            problems.append(f"{name}: dp/tp/pp/cp/ep column has a non-integer: {row[par_index]!r}")
            continue
        if stated_values != actual_par:
            problems.append(f"{name}: docs say {stated_values}, yaml says {actual_par}")

        stated_steps = _clean_cell(row[steps_index])
        try:
            stated_steps_value = int(stated_steps)
        except ValueError:
            problems.append(f"{name}: train_steps column is not an integer: {stated_steps!r}")
            continue
        if stated_steps_value != tokens.get("train_steps"):
            problems.append(
                f"{name}: docs say train_steps={stated_steps_value}, yaml says {tokens.get('train_steps')}"
            )
        checked += 1

    assert not problems, "config table does not match yaml: " + "; ".join(problems)
    assert checked == len(rows), f"expected to check {len(rows)} rows, checked {checked}"


# --------------------------------------------------------------------------- #
# 4. MAX_CROSS_IMPL_ULP
# --------------------------------------------------------------------------- #


def _code_ulp_constant() -> int:
    tree = ast.parse(TIED_WEIGHTS_TEST.read_text(encoding="utf-8"), filename=str(TIED_WEIGHTS_TEST))
    for node in tree.body:
        targets: List[ast.expr] = []
        value: Optional[ast.expr] = None
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        for target in targets:
            if isinstance(target, ast.Name) and target.id == "MAX_CROSS_IMPL_ULP":
                assert isinstance(value, ast.Constant) and isinstance(value.value, int)
                return int(value.value)
    raise AssertionError(f"{TIED_WEIGHTS_TEST}: MAX_CROSS_IMPL_ULP not found")


@pytest.mark.cpu
def test_max_cross_impl_ulp_matches_code():
    code_value = _code_ulp_constant()
    claims: List[Tuple[int, str]] = []
    for path in (DOCS, EXAMPLES_README):
        for match in re.finditer(r"MAX_CROSS_IMPL_ULP\s*=\s*(\d+)", _text(path)):
            claims.append((int(match.group(1)), str(path.relative_to(REPO_ROOT))))
    assert claims, "docs do not state MAX_CROSS_IMPL_ULP (check would be vacuous)"
    mismatched = [(value, where) for value, where in claims if value != code_value]
    assert not mismatched, f"MAX_CROSS_IMPL_ULP drift: code={code_value}, docs={mismatched}"


# --------------------------------------------------------------------------- #
# 5. fallback default
# --------------------------------------------------------------------------- #

_RECORD_IS_DEFAULT_RE = re.compile(
    r"default(?:\s+[A-Za-z0-9_`-]+){0,3}\s*(?:is|=|:)?\s*[`\"']*\s*record(?![A-Za-z0-9_])"
    r"|record\s*[`\"']*\s*(?:is|=)\s*[`\"']*\s*(?:the\s+)?default",
    re.IGNORECASE,
)


@pytest.mark.cpu
def test_fallback_default_is_strict_in_docs():
    from nanotron.npu import fallback

    assert fallback.DEFAULT_FALLBACK_MODE == "strict"
    for genuine in ("default fallback mode is `record`", "`record` is the default", "default is record"):
        assert _RECORD_IS_DEFAULT_RE.search(genuine), f"guard would miss: {genuine!r}"
    for benign in ("`record` is the escape hatch", "default mode is `strict`"):
        assert not _RECORD_IS_DEFAULT_RE.search(benign), f"guard false positive: {benign!r}"
    problems: List[str] = []
    stated_strict = False
    for path in (DOCS, EXAMPLES_README):
        text = _text(path)
        if _RECORD_IS_DEFAULT_RE.search(text):
            problems.append(f"{path.relative_to(REPO_ROOT)}: claims record is the default")
        if re.search(r"default[^\n.]{0,60}strict", text, re.IGNORECASE):
            stated_strict = True
    assert not problems, "docs disagree with the code default: " + "; ".join(problems)
    assert stated_strict, "docs do not state that the fused-kernel fallback default is strict"


# --------------------------------------------------------------------------- #
# 6. shim / family claims
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_shim_and_family_claims():
    from nanotron.npu import registry, shims

    shim_count = len(registry.dump_shims())
    family_count = len(shims.FAMILY_BUILDERS)
    doc_paths = (DOCS, EXAMPLES_README)
    shim_claims: List[Tuple[int, str]] = []
    family_claims: List[Tuple[int, str]] = []
    for path in doc_paths:
        text = _text(path)
        for match in re.finditer(r"(\d+)\s+shims?\b", text, re.IGNORECASE):
            shim_claims.append((int(match.group(1)), str(path.relative_to(REPO_ROOT))))
        for match in re.finditer(r"(?<![A-Za-z_])shims?\s*[:=]\s*(\d+)", text, re.IGNORECASE):
            shim_claims.append((int(match.group(1)), str(path.relative_to(REPO_ROOT))))
        for match in re.finditer(r"(\d+)\s+module\s+families\b", text, re.IGNORECASE):
            family_claims.append((int(match.group(1)), str(path.relative_to(REPO_ROOT))))

    assert shim_claims, f"docs do not state the shim count (measured {shim_count})"
    mismatched_shims = [claim for claim in shim_claims if claim[0] != shim_count]
    assert not mismatched_shims, f"shim count drift: registry={shim_count}, docs={mismatched_shims}"
    assert family_claims, f"docs do not state the module family count (measured {family_count})"
    mismatched_families = [claim for claim in family_claims if claim[0] != family_count]
    assert not mismatched_families, f"module family drift: FAMILY_BUILDERS={family_count}, docs={mismatched_families}"

    forbidden = "9" + " module families"
    for path in doc_paths:
        assert forbidden not in _text(path), f"{path.relative_to(REPO_ROOT)} claims {forbidden!r}"


# --------------------------------------------------------------------------- #
# 7. dangling citation
# --------------------------------------------------------------------------- #


def _scanned_files() -> List[Path]:
    files: List[Path] = [DOCS, EXAMPLES_README]
    files.extend(sorted(EXAMPLES_NPU.glob("*.yaml")))
    files.extend(sorted(EXAMPLES_NPU.glob("*.py")))
    files.extend(sorted(TESTS_NPU.glob("*.py")))
    return [path for path in files if path not in ALLOW_LISTED_FILES and path.is_file()]


@pytest.mark.cpu
def test_no_dangling_citation():
    offenders = [f"{path.relative_to(REPO_ROOT)}" for path in _scanned_files() if _DANGLING_CITATION in _text(path)]
    assert not offenders, f"files cite the non-existent {_DANGLING_CITATION}: {offenders}"


# --------------------------------------------------------------------------- #
# 8. absolute paths + ${VAR} declarations
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_no_host_absolute_paths_in_docs_or_examples():
    offenders: List[str] = []
    for path in _scanned_files():
        for number, line in enumerate(_text(path).splitlines(), start=1):
            if _ABS_BOUNDARY.search(line):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{number}: {line.strip()}")
    assert not offenders, "host absolute paths are not allowed in docs/examples/tests: " + " | ".join(offenders)


@pytest.mark.cpu
def test_yaml_placeholders_are_declared():
    env_section = _section_lines(
        _text(DOCS),
        lambda title: ("env var" in title.lower()) or ("environment variable" in title.lower()),
    )
    assert env_section, "docs have no environment-variable section"
    declared: Set[str] = set()
    for line in env_section:
        declared.update(_ENV_TOKEN_RE.findall(line))
        declared.update(re.findall(r"(?<![A-Za-z0-9_])([A-Z][A-Z0-9_]{2,})(?![A-Za-z0-9_])", line))

    missing: Dict[str, Set[str]] = {}
    for path in sorted(EXAMPLES_NPU.glob("*.yaml")):
        used = set(_ENV_TOKEN_RE.findall(_text(path)))
        undeclared = used - declared
        if undeclared:
            missing[path.name] = undeclared
    assert not missing, f"yaml ${{VAR}} placeholders not declared in the docs env section: {missing}"


# --------------------------------------------------------------------------- #
# 9. registry counts + env var coverage
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_registry_counts_in_docs_match_registry():
    from nanotron.npu import registry

    patches = registry.dump_patches()
    shims = registry.dump_shims()
    claims = re.findall(
        r"(\d+)\s+registry\s+entries?\s*=\s*(\d+)\s+patches?\s*\+\s*(\d+)\s+shims?",
        _text(DOCS),
        re.IGNORECASE,
    )
    assert claims, "docs do not state 'N registry entries = N patches + N shims'"
    for total, patch, shim in claims:
        assert int(total) == len(patches) + len(shims)
        assert int(patch) == len(patches)
        assert int(shim) == len(shims)


@pytest.mark.cpu
def test_env_section_covers_runtime_env_vars():
    code_vars: Set[str] = set()
    for path in sorted((REPO_ROOT / "src" / "nanotron" / "npu").rglob("*.py")):
        for match in re.finditer(r"['\"]([A-Z][A-Z0-9_]{2,})['\"]", _text(path)):
            name = match.group(1)
            if name.startswith(("NANOTRON_", "TORCH_NPU_")) or name in (
                "MASTER_ADDR",
                "MASTER_PORT",
                "HCCL_NPU_SOCKET_PORT_RANGE",
                "ASCEND_RT_VISIBLE_DEVICES",
            ):
                code_vars.add(name)
    assert code_vars, "no env var names found in the source"

    section = "\n".join(
        _section_lines(
            _text(DOCS),
            lambda title: ("env var" in title.lower()) or ("environment variable" in title.lower()),
        )
    )
    assert section, "docs have no environment-variable section"
    missing = sorted(name for name in code_vars if name not in section)
    assert not missing, f"env-var section misses source variables: {missing}"
    for name in (
        "NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE",
        "NANOTRON_NPU_ALLOW_EXISTING_VENV",
        "TORCH_NPU_DEVICE_CAPABILITY",
        "MASTER_ADDR",
    ):
        assert name in section, f"env-var section misses {name}"


# --------------------------------------------------------------------------- #
# 10. documented boundaries / P0-1 evidence wording
# --------------------------------------------------------------------------- #


@pytest.mark.cpu
def test_boundaries_are_documented():
    docs = _text(DOCS)
    for marker in ("zero_stage >= 1", "_last_lr", "LOCAL_WORLD_SIZE < WORLD_SIZE"):
        assert marker in docs, f"docs missing boundary statement {marker!r}"
    for marker in (
        "Ascend910B3",
        "same major",
        "stable",
        "WARNING",
        "cross-major",
        "pre-release",
        "NANOTRON_NPU_ALLOW_UNKNOWN_CHIP",
        "CANN",
        "torch_npu",
    ):
        assert marker in docs, f"docs missing platform-gate statement {marker!r}"
    assert "nanotron.generation.decode" in docs, "docs missing decode target module"
    assert "not exclusive" in docs.lower(), "docs do not state that performance numbers are not exclusive"
    assert "wrong/repetitive" in docs, "docs missing the qualitative generation description"


@pytest.mark.cpu
def test_qwen2_resume_evidence_wording_is_honest():
    docs = _text(DOCS)
    assert (
        "invalid" in docs and "step-10 checkpoint" in docs
    ), "docs must state that the early Qwen2 resume artifact is invalid (missing step-10 checkpoint)"
    assert "re-verified" in docs, "docs must state that Qwen2 single-card resume was re-verified"
    assert "Qwen2 single-card resume" in docs, "docs must name the re-verified Qwen2 single-card resume"
