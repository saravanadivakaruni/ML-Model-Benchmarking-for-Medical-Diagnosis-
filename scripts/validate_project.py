"""Static validation for the ML experiment scripts and notebooks.

Run from the repository root:
    python scripts/validate_project.py

This checks syntax and source consistency without executing experiments or requiring
the underlying datasets.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = {
    "Codes/Python/Cervical Cancer Behavior Risk Data Set.py":
        "Codes/Cervical Cancer Behavior Risk Data Set.ipynb",
    "Codes/Python/Parkinsons.py":
        "Codes/Parkinsons.ipynb",
    "Codes/Python/SPECTF Heart Data Set.py":
        "Codes/SPECTF Heart Data Set.ipynb",
    "Codes/Python/breast-cancer-wisconsin.py":
        "Codes/breast-cancer-wisconsin.ipynb",
    "Codes/Python/d1p01M.py":
        "Codes/d1p01M.ipynb",
    "Codes/Python/d1p08F.py":
        "Codes/d1p08F.ipynb",
    "Codes/Python/haberman.py":
        "Codes/haberman.ipynb",
    "Codes/Python/mammographic masses.py":
        "Codes/mammographic masses.ipynb",
}

FORBIDDEN_PATTERNS = {
    "suppressed warnings": r"warnings\.filterwarnings\(\s*['\"]ignore",
    "test-set scaler fitting": r"scaler\.(?:fit|fit_transform)\(\s*X_test",
    "test-set imputer fitting": r"imputer\.fit_transform\(\s*X_test",
    "private LinearSVC probability API": r"_predict_proba_lr",
    "scaled target labels": r"y_test_normalized",
}


def script_code_chunks(source: str) -> list[str]:
    """Return notebook code cells encoded by the exported '# In[n]:' markers."""
    lines = source.splitlines()
    markers = [
        index
        for index, line in enumerate(lines)
        if re.match(r"^# In\[\d+\]:\s*$", line)
    ]

    chunks: list[str] = []
    for marker_index, start in enumerate(markers):
        end = markers[marker_index + 1] if marker_index + 1 < len(markers) else len(lines)
        cell_lines = lines[start + 1:end]
        cell_lines = [
            line for line in cell_lines
            if not re.match(r"^# # .+$", line)
        ]
        while cell_lines and not cell_lines[0].strip():
            cell_lines.pop(0)
        while cell_lines and not cell_lines[-1].strip():
            cell_lines.pop()

        cell_source = "\n".join(cell_lines)
        if cell_source.strip():
            chunks.append(cell_source)
    return chunks


def notebook_code_source(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def check_experiment(script_relative: str, notebook_relative: str) -> list[str]:
    errors: list[str] = []
    script_path = ROOT / script_relative
    notebook_path = ROOT / notebook_relative

    if not script_path.is_file():
        return [f"Missing experiment script: {script_relative}"]
    if not notebook_path.is_file():
        return [f"Missing experiment notebook: {notebook_relative}"]

    script_source = script_path.read_text(encoding="utf-8")

    try:
        compile(script_source, str(script_path), "exec")
    except SyntaxError as exc:
        errors.append(
            f"{script_relative}: Python syntax error at line {exc.lineno}: {exc.msg}"
        )

    for label, pattern in FORBIDDEN_PATTERNS.items():
        if re.search(pattern, script_source):
            errors.append(f"{script_relative}: found forbidden pattern ({label})")

    if "MinMaxScaler" in script_source:
        if not re.search(
            r"scaler\.fit_transform\(\s*X_train(?:_imputed)?\s*\)",
            script_source,
        ):
            errors.append(f"{script_relative}: scaler is not fitted on training features")
        if not re.search(
            r"scaler\.transform\(\s*X_test(?:_imputed)?\s*\)",
            script_source,
        ):
            errors.append(f"{script_relative}: test features do not use the fitted scaler")

    if "KNNImputer" in script_source:
        if not re.search(r"imputer\.fit_transform\(\s*X_train\s*\)", script_source):
            errors.append(f"{script_relative}: imputer is not fitted on training features")
        if not re.search(r"imputer\.transform\(\s*X_test\s*\)", script_source):
            errors.append(f"{script_relative}: test features do not use the fitted imputer")

    try:
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return errors + [f"{notebook_relative}: invalid notebook JSON ({exc})"]

    if notebook.get("nbformat") != 4:
        errors.append(f"{notebook_relative}: expected notebook format version 4")

    actual_cells = [
        notebook_code_source(cell)
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    ]
    expected_cells = script_code_chunks(script_source)

    if actual_cells != expected_cells:
        errors.append(
            f"{notebook_relative}: code cells do not match {script_relative}"
        )

    for cell_index, cell_source in enumerate(actual_cells, start=1):
        try:
            compile(cell_source, f"{notebook_relative} cell {cell_index}", "exec")
        except SyntaxError as exc:
            errors.append(
                f"{notebook_relative} cell {cell_index}: "
                f"Python syntax error at line {exc.lineno}: {exc.msg}"
            )

    return errors


def main() -> int:
    failures: list[str] = []
    for script_relative, notebook_relative in EXPERIMENTS.items():
        failures.extend(check_experiment(script_relative, notebook_relative))

    if failures:
        print("PROJECT VALIDATION FAILED")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print(f"PASS: validated {len(EXPERIMENTS)} experiment scripts and notebooks.")
    print("PASS: Python syntax, notebook JSON, script/notebook consistency,")
    print("      and training-only preprocessing checks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
