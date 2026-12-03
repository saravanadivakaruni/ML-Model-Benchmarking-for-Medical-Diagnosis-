"""Execute all project notebooks and collect their outputs for review.

Run from the repository root:
    python scripts/run_notebooks.py

Execution happens with Codes/ as the working directory so the notebooks can
resolve their checked-in dataset files using their documented relative paths.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
CODES = ROOT / "Codes"
OUTPUT_DIR = ROOT / "results" / "executed_notebooks"
SUMMARY_PATH = ROOT / "results" / "notebook_outputs.txt"

NOTEBOOKS = [
    "Cervical Cancer Behavior Risk Data Set.ipynb",
    "Parkinsons.ipynb",
    "SPECTF Heart Data Set.ipynb",
    "breast-cancer-wisconsin.ipynb",
    "d1p01M.ipynb",
    "d1p08F.ipynb",
    "haberman.ipynb",
    "mammographic masses.ipynb",
]


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries: list[str] = []

    for notebook_name in NOTEBOOKS:
        notebook_path = CODES / notebook_name
        if not notebook_path.is_file():
            raise FileNotFoundError(f"Missing notebook: {notebook_path}")

        print(f"\n=== Executing {notebook_name} ===", flush=True)
        notebook = nbformat.read(notebook_path, as_version=4)
        client = NotebookClient(
            notebook,
            timeout=3600,
            kernel_name="python3",
            allow_errors=False,
            resources={"metadata": {"path": str(CODES)}},
        )
        executed = client.execute()

        output_path = OUTPUT_DIR / notebook_name
        nbformat.write(executed, output_path)

        notebook_text: list[str] = [f"\n{'=' * 88}\n{notebook_name}\n{'=' * 88}"]
        for cell_number, cell in enumerate(executed.cells, start=1):
            for output in cell.get("outputs", []):
                output_type = output.get("output_type")
                if output_type == "stream":
                    value = output.get("text", "")
                    notebook_text.append(f"[cell {cell_number} stream]\n{value}")
                elif output_type in {"execute_result", "display_data"}:
                    data = output.get("data", {})
                    value = data.get("text/plain")
                    if value:
                        notebook_text.append(f"[cell {cell_number} output]\n{value}")
                elif output_type == "error":
                    notebook_text.append(
                        f"[cell {cell_number} ERROR] {output.get('ename')}: "
                        f"{output.get('evalue')}\n"
                        + "\n".join(output.get("traceback", []))
                    )

        summaries.append("\n".join(notebook_text))
        print(f"PASS: {notebook_name}", flush=True)

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text("\n".join(summaries), encoding="utf-8")
    print(f"\nAll {len(NOTEBOOKS)} notebooks executed successfully.")
    print(f"Captured notebook outputs in {SUMMARY_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
