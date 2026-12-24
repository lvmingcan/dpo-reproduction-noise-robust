"""Build the final DOCX: Markdown -> Pandoc -> post-processed DOCX."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE_NAME = "DPO_report"
TEMP_NAME = BASE_NAME + "_pandoc.docx"
FINAL_NAME = BASE_NAME + ".docx"


def find_pandoc() -> Path:
    candidates = [shutil.which("pandoc")]
    candidates.extend(
        str(path)
        for path in [
            ROOT / ".venv" / "Lib" / "site-packages" / "pypandoc" / "files" / "pandoc.exe",
            ROOT.parent / ".venv-dpo" / "Lib" / "site-packages" / "pypandoc" / "files" / "pandoc.exe",
        ]
    )
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return Path(candidate)
    raise SystemExit("Pandoc not found. Install pypandoc_binary or put pandoc on PATH.")


def main() -> None:
    source = HERE / "report.md"
    text = source.read_text(encoding="utf-8")
    if "TODO" in text:
        raise SystemExit("report.md still contains TODO placeholders")
    pandoc = find_pandoc()
    temp = HERE / TEMP_NAME
    cmd = [
        str(pandoc),
        str(source),
        "-o",
        str(temp),
        "--reference-doc",
        str(HERE / "pandoc_reference.docx"),
        "--resource-path",
        f"{HERE};{ROOT}",
    ]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE))
    if result.returncode != 0:
        print(result.stderr)
        raise SystemExit(result.returncode)
    if result.stderr.strip():
        print(result.stderr[-2000:])
    postprocess = [sys.executable, str(HERE / "postprocess.py"), TEMP_NAME, FINAL_NAME]
    result = subprocess.run(postprocess, capture_output=True, text=True, cwd=str(HERE))
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise SystemExit(result.returncode)
    print(result.stdout.strip())
    print("Built", HERE / FINAL_NAME)


if __name__ == "__main__":
    main()
