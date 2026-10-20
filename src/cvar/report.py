"""Write analysis results to docs/results/<name>/ as Markdown with figures."""

import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from cvar import config

RESULTS_DIR = config.ROOT / "docs" / "results"


def results_dir(name: str) -> Path:
    path = RESULTS_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """A DataFrame as a Markdown table, index included."""
    def fmt(v):
        return format(v, floatfmt) if isinstance(v, float) else str(v)

    header = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [fmt(v) for v in row]) + " |")
    return "\n".join(lines)


FINDINGS = "## Findings"


def write_page(path: Path, page: str) -> None:
    """Write a generated results page, keeping any hand-written Findings section.

    Everything from a "## Findings" heading to the end of the existing file is
    interpretation written by people, so it is carried over on regeneration.
    """
    findings = f"{FINDINGS}\n\n_Not written yet._\n"
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if FINDINGS in old:
            findings = old[old.index(FINDINGS):]
    path.write_text(page.rstrip() + "\n\n" + findings, encoding="utf-8")


def provenance() -> str:
    """How and from which commit a results page was generated."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts"],
                               cwd=config.ROOT, capture_output=True, text=True).stdout.strip()
        commit += " (with uncommitted changes)" if dirty else ""
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    script = Path(sys.argv[0]).as_posix()
    return f"Generated {date.today()} by `python {script}` at commit `{commit}`."
