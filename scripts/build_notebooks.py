"""Build runnable notebooks from book chapters for the Colab and molab buttons.

For each chapter, writes two files under notebooks/:

    notebooks/<chapter>.ipynb   Jupyter notebook (the "Open in Colab" button)
    notebooks/<chapter>.py      marimo notebook  (the "Open in molab" button)

The {{< launch path="notebooks/<chapter>" >}} shortcode links to both.

Usage, from the repository root:

    python scripts/build_notebooks.py                      # the default chapters
    python scripts/build_notebooks.py 154-classification-metrics-roc-auc.qmd

Requirements: quarto on PATH, and marimo in the running interpreter
(`uv pip install marimo`, or the `notebooks` extra in pyproject.toml).

Chapters are preprocessed into a notebook-friendly .qmd before conversion:

* front matter and Quarto-only shortcodes/includes are dropped;
* plain ```python examples become executable cells, so a chapter whose code is
  shown but not executed (like the PyTorch chapter) still yields a runnable
  notebook;
* quarto-live {pyodide} cells become ordinary Python cells; exercise grading
  cells are dropped, and exercise hints and solutions are kept as markdown;
* {ojs} cells (browser-only widgets) are dropped;
* fenced div markers (:::) are removed, keeping their content.

Do not edit the generated notebooks by hand: change the chapter and rebuild.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "notebooks"
SITE_URL = "https://mikenguyen13.github.io/ai_in_action"

DEFAULT_CHAPTERS = [
    "087-logistic-regression-binary.qmd",
    "209-deep-learning-frameworks-pytorch.qmd",
]

FENCE_RE = re.compile(r"^(?P<ticks>`{3,})\s*(?P<info>.*)$")
DIV_RE = re.compile(r"^:{3,}\s*(?P<attrs>.*)$")
SHORTCODE_LINE_RE = re.compile(r"^\s*\{\{<\s*(include|launch)\b.*>\}\}\s*$")


def strip_front_matter(lines: list[str]) -> list[str]:
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                return lines[i + 1 :]
    return lines


def chapter_title(lines: list[str], fallback: str) -> str:
    for line in lines:
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def cell_options(body: list[str]) -> dict[str, str]:
    opts = {}
    for line in body:
        m = re.match(r"^#\|\s*([\w-]+)\s*:\s*(.*)$", line)
        if not m:
            break
        opts[m.group(1)] = m.group(2).strip().strip('"')
    return opts


def preprocess(text: str) -> str:
    """Turn a chapter .qmd into a .qmd that converts into a clean notebook."""
    lines = strip_front_matter(text.splitlines())
    out: list[str] = []
    # Stack of open fenced divs: True when the div is an exercise hint/solution.
    divs: list[bool] = []
    i = 0
    while i < len(lines):
        line = lines[i]

        if SHORTCODE_LINE_RE.match(line):
            i += 1
            continue

        fence = FENCE_RE.match(line)
        if fence:
            ticks, info = fence.group("ticks"), fence.group("info").strip()
            # Collect the whole code block.
            j = i + 1
            while j < len(lines) and lines[j].rstrip() != ticks:
                j += 1
            body = lines[i + 1 : j]
            i = j + 1
            in_exercise_text = any(divs)
            lang = info.strip("{}").split()[0].lower() if info else ""

            if lang == "ojs":
                continue  # browser-only widget
            if lang == "pyodide":
                opts = cell_options(body)
                if opts.get("check") == "true":
                    continue  # grading code is meaningless in a notebook
                code = [b for b in body if not b.startswith("#|")]
                if opts.get("setup") == "true":
                    code = ["# Setup for the exercise below"] + code
                elif opts.get("exercise"):
                    code = ["# Exercise: replace ______ with your answer"] + code
                out += ["```{python}"] + code + ["```"]
                continue
            if lang == "python" and info in ("python", "{python}") and not in_exercise_text:
                # Plain example or executed cell: make it runnable.
                out += ["```{python}"] + body + ["```"]
                continue
            # Anything else (solutions, other languages, text, diagrams) stays
            # as a non-executable markdown code block.
            out += [f"{ticks}{info.strip('{}')}"] + body + [ticks]
            continue

        div = DIV_RE.match(line)
        if div:
            attrs = div.group("attrs")
            if attrs:  # opening marker
                is_hint = ".hint" in attrs and "exercise=" in attrs
                is_solution = ".solution" in attrs and "exercise=" in attrs
                divs.append(is_hint or is_solution)
                if is_hint:
                    out += ["", "**Hint.**", ""]
                elif is_solution:
                    out += ["", "**Solution.**", ""]
            elif divs:  # closing marker
                divs.pop()
            i += 1
            continue

        out.append(line)
        i += 1

    # Collapse runs of blank lines left behind by removed blocks.
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return text


def header_cell(chapter: Path, title: str) -> dict:
    page = f"{SITE_URL}/{chapter.stem}.html"
    source = (
        f"**AI in Action**: [{title}]({page})\n\n"
        "This notebook is generated from the book chapter by `scripts/build_notebooks.py`. "
        "Code that the chapter shows as a fragment (for example a training loop that "
        "assumes a `train_loader` defined elsewhere) is kept as written, so some cells need "
        "the missing pieces filled in before they run. Exercises contain `______` blanks to "
        "complete."
    )
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def run(cmd: list[str], cwd: Path | None = None) -> None:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"command failed: {' '.join(cmd)}")


def build(chapter: Path, quarto: str) -> list[Path]:
    text = chapter.read_text(encoding="utf-8")
    title = chapter_title(strip_front_matter(text.splitlines()), chapter.stem)
    OUT_DIR.mkdir(exist_ok=True)
    ipynb = OUT_DIR / f"{chapter.stem}.ipynb"
    marimo_py = OUT_DIR / f"{chapter.stem}.py"

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"{chapter.stem}.qmd"
        src.write_text(preprocess(text), encoding="utf-8")
        run([quarto, "convert", str(src), "--output", str(ipynb)])

    nb = json.loads(ipynb.read_text(encoding="utf-8"))
    nb["cells"].insert(0, header_cell(chapter, title))
    nb.setdefault("metadata", {})["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    ipynb.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    run([sys.executable, "-m", "marimo", "convert", str(ipynb), "-o", str(marimo_py)])
    return [ipynb, marimo_py]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("chapters", nargs="*", default=DEFAULT_CHAPTERS,
                        help="chapter .qmd files (default: %(default)s)")
    args = parser.parse_args(argv)

    quarto = shutil.which("quarto")
    if not quarto:
        raise SystemExit("quarto is not on PATH")
    try:
        import marimo  # noqa: F401
    except ImportError:
        raise SystemExit("marimo is not installed in this interpreter (uv pip install marimo)")

    for name in args.chapters:
        chapter = (ROOT / name) if not Path(name).is_absolute() else Path(name)
        if not chapter.exists():
            raise SystemExit(f"no such chapter: {name}")
        for path in build(chapter, quarto):
            print(f"wrote {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
