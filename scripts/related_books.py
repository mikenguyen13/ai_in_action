"""Add a "Related in other books" list to the end of chapters that have one.

Reads _related_books.yml (chapter file stem -> at most three chapters in the
author's other books) and injects a short list after the chapter text, before
the "How to cite" box. The links are plain URLs: no UTM tags, so visits arrive
as referrals from this site.

Idempotent; runs as a Quarto post-render step, or by hand over an existing site:

    python scripts/related_books.py docs
"""
from __future__ import annotations

import html
import os
import pathlib
import re
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
BEGIN, END = "<!-- related-books:begin -->", "<!-- related-books:end -->"
# Insert before the first of these that is on the page (they are added by
# citation_meta.py and assistant_box.py), so the order does not depend on which
# script ran last.
ANCHORS = ("<!-- citation-box:begin -->", "<!-- assistant-box:begin -->", "</main>")


def load() -> dict[str, list[dict]]:
    data = yaml.safe_load((ROOT / "_related_books.yml").read_text(encoding="utf-8")) or {}
    for stem, links in data.items():
        if len(links) > 3:
            raise SystemExit(f"_related_books.yml: {stem} has more than three links")
        for link in links:
            if "utm_" in link["url"]:
                raise SystemExit(f"_related_books.yml: {stem} links with UTM tags: {link['url']}")
    return data


def block(links: list[dict]) -> str:
    items = "\n".join(
        f'<li><a href="{html.escape(x["url"], quote=True)}">{html.escape(x["title"])}</a>, '
        f'in <em>{html.escape(x["book"])}</em></li>'
        for x in links
    )
    return f"""{BEGIN}
<section id="related-in-other-books" class="related-books">
<h2 class="anchored">Related in other books</h2>
<ul>
{items}
</ul>
</section>
<style>
.related-books {{ margin-top: 2rem; }}
.related-books h2 {{ font-size: 1.15rem; border-bottom: 0; }}
.related-books ul {{ margin-bottom: 0; }}
</style>
{END}"""


def process(path: pathlib.Path, out_dir: pathlib.Path, related: dict) -> bool:
    rel = path.relative_to(out_dir).as_posix()
    if "/" in rel:
        return False
    with open(path, encoding="utf-8", newline="") as fh:
        text = fh.read()
    stripped = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n?", "", text, flags=re.S)
    links = related.get(path.stem)
    if links and "</main>" in stripped:
        anchor = next(a for a in ANCHORS if a in stripped)
        stripped = stripped.replace(anchor, block(links) + "\n" + anchor, 1)
    if stripped != text:
        path.write_text(stripped, encoding="utf-8", newline="")
    return bool(links) and "</main>" in stripped


def main() -> None:
    related = load()
    if len(sys.argv) > 1:
        out_dir = pathlib.Path(sys.argv[1]).resolve()
        files = sorted(out_dir.glob("*.html"))
    else:
        # Quarto post-render: only the pages this render produced.
        out_dir = ROOT / os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", "docs")
        listed = os.environ.get("QUARTO_PROJECT_OUTPUT_FILES", "")
        files = [pathlib.Path(p) for p in listed.splitlines() if p.endswith(".html")] or sorted(out_dir.glob("*.html"))
        files = [p if p.is_absolute() else ROOT / p for p in files]
    out_dir = out_dir.resolve()
    done = sum(process(p.resolve(), out_dir, related) for p in files if p.exists())
    print(f"related_books: {done} pages")


if __name__ == "__main__":
    main()
