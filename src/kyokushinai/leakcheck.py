"""Scan a directory tree for real names before it is published.

Reads the name map written by ``kyokushinai.anonymize`` and reports every file whose path or
text contains one of those names (matching ignores case, Turkish diacritics and whether words
are joined by spaces, underscores or hyphens). Exit code 1 if anything is found.

Only full names and raw file stems are matched. A first name or surname on its own is not, so
this check lowers the risk; it does not prove the tree is clean. Files that cannot be read as
text (PDF, images) are listed as unscanned.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from kyokushinai.anonymize import fold

SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules"}
_SEPARATORS = re.compile(r"[\s_\-]+")


def _squash(text: str) -> str:
    return _SEPARATORS.sub("", fold(text))


def load_needles(map_path: Path) -> list[str]:
    name_map = json.loads(map_path.read_text(encoding="utf-8"))
    needles = set()
    for group in ("athletes", "respondents", "raters"):
        needles.update(_squash(name) for name in name_map.get(group, {}))
    return sorted(needle for needle in needles if len(needle) >= 6)


def scan(root: Path, needles: list[str], skip: set[Path] | None = None):
    """Return (hits, unscanned): hits are (relative path, 'path' | 'content') pairs."""
    skip = {path.resolve() for path in (skip or set())}
    hits, unscanned = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or SKIP_DIRS & set(path.relative_to(root).parts):
            continue
        if any(parent in skip for parent in (path.resolve(), *path.resolve().parents)):
            continue
        relative = path.relative_to(root)
        if any(needle in _squash(str(relative)) for needle in needles):
            hits.append((relative, "path"))
        try:
            text = _squash(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, OSError):
            unscanned.append(relative)
            continue
        if any(needle in text for needle in needles):
            hits.append((relative, "content"))
    return hits, unscanned


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    parser.add_argument("--map", type=Path, default=Path("private/name-map.json"))
    parser.add_argument("--skip", type=Path, action="append", default=[])
    parser.add_argument(
        "--allow",
        action="append",
        default=[],
        help="a name that may appear (e.g. the repo owner's handle); repeatable",
    )
    args = parser.parse_args(argv)
    allowed = {_squash(name) for name in args.allow}
    needles = [needle for needle in load_needles(args.map) if needle not in allowed]
    hits, unscanned = scan(args.root, needles, {args.map.parent, *args.skip})
    for relative, kind in hits:
        print(f"NAME in {kind}: {relative}")
    for relative in unscanned:
        print(f"unscanned (not text): {relative}")
    print(f"{len(needles)} names · {len(hits)} hits · {len(unscanned)} unscanned")
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
