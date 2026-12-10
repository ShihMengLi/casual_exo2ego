#!/usr/bin/env python3
"""Remove first-frame preview images; default to a read-only dry run.

This applies to every clip, regardless of its body-rendering status. Reports
and videos are preserved. Existing galleries and renderer resume checks still
reference these previews, so cleaned outputs may be considered incomplete.
"""

import argparse
from collections import Counter
import os
from pathlib import Path
import sys


FILENAMES = (
    "body_000000.jpg",
    "body_mask_000000.png",
    "overlay_000000.jpg",
)
DEFAULT_ROOT = Path(__file__).resolve().parent / "results_quad_wireframe"


def matching_files(root, on_error):
    """Visit regular files only, without following symbolic links."""
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(entry.path)
                        elif entry.name in FILENAMES and entry.is_file(follow_symlinks=False):
                            yield Path(entry.path)
                    except OSError as error:
                        on_error(error)
        except OSError as error:
            on_error(error)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT,
        help="Directory to search recursively (default: adjacent results_quad_wireframe).",
    )
    parser.add_argument(
        "--delete", action="store_true",
        help="Permanently delete matching files. Without this flag, only count them.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print every matching path.")
    args = parser.parse_args(argv)
    root = args.root.expanduser().absolute()
    if root.is_symlink() or not root.is_dir():
        parser.error(f"Root must be an existing directory, not a symbolic link: {root}")

    matched = Counter()
    deleted = Counter()
    errors = 0

    def on_error(error):
        nonlocal errors
        errors += 1
        print(f"ERROR: {error}", file=sys.stderr, flush=True)

    mode = "DELETE" if args.delete else "DRY RUN"
    print(f"{mode}: {root}", flush=True)
    for path in matching_files(root, on_error):
        matched[path.name] += 1
        if args.delete:
            try:
                path.unlink()
                deleted[path.name] += 1
            except OSError as error:
                on_error(error)
                continue
        if args.verbose:
            action = "Deleted" if args.delete else "Would delete"
            print(f"{action}: {path}", flush=True)

    for name in FILENAMES:
        if args.delete:
            print(f"{name}: {deleted[name]:,} deleted / {matched[name]:,} matched")
        else:
            print(f"{name}: {matched[name]:,} would be deleted")
    if args.delete:
        print(f"Total deleted: {sum(deleted.values()):,}")
    else:
        print(f"Total matching files: {sum(matched.values()):,}. Use --delete to remove them.")
    if errors:
        print(f"Completed with {errors:,} error(s); results may be incomplete.", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
