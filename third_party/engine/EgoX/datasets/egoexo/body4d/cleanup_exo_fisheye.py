#!/usr/bin/env python3
"""Preview or delete camera archives, coverage, and JPG previews in four Body4D render views."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import stat
import sys


HERE = Path(__file__).resolve().parent
TARGET_FILES_BY_VIEW = {
    "exo_fisheye": ("cameras.npz", "coverage.npz", "exo_body_000000.jpg", "exo_overlay_000000.jpg"),
    "fisheye": ("cameras.npz", "coverage.npz", "body_000000.jpg", "ego_overlay_000000.jpg"),
    "pinhole_crop": ("cameras.npz", "coverage.npz", "body_000000.jpg", "ego_overlay_000000.jpg"),
    "pinhole_full": ("cameras.npz", "coverage.npz", "body_000000.jpg", "ego_overlay_000000.jpg"),
}
TARGET_FILES = tuple(dict.fromkeys(name for names in TARGET_FILES_BY_VIEW.values() for name in names))


def candidates(root, onerror):
    """Visit render outputs without following directory symlinks."""
    for directory, subdirs, files in os.walk(root, followlinks=False, onerror=onerror):
        folder = Path(directory)
        # Inference and hidden staging folders are unrelated.
        subdirs[:] = [name for name in subdirs if not name.startswith(".") and name != "inference"]
        if folder.name == "render":
            subdirs[:] = [name for name in subdirs if name in TARGET_FILES_BY_VIEW]
        if folder.name not in TARGET_FILES_BY_VIEW or folder.parent.name != "render":
            continue
        subdirs[:] = []
        for name in TARGET_FILES_BY_VIEW[folder.name]:
            if name in files:
                yield folder / name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Deletion leaves render manifests unchanged. Existing resume checks will "
        "consider those renders incomplete; rerendering recreates the removed files."
    ))
    parser.add_argument("--root", type=Path, default=HERE / "results",
                        help="Results directory or a clip subtree (default: sibling results directory)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--delete", action="store_true", help="Permanently delete matching regular files")
    mode.add_argument("--dry-run", action="store_true", help="Preview only (the default)")
    parser.add_argument("--quiet", action="store_true", help="Suppress individual paths; keep the summary")
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Directory does not exist: {root}")

    counts = Counter({name: 0 for name in TARGET_FILES})
    view_counts = Counter({name: 0 for name in TARGET_FILES_BY_VIEW})
    matched_bytes = deleted = errors = 0
    print(f"{'DELETE' if args.delete else 'PREVIEW'}: {root}", flush=True)

    def report_error(error):
        nonlocal errors
        errors += 1
        print(f"ERROR: {error}", file=sys.stderr, flush=True)

    for path in candidates(root, report_error):
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            if args.delete:
                path.unlink()
                deleted += 1
            counts[path.name] += 1
            view_counts[path.parent.name] += 1
            matched_bytes += info.st_size
            if not args.quiet:
                print(f"{'DELETED' if args.delete else 'WOULD DELETE'} {path}", flush=True)
        except FileNotFoundError:
            # A concurrent cleanup may already have removed this file.
            continue
        except OSError as error:
            report_error(error)

    print(json.dumps(dict(
        mode="delete" if args.delete else "preview",
        files=sum(counts.values()),
        files_by_name=dict(counts),
        files_by_view=dict(view_counts),
        logical_bytes=matched_bytes,
        deleted_files=deleted,
        errors=errors,
    ), indent=2), flush=True)
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
