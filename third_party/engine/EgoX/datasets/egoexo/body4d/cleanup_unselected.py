#!/usr/bin/env python3
"""Preview or delete reviewed, unselected Body4D camera folders (standard library only)."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys

HERE = Path(__file__).resolve().parent
BODY_SCHEMA = "egoexo_body4d_left_eye_v1"
SELECTION_SCHEMAS = {
    "egoexo_pi3x_selected_exo_clip_alignment_v1",
    "egoexo_moge3_pi3x_essential_depth_v4",
}


def read_json(path):
    with path.open() as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def contained(root, relative):
    """Reject traversal and symlinks before opening or deleting any data."""
    relative = Path(relative)
    if relative.is_absolute() or not relative.parts or any(p in (".", "..") for p in relative.parts):
        raise ValueError(f"Unsafe relative path: {relative}")
    path = root
    for part in relative.parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"Symlink is not a cleanup target/input: {path}")
    return path


def candidate_groups(path, body_root, clips):
    groups = defaultdict(lambda: defaultdict(set))
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        relative = Path(line.strip()).expanduser()
        if relative.is_absolute():
            try:
                relative = relative.relative_to(body_root)
            except ValueError as error:
                raise ValueError(f"Candidate line {number} is outside body-root: {relative}") from error
        parts = relative.parts
        if (len(parts) != 4 or any(p.startswith(".") for p in parts)
                or not re.fullmatch(r"\d+_\d+", parts[1])
                or not re.fullmatch(r"ego_[\w-]+", parts[2])
                or not re.fullmatch(r"from_exo_[\w-]+", parts[3])):
            raise ValueError(f"Invalid candidate line {number}: {relative}")
        key = "/".join(parts[:2])
        if not clips or key in clips:
            groups[key][parts[2]].add(relative)
    return groups


@contextmanager
def lock(path, shared=False):
    """Use the same stable lock files as Body4D and the depth runners."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Symlink lock: {path}")
    with path.open("a+") as handle:
        fcntl.flock(handle, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        yield


def selections(roots, key):
    records = []
    for root in roots:
        path = contained(root, f"{key}/metadata.json")
        if not path.exists():
            continue
        meta = read_json(path)
        if meta.get("complete") is not True:
            continue
        if meta.get("schema") not in SELECTION_SCHEMAS or meta.get("clip") != key:
            raise ValueError(f"Unrecognized selection metadata: {path}")
        if not isinstance(meta.get("ego_selections"), dict):
            raise ValueError(f"Invalid camera selections: {path}")
        records.append(meta["ego_selections"])
    return records


def winner_for(records, ego):
    winners = {record[ego]["winner"] for record in records if ego in record}
    if len(winners) != 1:
        raise ValueError(f"Missing or disagreeing saved camera selection for {ego}: {sorted(winners)}")
    winner = winners.pop()
    if not isinstance(winner, str) or not re.fullmatch(r"exo_[\w-]+", winner):
        raise ValueError(f"Invalid selected camera: {winner!r}")
    return winner


def raise_walk_error(error):
    raise error


def verify_pair(pair, key, ego, exo):
    """Check both manifests, every saved file identity, and unlisted files."""
    expected = {}
    for phase in ("inference", "render"):
        manifest = contained(pair, f"{phase}/manifest.json")
        meta = read_json(manifest)
        identity = dict(schema=BODY_SCHEMA, complete=True, clip=key, ego=ego, exo=exo, phase=phase)
        if any(meta.get(k) != v for k, v in identity.items()) or not meta.get("signature"):
            raise ValueError(f"Incomplete or unrelated body manifest: {manifest}")
        outputs = meta["outputs"]
        if not isinstance(outputs, dict):
            raise ValueError(f"Invalid output inventory: {manifest}")
        required = ({"human.npz", "masks.npz", "person.json", "camera_inputs.npz"}
                    if phase == "inference" else
                    {"render.json", "exo_fisheye/exo_body.mp4", "exo_fisheye/exo_overlay.mp4"})
        if phase == "inference" and "body_skipped.json" in outputs:
            skipped = read_json(contained(pair, "inference/body_skipped.json"))
            if (skipped.get("body_inference") != "skipped"
                    or skipped.get("skip_reason") not in {"ambiguous_people", "anchor_track_disagreement", "no_valid_camera_anchors"}
                    or (pair / "inference/human.npz").exists()):
                raise ValueError(f"Invalid skipped-body record: {pair}")
            required = (required - {"human.npz"}) | {"body_skipped.json"}
        if not required <= outputs.keys():
            raise ValueError(f"Required outputs missing from manifest: {manifest}")
        expected[f"{phase}/manifest.json"] = None
        for name, saved in outputs.items():
            contained(pair / phase, name)
            if name == "manifest.json":
                raise ValueError(f"Manifest lists itself: {manifest}")
            expected[f"{phase}/{name}"] = saved

    actual = set()
    size = 0
    for directory, subdirs, files in os.walk(pair, followlinks=False, onerror=raise_walk_error):
        for name in subdirs:
            if (Path(directory) / name).is_symlink():
                raise ValueError(f"Symlink directory inside {pair}")
        for name in files:
            path = Path(directory) / name
            relative = str(path.relative_to(pair))
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or relative not in expected:
                raise ValueError(f"Unlisted file or non-regular file: {path}")
            saved = expected[relative]
            if saved is not None and saved != dict(size=info.st_size, mtime_ns=info.st_mtime_ns):
                raise ValueError(f"File identity changed: {path}")
            actual.add(relative)
            size += info.st_size
    if actual != expected.keys():
        raise ValueError(f"Missing saved files in {pair}: {sorted(expected.keys() - actual)}")
    return size


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, help="Reviewed list, one absolute or body-root-relative folder per line")
    parser.add_argument("--body-root", type=Path, default=HERE / "results")
    parser.add_argument("--selection-roots", nargs="+", type=Path, default=[
        HERE.parent / "exo_depth_alignment/results", HERE.parent / "moge_relocalization/results_moge2"])
    parser.add_argument("--clips", nargs="+", help="Optional TAKE/START_END subset of the reviewed list")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--delete", action="store_true", help="Permanently remove verified unselected candidate folders")
    mode.add_argument("--dry-run", action="store_true", help="Preview only (the default)")
    parser.add_argument("--quiet", action="store_true", help="Print only skipped folders and the final summary")
    args = parser.parse_args(argv)
    args.body_root = args.body_root.expanduser().resolve()
    args.selection_roots = [p.expanduser().resolve() for p in args.selection_roots]
    if not args.body_root.is_dir():
        parser.error(f"Body root does not exist: {args.body_root}")
    if any(args.body_root.is_relative_to(root) or root.is_relative_to(args.body_root) for root in args.selection_roots):
        parser.error("Body and selection roots must be separate")
    try:
        groups = candidate_groups(args.candidates.expanduser(), args.body_root, args.clips)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    counts = Counter(eligible=0, deleted=0, skipped=0, already_missing=0, bytes=0)
    print("DELETE mode" if args.delete else "PREVIEW only; use --delete to remove folders", flush=True)

    def skip(paths, error):
        for relative in paths:
            counts["skipped"] += 1
            print(f"SKIP {relative}: {error}", file=sys.stderr, flush=True)

    for key, egos in sorted(groups.items()):
        pending = {path for paths in egos.values() for path in paths}
        try:
            with ExitStack() as stack:
                if args.delete:
                    # Validate directory ancestry before creating/acquiring locks.
                    contained(args.body_root, key)
                    body_lock = contained(args.body_root, f".clip_locks/{key}.lock")
                    stack.enter_context(lock(body_lock))
                    take, clip = key.split("/")
                    for root in sorted(set(args.selection_roots)):
                        if contained(root, take).is_dir():
                            stack.enter_context(lock(contained(root, f"{take}/.{clip}.lock"), shared=True))
                records = selections(args.selection_roots, key)
                for ego, paths in sorted(egos.items()):
                    try:
                        winner = winner_for(records, ego)
                        keep = contained(args.body_root, f"{key}/{ego}/from_{winner}")
                        verify_pair(keep, key, ego, winner)
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        skip(paths, error)
                        pending.difference_update(paths)
                        continue
                    for relative in sorted(paths):
                        try:
                            pair = contained(args.body_root, relative)
                            if pair == keep:
                                raise ValueError("This is the selected camera; it must be kept")
                            if not pair.exists():
                                counts["already_missing"] += 1
                                continue
                            size = verify_pair(pair, key, ego, pair.name.removeprefix("from_"))
                            if args.delete:
                                shutil.rmtree(pair)
                                counts["deleted"] += 1
                            counts["eligible"] += 1
                            counts["bytes"] += size
                            if not args.quiet:
                                action = "DELETED" if args.delete else "WOULD DELETE"
                                print(f"{action} {relative} ({size / 1e6:.2f} MB); keep from_{winner}", flush=True)
                        except (OSError, ValueError, KeyError, TypeError) as error:
                            skip([relative], error)
                        finally:
                            pending.discard(relative)
        except (OSError, ValueError, KeyError, TypeError) as error:
            skip(sorted(pending), error)
    print(json.dumps(dict(mode="delete" if args.delete else "preview", **counts), indent=2))
    return int(counts["skipped"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
