"""Stable clip ownership and terminal progress for independent worker processes."""

from contextlib import contextmanager, nullcontext
import hashlib
import logging
import os

from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm


PARTITION = "sha256(sequence/clip) first 8 bytes, big endian, modulo num_workers"


def validate_worker(worker_id, num_workers):
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 1:
        raise ValueError("--num-workers must be a positive integer")
    if isinstance(worker_id, bool) or not isinstance(worker_id, int) or not 0 <= worker_id < num_workers:
        raise ValueError("--worker-id must satisfy 0 <= worker-id < num-workers")


def owner(clip, num_workers):
    # Do not hash the Python object (randomized between processes) or use sorted
    # list positions (which shift when another sequence finishes exporting).
    key = f"{clip.parent.name}/{clip.name}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % num_workers


def progress(items, description, unit, enabled=True):
    return tqdm(items, desc=description, unit=unit, disable=not enabled,
                dynamic_ncols=True, mininterval=1, maxinterval=5, miniters=1)


def directories(parent):
    with os.scandir(parent) as entries:
        return sorted(parent / e.name for e in entries if not e.name.startswith(".") and e.is_dir())


def candidates(source, enabled=True, label="Discovery"):
    """Enumerate at most two directory levels without opening every metadata file."""
    if (source / "metadata.json").is_file() and (source / "human_pose.npz").is_file():
        return [source]
    children = directories(source)
    found = list(children)
    for child in progress(children, f"{label}: directories", "dir", enabled):
        try:
            found.extend(directories(child))
        except FileNotFoundError:
            # An exporter may remove an unfinished directory while we enumerate.
            continue
    return sorted(set(found))


@contextmanager
def clip_progress(clips, description, enabled, logger):
    """Show overall clip progress and a separate current-clip frame bar."""
    with progress(clips, description, "clip", enabled) as bar:
        bar.bar_format = ("{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} clips "
                          "[elapsed {elapsed}, ETA {remaining}, {rate_fmt}]{postfix}")
        frames = None
        current_clip = None

        class BatchStatus(logging.Filter):
            def filter(self, record):
                nonlocal frames, current_clip
                if enabled and record.msg == "%s: scored %d/%d valid frames":
                    clip, completed, total = record.args
                    if frames is None or current_clip != clip:
                        if frames is not None:
                            frames.close()
                        frames = tqdm(total=total, desc=clip, unit="frame", position=1,
                                      leave=False, dynamic_ncols=True, mininterval=0.25,
                                      bar_format="{desc}: {percentage:3.0f}%|{bar}| frames {n_fmt}/{total_fmt} "
                                                 "[elapsed {elapsed}, ETA {remaining}, {rate_fmt}]")
                        current_clip = clip
                    if not frames.update(completed - frames.n):
                        frames.refresh()
                    if completed >= total:
                        frames.close()
                        frames = None
                    return False
                return True

        status = BatchStatus()
        logger.addFilter(status)
        try:
            # Redirect the root console handler, which this logger propagates to.
            # Adding a second handler to the named logger would duplicate output.
            with logging_redirect_tqdm() if enabled else nullcontext():
                yield bar
        finally:
            logger.removeFilter(status)
            if frames is not None:
                frames.close()
