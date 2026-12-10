"""Manual, fixed-length H3 windows over the stabilized DAVIS renders."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import tempfile
import threading

import numpy as np

from EgoX.datasets.davis.ego_projection.review.server import Conflict

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "stabilized/results_light_40ms_fov100_640"
MEDIA = {"body": "body4d.mp4", "lattice": "lattice.mp4", "projection": "ego_prior.mp4",
         "comparison": "comparison.mp4", "preview": "preview.jpg"}


def target_length(length):
    if type(length) is not int or length < 5:
        raise ValueError("H3 windows require at least five source frames")
    return min(107, 5 + 17 * ((length - 5) // 17))


class RangeCatalog:
    def __init__(self, root=DEFAULT_ROOT):
        self.root = Path(root).resolve()
        self.items = {}
        manifest = json.loads((self.root / "outputs.json").read_text())
        for row in manifest["selected_tracks"]:
            clip, tid = row["clip"], row["track_id"]
            if not isinstance(clip, str) or Path(clip).name != clip or clip in (".", "..") or type(tid) is not int:
                raise ValueError("Invalid stabilized track")
            folder = (self.root / clip / f"track_{tid}").resolve()
            if not folder.is_relative_to(self.root) or clip in self.items:
                raise ValueError("Invalid or duplicate stabilized track")
            meta = json.loads((folder / "complete.json").read_text())
            n = meta["num_frames"]
            if n != row["num_frames"] or float(meta["fps"]) != float(row["fps"]):
                raise ValueError("Stabilized metadata and manifest disagree")
            with np.load(folder / "cameras.npz", allow_pickle=False) as camera:
                valid = camera["valid"].tolist()
            with np.load(folder / "coverage.npz", allow_pickle=False) as coverage:
                nonempty = (coverage["projection_coverage"] > 0).tolist()
            if len(valid) != n or len(nonempty) != n:
                raise ValueError("Stabilized validity timeline disagrees with video length")
            target = target_length(n)
            self.items[clip] = dict(clip=clip, track_id=tid, num_frames=n, target_frames=target,
                fps=float(meta["fps"]), max_start=n-target, signature=meta["signature"],
                directory=str(folder), source_video=row["source_video"], valid=valid,
                nonempty=nonempty, default_start=n-target if clip == "giant-slalom" else 0)

    def item(self, key):
        if not isinstance(key, str) or key not in self.items:
            raise FileNotFoundError("Unknown stabilized example")
        return self.items[key]

    def media(self, key, kind):
        item = self.item(key)
        if kind == "source":
            path = Path(item["source_video"])
        elif kind in MEDIA:
            path = (Path(item["directory"]) / MEDIA[kind]).resolve()
            if not path.is_relative_to(self.root):
                raise FileNotFoundError("Media is outside the stabilized results")
        else:
            raise FileNotFoundError("Unknown media type")
        if not path.is_file():
            raise FileNotFoundError("This preview is unavailable")
        return path


class RangeStore:
    def __init__(self, path, catalog):
        self.path, self.catalog = Path(path).resolve(), catalog
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        with self.locked():
            if not self.path.exists():
                self.write(dict(schema="davis_h3_frame_ranges_v1", results_root=str(catalog.root), selections={}))
            self.read()

    @contextmanager
    def locked(self):
        with self.lock, self.path.with_suffix(self.path.suffix + ".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def read(self):
        data = json.loads(self.path.read_text())
        if (data.get("schema") != "davis_h3_frame_ranges_v1" or data.get("results_root") != str(self.catalog.root)
                or not isinstance(data.get("selections"), dict)):
            raise ValueError("Frame selections belong to a different render set or have an invalid format")
        return data

    def write(self, data):
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, prefix=".h3-ranges-", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(data, handle, indent=2, ensure_ascii=False)
                handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
                os.replace(temporary, self.path)
            finally:
                temporary.unlink(missing_ok=True)

    def selection(self, key, data):
        item = self.catalog.item(key)
        saved = data["selections"].get(key, {})
        stale = bool(saved and saved.get("render_signature") != item["signature"])
        active = saved.get("status") == "selected" and not stale
        start = saved["start_frame"] if active else item["default_start"]
        if active and (type(start) is not int or not 0 <= start <= item["max_start"]
                       or saved.get("num_frames") != item["target_frames"]):
            raise ValueError("Saved range does not match the stabilized timeline")
        return dict(status="selected" if active else "unreviewed", start_frame=start,
            end_frame_exclusive=start+item["target_frames"], revision=saved.get("revision", 0),
            updated_at=saved.get("updated_at"), stale=stale)

    def snapshot(self):
        data = self.read()
        items = [dict(item, **self.selection(key, data)) for key, item in self.catalog.items.items()]
        return dict(clips=items, results_root=str(self.catalog.root), selections_file=str(self.path),
            saved=sum(c["status"] == "selected" for c in items), total=len(items))

    def save(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        key, start, revision = (payload.get(k) for k in ("id", "start_frame", "revision"))
        item = self.catalog.item(key)
        status = payload.get("status", "selected")
        if status not in ("selected", "unreviewed"):
            raise ValueError("Invalid range status")
        if type(revision) is not int or revision < 0:
            raise ValueError("Missing range revision")
        if type(start) is not int or not 0 <= start <= item["max_start"]:
            raise ValueError(f"Start frame must be an integer between 0 and {item['max_start']}")
        if type(payload.get("num_frames")) is not int or payload["num_frames"] != item["target_frames"]:
            raise ValueError(f"This example requires exactly {item['target_frames']} frames")
        with self.locked():
            data = self.read()
            if revision != self.selection(key, data)["revision"]:
                raise Conflict("This range changed in another tab. Refresh before saving again.")
            data["selections"][key] = dict(status=status, start_frame=start,
                end_frame_exclusive=start+item["target_frames"], num_frames=item["target_frames"],
                track_id=item["track_id"], fps=item["fps"], revision=revision+1,
                render_signature=item["signature"], updated_at=datetime.now(timezone.utc).isoformat())
            self.write(data)
            return self.selection(key, data)

    def export(self):
        rows = []
        for item in self.snapshot()["clips"]:
            if item["status"] != "selected":
                continue
            row = {k: item[k] for k in ("clip", "track_id", "start_frame", "end_frame_exclusive", "fps", "updated_at")}
            row.update(num_frames=item["target_frames"], source_num_frames=item["num_frames"],
                       start_seconds=item["start_frame"]/item["fps"],
                       end_seconds=item["end_frame_exclusive"]/item["fps"],
                       duration_seconds=item["target_frames"]/item["fps"],
                       render_signature=item["signature"], directory=item["directory"], source_video=item["source_video"])
            for key, filename in (("body_video", "body4d.mp4"), ("lattice_video", "lattice.mp4"),
                ("reprojected_video", "ego_prior.mp4"), ("comparison_video", "comparison.mp4"),
                ("scene_cameras", "cameras.npz"), ("body_cameras", "body_cameras.npz"), ("coverage", "coverage.npz")):
                row[key] = str(Path(item["directory"]) / filename)
            rows.append(row)
        return dict(schema="davis_h3_selected_ranges_v1", results_root=str(self.catalog.root),
            frame_indexing="zero-based; start inclusive, end exclusive", policy="contiguous; original FPS; 17*n+5; at most 107",
            tracks=rows)
