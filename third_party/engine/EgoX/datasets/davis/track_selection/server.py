"""Choose one rendered DAVIS person per example, with durable local selections."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
from http.server import ThreadingHTTPServer
import io
import itertools
import json
import mimetypes
import os
from pathlib import Path
import sys
import tempfile
import threading
from urllib.parse import parse_qs, unquote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from EgoX.datasets.davis.ego_projection.review.server import (
    Catalog, Conflict, DEFAULT_RESULTS, Handler as MediaHandler,
)
from EgoX.datasets.davis.track_selection.h3_ranges import RangeCatalog, RangeStore, DEFAULT_ROOT as H3_ROOT

APP = Path(__file__).resolve().parent
DATA = APP.parent
H3_OUTPUT = H3_ROOT.parent / (H3_ROOT.name + "_h3_selected")
STATUSES = ("unreviewed", "selected", "skipped")


class ClipCatalog(Catalog):
    def __init__(self, root=DEFAULT_RESULTS, dataset_root=DATA):
        super().__init__(root)
        self.dataset_root = Path(dataset_root).resolve()
        self.clips = {}
        self.extra_media = {}
        colors = ("#1fa6f2", "#ff731f", "#8cd940")
        for item in self.items.values():
            clip = self.clips.setdefault(item["clip"], dict(clip=item["clip"], tracks=[], signature=item["signature"]))
            body_root = self.dataset_root / "body4d/results" / item["clip"]
            meta = body_root / "complete.json"
            ids = json.loads(meta.read_text())["track_ids"] if meta.is_file() else []
            item["color"] = colors[ids.index(item["track_id"]) % len(colors)] if item["track_id"] in ids else "#b8c2cc"
            detail = self.detail(item["id"])
            longest = lambda values: max((len(list(group)) for valid, group in itertools.groupby(values) if valid), default=0)
            item["longest_valid_run"] = longest(detail["valid"])
            item["longest_nonempty_run"] = longest(v and c > 0 for v, c in zip(detail["valid"], detail["coverage"]))
            clip["tracks"].append(item)
            self.extra_media[item["id"]] = {
                "bodies": body_root / "overlay.mp4", "body_poster": body_root / "overlay.jpg",
                "source": Path(item["source"]),
            }
        for clip in self.clips.values():
            clip["tracks"].sort(key=lambda item: item["track_id"])

    def clip(self, key):
        if not isinstance(key, str) or key not in self.clips:
            raise FileNotFoundError("Unknown example")
        return self.clips[key]


class SelectionStore:
    """One record per clip; an atomic update replaces the previous person choice."""
    def __init__(self, path, catalog):
        self.path, self.catalog = Path(path).resolve(), catalog
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        with self.locked():
            if not self.path.exists():
                self.write(dict(schema="davis_one_track_per_example_v1", results_root=str(catalog.root), selections={}))
            self.read()

    @contextmanager
    def locked(self):
        with self.lock, self.path.with_suffix(self.path.suffix + ".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def read(self):
        data = json.loads(self.path.read_text())
        if (data.get("schema") != "davis_one_track_per_example_v1" or data.get("results_root") != str(self.catalog.root)
                or not isinstance(data.get("selections"), dict)):
            raise ValueError("Selection file belongs to a different render set or has an invalid format")
        return data

    def write(self, data):
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, prefix=".selections-", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(data, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
                os.replace(temporary, self.path)
            finally:
                temporary.unlink(missing_ok=True)

    def selection(self, key, data):
        clip = self.catalog.clip(key)
        saved = data["selections"].get(key, {})
        revision = saved.get("revision", 0)
        stale = bool(saved and saved.get("render_signature") != clip["signature"])
        if not saved or stale:
            return dict(status="unreviewed", track_id=None, note="", revision=revision, updated_at=None, stale=stale)
        return dict((k, saved[k]) for k in ("status", "track_id", "note", "revision", "updated_at")) | {"stale": False}

    def snapshot(self):
        data = self.read()
        clips = [dict(clip, **self.selection(key, data)) for key, clip in self.catalog.clips.items()]
        return dict(clips=clips, counts={status: sum(c["status"] == status for c in clips) for status in STATUSES},
                    total_tracks=len(self.catalog.items), selections_file=str(self.path), results_root=str(self.catalog.root))

    def save(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        key, status, tid, note, revision = (payload.get(k) for k in ("id", "status", "track_id", "note", "revision"))
        clip = self.catalog.clip(key)
        if status not in STATUSES or not isinstance(note, str) or len(note) > 4000:
            raise ValueError("Invalid decision or note (maximum 4000 characters)")
        if type(revision) is not int or revision < 0:
            raise ValueError("Missing selection revision")
        if status == "selected":
            if type(tid) is not int or tid not in {item["track_id"] for item in clip["tracks"]}:
                raise ValueError("Choose a rendered person from this example")
        elif tid is not None:
            raise ValueError("Skipped and unreviewed examples cannot have a selected person")
        with self.locked():
            data = self.read()
            if revision != self.selection(key, data)["revision"]:
                raise Conflict("This example changed in another tab. Refresh selections before trying again.")
            data["selections"][key] = dict(status=status, track_id=tid, note=note, revision=revision + 1,
                updated_at=datetime.now(timezone.utc).isoformat(), render_signature=clip["signature"])
            self.write(data)
            return self.selection(key, data)

    def export(self, scope="selected"):
        rows = []
        for clip in self.snapshot()["clips"]:
            if scope == "selected" and clip["status"] != "selected":
                continue
            row = {k: clip[k] for k in ("clip", "status", "track_id", "note", "updated_at")}
            row.update(ego_video=None, comparison_video=None, cameras=None, coverage=None, source_video=None,
                       body=None, body_cameras=None, ego_cameras=None, render_signature=clip["signature"])
            if clip["status"] == "selected":
                item = next(i for i in clip["tracks"] if i["track_id"] == clip["track_id"])
                folder = Path(item["directory"])
                for field, file in (("ego_video", "ego_prior.mp4"), ("comparison_video", "comparison.mp4"),
                                    ("cameras", "cameras.npz"), ("coverage", "coverage.npz")):
                    row[field] = str(folder / file)
                row["source_video"] = item["source"]
                for field, relative in (("body", "body4d/results/{clip}/body.npz"),
                    ("body_cameras", "body4d/results/{clip}/camera.npz"), ("ego_cameras", "ego_camera/results/{clip}/ego_cameras.npz")):
                    path = self.catalog.dataset_root / relative.format(clip=clip["clip"])
                    row[field] = str(path) if path.is_file() else None
            rows.append(row)
        return dict(schema="davis_selected_tracks_v1", results_root=str(self.catalog.root), tracks=rows)


class Handler(MediaHandler):
    # The inherited POST /api/review validates JSON, origin, size and write conflicts.
    def get_route(self):
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css"),
                  "/h3": ("h3.html", "text/html"), "/h3/": ("h3.html", "text/html"),
                  "/h3.js": ("h3.js", "text/javascript"), "/h3.css": ("h3.css", "text/css")}
        if url.path in assets:
            name, mime = assets[url.path]
            self.reply(200, (APP / "static" / name).read_bytes(), mime + "; charset=utf-8")
        elif url.path == "/h3-results":
            self.reply(302, "", "text/plain", {"Location": "/h3-results/"})
        elif url.path.startswith("/h3-results/"):
            root = H3_OUTPUT.resolve()
            relative = unquote(url.path[len("/h3-results/"):]) or "index.html"
            path = (root / relative).resolve()
            if (not path.is_relative_to(root) or any(part.startswith(".") for part in Path(relative).parts)
                    or path.suffix not in (".html", ".mp4", ".npz", ".json", ".csv", ".jpg") or not path.is_file()):
                raise FileNotFoundError("Generated output is unavailable")
            self.serve_file(path, mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        elif url.path.startswith("/api/h3/"):
            if self.server.range_store is None:
                raise FileNotFoundError("Stabilized H3 inputs are unavailable")
            if url.path == "/api/h3/catalog":
                self.reply(200, self.server.range_store.snapshot())
            elif url.path == "/api/h3/media":
                path = self.server.range_catalog.media(q.get("id"), q.get("kind"))
                self.serve_file(path, "image/jpeg" if q.get("kind") == "preview" else "video/mp4")
            elif url.path == "/api/h3/export":
                self.export_ranges(q)
            else:
                raise FileNotFoundError("Unknown H3 endpoint")
        elif url.path == "/api/media" and q.get("kind") in ("bodies", "body_poster", "source"):
            item = self.server.catalog.item(q.get("id"))
            path = self.server.catalog.extra_media[item["id"]][q["kind"]]
            if not path.is_file():
                raise FileNotFoundError("This preview is unavailable")
            self.serve_file(path, "image/jpeg" if q["kind"] == "body_poster" else "video/mp4")
        else:
            super().get_route()

    def do_POST(self):
        if urlsplit(self.path).path != "/api/h3/range":
            return super().do_POST()
        if self.server.range_store is None:
            self.reply(404, dict(error="Stabilized H3 inputs are unavailable")); return
        origin = self.headers.get("Origin")
        if ((origin and urlsplit(origin).netloc != self.headers.get("Host"))
                or self.headers.get("Sec-Fetch-Site") == "cross-site"):
            self.reply(403, dict(error="Cross-origin writes are not allowed")); return
        if self.headers.get_content_type() != "application/json":
            self.reply(415, dict(error="Expected JSON")); return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                self.reply(413, dict(error="Range request is too large or empty")); return
            payload = json.loads(self.rfile.read(length))
            self.reply(200, dict(selection=self.server.range_store.save(payload)))
        except Conflict as e:
            self.reply(409, dict(error=str(e)))
        except FileNotFoundError as e:
            self.reply(404, dict(error=str(e)))
        except (ValueError, TypeError, UnicodeDecodeError) as e:
            self.reply(400, dict(error=str(e)))
        except OSError:
            self.reply(503, dict(error="Your range was not saved. Check disk access and retry."))
            raise

    def export_ranges(self, q):
        fmt = q.get("format", "json")
        if fmt not in ("json", "csv"):
            raise ValueError("Unknown export format")
        body = self.server.range_store.export()
        if fmt == "csv":
            output = io.StringIO(newline="")
            fields = ["clip", "track_id", "start_frame", "end_frame_exclusive", "num_frames", "source_num_frames",
                      "fps", "start_seconds", "end_seconds", "duration_seconds", "directory", "source_video",
                      "body_video", "lattice_video", "reprojected_video", "comparison_video", "scene_cameras",
                      "body_cameras", "coverage", "render_signature", "updated_at"]
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader(); writer.writerows(body["tracks"])
            body = output.getvalue()
        self.reply(200, body, "text/csv; charset=utf-8" if fmt == "csv" else "application/json; charset=utf-8",
                   {"Content-Disposition": f'attachment; filename="davis_h3_frame_ranges.{fmt}"'})

    def export(self, q):
        fmt, scope = q.get("format", "json"), q.get("scope", "selected")
        if fmt not in ("json", "csv") or scope not in ("selected", "all"):
            raise ValueError("Unknown export format or scope")
        body = self.server.store.export(scope)
        if fmt == "csv":
            output = io.StringIO(newline="")
            fields = ["clip", "status", "track_id", "note", "updated_at", "ego_video", "comparison_video", "cameras",
                      "coverage", "source_video", "body", "body_cameras", "ego_cameras", "render_signature"]
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for record in body["tracks"]:
                row = dict(record)
                if row["note"].lstrip().startswith(("=", "+", "-", "@")):
                    row["note"] = "'" + row["note"]
                writer.writerow(row)
            body = output.getvalue()
        self.reply(200, body, "text/csv; charset=utf-8" if fmt == "csv" else "application/json; charset=utf-8",
                   {"Content-Disposition": f'attachment; filename="davis_{scope}_tracks.{fmt}"'})


class SelectionServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, catalog, store, range_catalog=None, range_store=None):
        self.catalog, self.store = catalog, store
        self.range_catalog, self.range_store = range_catalog, range_store
        super().__init__(address, Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--selections-file", type=Path)
    parser.add_argument("--h3-results-root", type=Path, default=H3_ROOT)
    parser.add_argument("--h3-selections-file", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8083)
    args = parser.parse_args()
    catalog = ClipCatalog(args.results_root, args.dataset_root)
    store = SelectionStore(args.selections_file or APP / "selections" / catalog.root.name / "selections.json", catalog)
    ranges = RangeCatalog(args.h3_results_root) if (args.h3_results_root / "outputs.json").is_file() else None
    range_store = RangeStore(args.h3_selections_file or APP / "selections" / args.h3_results_root.name / "h3_ranges.json", ranges) if ranges else None
    server = SelectionServer((args.host, args.port), catalog, store, ranges, range_store)
    print(f"DAVIS person selector: http://{server.server_address[0]}:{server.server_address[1]}", flush=True)
    print(f"{len(catalog.clips)} examples / {len(catalog.items)} tracks | selections: {store.path}", flush=True)
    if ranges:
        print(f"H3 ranges: /h3 | {len(ranges.items)} examples | selections: {range_store.path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
