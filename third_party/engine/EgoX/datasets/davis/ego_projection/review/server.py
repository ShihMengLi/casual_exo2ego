"""Local DAVIS ego-track selection, with durable reviews and seekable videos."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from urllib.parse import parse_qs, urlsplit

import numpy as np

APP = Path(__file__).resolve().parent
DEFAULT_RESULTS = APP.parent / "results_fov100_640"
STATUSES = ("unreviewed", "keep", "reject")
MEDIA = {"ego": "ego_prior.mp4", "comparison": "comparison.mp4", "preview": "preview.jpg"}


class Conflict(Exception):
    pass


class Catalog:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.items = {}
        for path in sorted(self.root.glob("*/complete.json")):
            meta = json.loads(path.read_text())
            for track in meta["tracks"]:
                folder = path.parent / f"track_{int(track['track_id'])}"
                if not all((folder / f).is_file() for f in (*MEDIA.values(), "cameras.npz", "coverage.npz")):
                    raise ValueError(f"Incomplete rendered track: {folder}")
                if not folder.resolve().is_relative_to(self.root):
                    raise ValueError("Track is outside the results directory")
                with np.load(folder / "cameras.npz", allow_pickle=False) as z:
                    h, w = map(int, z["ego_image_hw"])
                    k = z["ego_intrinsics"]
                    fov = np.degrees(2*np.arctan(np.array([w, h])/(2*np.array([k[0, 0], k[1, 1]]))))
                key = f"{path.parent.name}/{folder.name}"
                self.items[key] = dict(id=key, clip=path.parent.name, track_id=int(track["track_id"]),
                    num_frames=int(track["num_frames"]), usable_pose_frames=int(track["usable_pose_frames"]),
                    coverage=float(track["mean_coverage_on_usable_frames"]), fps=float(meta["fps"]),
                    image_hw=[h, w], fov_degrees=fov.tolist(), signature=meta["signature"],
                    directory=str(folder), source=meta["source"])
        if not self.items:
            raise ValueError(f"No completed renders in {self.root}")

    def item(self, key):
        if not isinstance(key, str) or key not in self.items:
            raise FileNotFoundError("Unknown person track")
        return self.items[key]

    def file(self, key, name):
        path = (Path(self.item(key)["directory"]) / name).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise FileNotFoundError("Media is unavailable")
        return path

    def detail(self, key):
        with np.load(self.file(key, "coverage.npz"), allow_pickle=False) as z:
            coverage = z["coverage_fraction"].tolist()
        with np.load(self.file(key, "cameras.npz"), allow_pickle=False) as z:
            valid, interpolated = z["valid"].tolist(), z["interpolated"].tolist()
            body_supported = z["body_supported"].tolist() if "body_supported" in z else [False]*len(valid)
            fallback_region = z["fallback_region"].tolist() if "fallback_region" in z else ["none"]*len(valid)
        return dict(coverage=coverage, valid=valid, interpolated=interpolated,
                    body_supported=body_supported, fallback_region=fallback_region)


class ReviewStore:
    """Atomic JSON writes, process locking, and per-track conflict detection."""
    def __init__(self, path, catalog):
        self.path, self.catalog = Path(path).resolve(), catalog
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        with self.locked():
            if not self.path.exists():
                self.write(dict(version=1, results_root=str(catalog.root), reviews={}))
            self.read()

    @contextmanager
    def locked(self):
        with self.lock, self.path.with_suffix(self.path.suffix + ".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def read(self):
        data = json.loads(self.path.read_text())
        if data.get("version") != 1 or data.get("results_root") != str(self.catalog.root) or not isinstance(data.get("reviews"), dict):
            raise ValueError("Review file belongs to a different render set or has an invalid format")
        return data

    def write(self, data):
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, prefix=".reviews-", delete=False) as f:
            tmp = Path(f.name)
            try:
                json.dump(data, f, indent=2, ensure_ascii=False)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
                os.replace(tmp, self.path)
            finally:
                tmp.unlink(missing_ok=True)

    def review(self, key, data):
        item = self.catalog.item(key)
        saved = data["reviews"].get(key, {})
        revision = saved.get("revision", 0)
        if saved.get("render_signature") != item["signature"]:
            return dict(status="unreviewed", note="", revision=revision, updated_at=None)
        return {k: saved[k] for k in ("status", "note", "revision", "updated_at")}

    def snapshot(self):
        data = self.read()  # Atomic replacement makes unlocked readers safe.
        items = [dict(item, **self.review(key, data)) for key, item in self.catalog.items.items()]
        counts = {s: sum(i["status"] == s for i in items) for s in STATUSES}
        return dict(items=items, counts=counts, clips=len({i["clip"] for i in items}),
                    results_root=str(self.catalog.root), reviews_file=str(self.path))

    def save(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        key, status, note, revision = (payload.get(k) for k in ("id", "status", "note", "revision"))
        item = self.catalog.item(key)
        if status not in STATUSES or not isinstance(note, str) or len(note) > 4000:
            raise ValueError("Choose Keep, Reject, or Unreviewed, with a note of at most 4000 characters")
        if type(revision) is not int or revision < 0:
            raise ValueError("Missing review revision")
        with self.locked():
            data = self.read()
            if revision != self.review(key, data)["revision"]:
                raise Conflict("This track was changed in another tab. Refresh reviews and try again.")
            data["reviews"][key] = dict(status=status, note=note, revision=revision+1,
                updated_at=datetime.now(timezone.utc).isoformat(), render_signature=item["signature"])
            self.write(data)
            return self.review(key, data)


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, catalog, store):
        self.catalog, self.store = catalog, store
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, mime="application/json; charset=utf-8", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False)
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        try:
            self.get_route()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except FileNotFoundError as e:
            self.reply(404, dict(error=str(e)))
        except (ValueError, KeyError) as e:
            self.reply(400, dict(error=str(e)))
        except OSError:
            self.reply(503, dict(error="Could not read the dataset or saved reviews. Check the server log."))
            raise

    def get_route(self):
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
        if url.path in assets:
            name, mime = assets[url.path]
            self.reply(200, (APP / "static" / name).read_bytes(), mime+"; charset=utf-8")
        elif url.path == "/api/catalog":
            self.reply(200, self.server.store.snapshot())
        elif url.path == "/api/detail":
            self.reply(200, self.server.catalog.detail(q.get("id")))
        elif url.path == "/api/media":
            if q.get("kind") not in MEDIA:
                raise FileNotFoundError("Unknown media type")
            path = self.server.catalog.file(q.get("id"), MEDIA[q["kind"]])
            self.serve_file(path, "image/jpeg" if q["kind"] == "preview" else "video/mp4")
        elif url.path == "/api/export":
            self.export(q)
        else:
            raise FileNotFoundError("Page not found")

    def serve_file(self, path, mime):
        with path.open("rb") as f:
            size = os.fstat(f.fileno()).st_size
            start, end = 0, size-1
            partial = self.headers.get("Range")
            if partial:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", partial)
                try:
                    if not match or not any(match.groups()):
                        raise ValueError()
                    a, b = match.groups()
                    if a:
                        start, end = int(a), min(int(b), size-1) if b else size-1
                    else:
                        if int(b) <= 0:
                            raise ValueError()
                        start = max(0, size-int(b))
                    if not 0 <= start <= end < size:
                        raise ValueError()
                except ValueError:
                    self.reply(416, dict(error="Invalid byte range"), headers={"Content-Range": f"bytes */{size}"})
                    return
            self.send_response(206 if partial else 200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(end-start+1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            f.seek(start)
            remaining = end-start+1
            while remaining:
                block = f.read(min(remaining, 256*1024))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def export(self, q):
        fmt, scope = q.get("format", "csv"), q.get("scope", "kept")
        if fmt not in ("json", "csv") or scope not in ("kept", "all"):
            raise ValueError("Unknown export format or scope")
        snapshot = self.server.store.snapshot()
        records = []
        for item in snapshot["items"]:
            if scope == "kept" and item["status"] != "keep":
                continue
            records.append(dict(clip=item["clip"], track_id=item["track_id"], status=item["status"],
                note=item["note"], updated_at=item["updated_at"],
                ego_video=str(Path(item["directory"]) / "ego_prior.mp4"),
                comparison_video=str(Path(item["directory"]) / "comparison.mp4"),
                cameras=str(Path(item["directory"]) / "cameras.npz"),
                coverage=str(Path(item["directory"]) / "coverage.npz"), source_video=item["source"]))
        if fmt == "json":
            body = dict(results_root=str(self.server.catalog.root), tracks=records)
            mime = "application/json; charset=utf-8"
        else:
            output = io.StringIO(newline="")
            fields = ["clip", "track_id", "status", "note", "updated_at", "ego_video", "comparison_video", "cameras", "coverage", "source_video"]
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            # Keep notes safe to open in spreadsheets; JSON retains exact text.
            for row in records:
                row = dict(row)
                if row["note"].lstrip().startswith(("=", "+", "-", "@")):
                    row["note"] = "'"+row["note"]
                writer.writerow(row)
            body, mime = output.getvalue(), "text/csv; charset=utf-8"
        self.reply(200, body, mime, {"Content-Disposition": f'attachment; filename="davis_ego_{scope}.{fmt}"'})

    def do_POST(self):
        if urlsplit(self.path).path != "/api/review":
            self.reply(404, dict(error="Unknown endpoint")); return
        origin = self.headers.get("Origin")
        if ((origin and urlsplit(origin).netloc != self.headers.get("Host"))
                or self.headers.get("Sec-Fetch-Site") == "cross-site"):
            self.reply(403, dict(error="Cross-origin writes are not allowed")); return
        if self.headers.get_content_type() != "application/json":
            self.reply(415, dict(error="Expected JSON")); return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                self.reply(413, dict(error="Review request is too large or empty")); return
            payload = json.loads(self.rfile.read(length))
            review = self.server.store.save(payload)
            self.reply(200, dict(id=payload["id"], review=review))
        except Conflict as e:
            self.reply(409, dict(error=str(e)))
        except FileNotFoundError as e:
            self.reply(404, dict(error=str(e)))
        except (ValueError, TypeError, UnicodeDecodeError) as e:
            self.reply(400, dict(error=str(e)))
        except OSError:
            self.reply(503, dict(error="Your decision was not saved. Check disk access and retry."))
            raise

    def log_message(self, fmt, *args):
        if len(args) > 1 and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--reviews-file", type=Path)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8082)
    args = p.parse_args()
    catalog = Catalog(args.results_root)
    store = ReviewStore(args.reviews_file or APP / "selections" / catalog.root.name / "reviews.json", catalog)
    server = ReviewServer((args.host, args.port), catalog, store)
    print(f"DAVIS ego review: http://{server.server_address[0]}:{server.server_address[1]}", flush=True)
    print(f"{len(catalog.items)} tracks | reviews: {store.path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
