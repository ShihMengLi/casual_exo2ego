"""Export the explicitly saved H3 windows, preserving decoded video pixels."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from EgoX.datasets.davis.track_selection.h3_ranges import RangeCatalog, DEFAULT_ROOT

DEFAULT_SELECTIONS = ROOT / "EgoX/datasets/davis/track_selection/selections" / DEFAULT_ROOT.name / "h3_ranges.json"
DEFAULT_OUTPUT = DEFAULT_ROOT.parent / (DEFAULT_ROOT.name + "_h3_selected")
VIDEOS = ("body4d.mp4", "lattice.mp4", "ego_prior.mp4", "comparison.mp4")
ARRAYS = ("cameras.npz", "body_cameras.npz", "coverage.npz")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    Path(handle.name).replace(path)


def run(args):
    proc = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"{args[0]} failed: {proc.stderr[-4000:]}")
    return proc.stdout


def probe(path):
    return json.loads(run(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames,avg_frame_rate,width,height,pix_fmt,duration,start_time",
        "-of", "json", path]))["streams"][0]


def frame_hashes(path, start=None, end=None):
    args = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", path, "-map", "0:v:0"]
    if start is not None:
        args += ["-vf", f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS"]
    args += ["-an", "-threads", "1", "-f", "framemd5", "-"]
    return [line.rsplit(",", 1)[-1].strip() for line in run(args).splitlines() if line and not line.startswith("#")]


def trim_video(source, destination, start, end, source_n, fps):
    before = probe(source)
    if int(before["nb_frames"]) != source_n or abs(float(Fraction(before["avg_frame_rate"]))-fps) > 1e-6:
        raise ValueError(f"Source video timeline mismatch: {source}")
    if start == 0 and end == source_n:
        shutil.copy2(source, destination)
    else:
        run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
            "-threads", "2", "-filter_threads", "1", "-i", source, "-map", "0:v:0",
            "-vf", f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS", "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "0", "-threads", "2",
            "-fps_mode", "passthrough", "-video_track_timescale", "90000", "-movflags", "+faststart", destination])
    info = probe(destination)
    expected, actual = frame_hashes(source, start, end), frame_hashes(destination)
    if not (len(actual) == end-start == len(expected) and actual == expected):
        raise ValueError(f"Decoded frame count/content mismatch: {destination}")
    if (int(info["nb_frames"]) != end-start or abs(float(Fraction(info["avg_frame_rate"]))-fps) > 1e-6
            or abs(float(info["duration"])-(end-start)/fps) > 1e-5 or abs(float(info["start_time"])) > 1e-6
            or (info["width"], info["height"]) != (before["width"], before["height"])):
        raise ValueError(f"Output video timeline or dimensions mismatch: {destination}")
    return dict(frames=len(actual), fps=fps, size_wh=[info["width"], info["height"]],
        duration_seconds=float(info["duration"]), decoded_frames_match_source_slice=True,
        decoded_frames_sha256=hashlib.sha256("\n".join(actual).encode()).hexdigest())


def trim_arrays(source, destination, start, end, source_n):
    with np.load(source, allow_pickle=False) as z:
        original = {key: z[key] for key in z.files}
    data = {}
    sliced = []
    for key, a in original.items():
        if a.ndim and a.shape[0] == source_n:
            data[key] = a[start:end].copy(); sliced.append(key)
        else:
            data[key] = a.copy()
    if "timestamps" in data:
        data["source_timestamps"] = data["timestamps"].copy()
        data["timestamps"] -= data["timestamps"][0]
    data["output_frame_indices"] = np.arange(end-start, dtype=np.int32)
    np.savez_compressed(destination, **data)
    with np.load(destination, allow_pickle=False) as saved:
        for key, value in original.items():
            expected = value[start:end] if key in sliced else value
            if key == "timestamps":
                np.testing.assert_array_equal(saved["source_timestamps"], expected)
                expected = expected-expected[0]
            np.testing.assert_array_equal(saved[key], expected)
        np.testing.assert_array_equal(saved["output_frame_indices"], np.arange(end-start))
    return dict(frames=end-start, sliced_arrays=sliced, source_slice_verified=True)


def export_track(item, selection, output, snapshot_hash, code_hash):
    clip, tid = item["clip"], item["track_id"]
    source = Path(item["directory"])
    destination = output / clip / f"track_{tid}"
    start, end, n = selection["start_frame"], selection["end_frame_exclusive"], selection["num_frames"]
    recipe = dict(source_directory=str(source), source_render_signature=item["signature"],
        start_frame=start, end_frame_exclusive=end, num_frames=n, source_num_frames=item["num_frames"],
        fps=item["fps"], selections_sha256=snapshot_hash, exporter_sha256=code_hash,
        encoding="H.264 CRF 0 lossless re-encoding; full-length selections copied unchanged")
    signature = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    if destination.exists():
        report = json.loads((destination / "complete.json").read_text())
        if report["signature"] != signature:
            raise ValueError(f"Existing output has a different selection/recipe: {destination}")
        for name, expected in report["output_sha256"].items():
            if digest(destination/name) != expected:
                raise ValueError(f"Output changed: {destination/name}")
        return report
    source_files = {name: source/name for name in (*VIDEOS, *ARRAYS, "complete.json")}
    source_files["source.mp4"] = Path(item["source_video"])
    before = {name: digest(path) for name, path in source_files.items()}
    source_report = json.loads((source/"complete.json").read_text())
    for name in (*VIDEOS, *ARRAYS):
        if before[name] != source_report["output_sha256"][name]:
            raise ValueError(f"Source no longer matches its manifest: {source/name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".track_{tid}-", dir=destination.parent) as temporary:
        folder = Path(temporary)
        checks = {}
        for name in (*VIDEOS, "source.mp4"):
            checks[name] = trim_video(source_files[name], folder/name, start, end, item["num_frames"], item["fps"])
        array_checks = {name: trim_arrays(source/name, folder/name, start, end, item["num_frames"]) for name in ARRAYS}
        with np.load(folder/"cameras.npz") as c, np.load(folder/"body_cameras.npz") as b, np.load(folder/"coverage.npz") as coverage:
            np.testing.assert_array_equal(c["frame_indices"], b["frame_indices"])
            np.testing.assert_array_equal(c["frame_indices"], coverage["frame_indices"])
            np.testing.assert_array_equal(c["timestamps"], b["timestamps"])
            np.testing.assert_allclose(c["timestamps"], np.arange(n)/item["fps"], atol=1e-8, rtol=0)
            hw = coverage["image_hw"]
            projection_counts = np.unpackbits(coverage["projection_mask_bits"], axis=-1, count=int(hw[1]), bitorder="little").sum((1,2))
            body_counts = np.unpackbits(coverage["body_mask_bits"], axis=-1, count=int(hw[1]), bitorder="little").sum((1,2))
            np.testing.assert_array_equal(projection_counts/np.prod(hw), coverage["projection_coverage"])
            np.testing.assert_array_equal(body_counts, coverage["body_visible_pixels"])
            if projection_counts[~c["valid"]].any() or body_counts[~b["observed"]].any():
                raise ValueError("Mask validity disagrees with cameras/body")
            np.testing.assert_array_equal(b["ego_to_body"][b["observed"],:3,3], b["eye_centers_body"][b["observed"]].mean(1))
            stats = dict(original_valid_frames=int(c["source_valid"].sum()), new_interpolated_frames=int(c["new_interpolated"].sum()),
                valid_camera_frames=int(c["valid"].sum()), unavailable_camera_frames=int((~c["valid"]).sum()),
                body_observed_frames=int(b["observed"].sum()), body_visible_frames=int(np.count_nonzero(body_counts)),
                projection_nonempty_frames=int(np.count_nonzero(projection_counts)),
                mean_projection_coverage=float(coverage["projection_coverage"][c["valid"]].mean()) if c["valid"].any() else 0.)
            preview_index = int(np.argmax(coverage["projection_coverage"]+body_counts/np.prod(hw)))
            source_indices = c["frame_indices"].tolist()
        run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", folder/"comparison.mp4",
             "-vf", f"select=eq(n\\,{preview_index})", "-frames:v", "1", "-q:v", "2", "-threads", "1", folder/"preview.jpg"])
        shutil.copy2(source/"complete.json", folder/"source_complete.json")
        if {name: digest(path) for name, path in source_files.items()} != before:
            raise ValueError(f"Source changed during export: {clip}")
        report = dict(schema="davis_h3_selected_trim_v1", complete=True, signature=signature, recipe=recipe,
            clip=clip, track_id=tid, num_frames=n, fps=item["fps"], image_hw=[640,640],
            source_num_frames=item["num_frames"], source_start_frame=start, source_end_frame_exclusive=end,
            source_frame_indices=source_indices, h3_n=(n-5)//17, duration_seconds=n/item["fps"],
            frame_indices_policy="frame_indices retains original source IDs; output_frame_indices is zero-based within the cropped video",
            timestamp_policy="timestamps starts at zero; source_timestamps retains the original source timeline",
            reference_frame_policy="Static camera/lattice transforms and reference_frame_index remain in the original coordinate system",
            comparison_caption_policy="Embedded captions retain original source frame numbers",
            source_video_original=item["source_video"], source_sha256=before,
            preview_frame_index=preview_index, preview_source_frame_index=source_indices[preview_index],
            selection=selection, videos=checks, array_verification=array_checks, **stats,
            source_inputs_unchanged=True, video_pixels_verified=True, aligned_arrays_verified=True,
            output_sha256={p.name:digest(p) for p in sorted(folder.iterdir()) if p.is_file()})
        write_json(folder/"complete.json", report)
        folder.rename(destination)
    return report


def publish_manifests(output, reports, snapshot_hash, selections_match):
    rows = []
    for r in sorted(reports, key=lambda r:r["clip"]):
        folder = output / r["clip"] / f"track_{r['track_id']}"
        row = {k:r[k] for k in ("clip","track_id","num_frames","fps","duration_seconds","source_num_frames",
            "source_start_frame","source_end_frame_exclusive","h3_n","original_valid_frames","new_interpolated_frames",
            "valid_camera_frames","unavailable_camera_frames","body_observed_frames","body_visible_frames",
            "projection_nonempty_frames","mean_projection_coverage","source_video_original")}
        row.update(relative_directory=str(folder.relative_to(output)), image_hw=[640,640], sigma_seconds=.04,
            projection_background_rgb=[255,0,255], **{key:str(folder/name) for key,name in {
                "source_video":"source.mp4","body_video":"body4d.mp4","lattice_video":"lattice.mp4",
                "reprojected_video":"ego_prior.mp4","comparison_video":"comparison.mp4","scene_cameras":"cameras.npz",
                "body_cameras":"body_cameras.npz","coverage":"coverage.npz","metadata":"complete.json"}.items()})
        rows.append(row)
    counts = Counter(r["num_frames"] for r in rows)
    summary = dict(complete=True, selected_tracks=len(rows), clean_videos=3*len(rows),
        comparison_videos=len(rows), cropped_source_videos=len(rows), num_frames=sum(r["num_frames"] for r in rows),
        source_num_frames=sum(r["source_num_frames"] for r in rows), frame_count_distribution=dict(sorted(counts.items())),
        fps=30., image_hw=[640,640], fov_deg=100, sigma_seconds=.04, selections_sha256=snapshot_hash,
        selections_still_match_live_file=selections_match, source_inputs_unchanged=True,
        video_pixels_verified=True, video_timelines_verified=True, aligned_arrays_verified=True,
        unavailable_camera_frames=sum(r["unavailable_camera_frames"] for r in rows),
        body_unobserved_frames=sum(r["num_frames"]-r["body_observed_frames"] for r in rows))
    write_json(output/"outputs.json", dict(schema="davis_h3_selected_outputs_v1", summary=summary, selected_tracks=rows))
    write_json(output/"summary.json", summary)
    write_json(output/"verification.json", summary)
    with (output/"tracks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selections", type=Path, default=DEFAULT_SELECTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    raw = args.selections.read_bytes()
    selections = json.loads(raw)
    catalog = RangeCatalog(selections["results_root"])
    if selections.get("schema") != "davis_h3_frame_ranges_v1" or set(selections["selections"]) != set(catalog.items):
        raise ValueError("Save a range for every stabilized example before exporting")
    for clip, s in selections["selections"].items():
        item = catalog.item(clip)
        if (s["status"] != "selected" or s["render_signature"] != item["signature"] or s["track_id"] != item["track_id"]
                or type(s["start_frame"]) is not int or not 0 <= s["start_frame"] <= item["max_start"]
                or s["num_frames"] != item["target_frames"] or s["end_frame_exclusive"] != s["start_frame"]+s["num_frames"]
                or s["fps"] != item["fps"]):
            raise ValueError(f"Invalid, incomplete, or stale saved selection: {clip}")
    output = args.output.resolve()
    if output == catalog.root or output.is_relative_to(catalog.root):
        raise ValueError("Choose a separate output directory")
    output.mkdir(parents=True, exist_ok=True)
    snapshot_hash, code_hash = hashlib.sha256(raw).hexdigest(), digest(__file__)
    with (output/".export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        snapshot = output/"selection_snapshot.json"
        if snapshot.exists() and snapshot.read_bytes() != raw:
            raise ValueError("Output belongs to different saved ranges; choose a new output directory")
        if not snapshot.exists():
            snapshot.write_bytes(raw)
        reports = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(export_track, item, selections["selections"][clip], output, snapshot_hash, code_hash):clip
                       for clip,item in catalog.items.items()}
            for future in as_completed(futures):
                report = future.result(); reports.append(report)
                print(f"[{len(reports):02d}/{len(futures)}] {report['clip']}: source frames {report['source_start_frame']+1}–{report['source_end_frame_exclusive']} → {report['num_frames']} frames; 5 videos + arrays verified", flush=True)
        summary = publish_manifests(output, reports, snapshot_hash, args.selections.read_bytes() == raw)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
