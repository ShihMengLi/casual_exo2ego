from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "third_party/engine"
WEIGHTS = ROOT / "weights"
RENDER_VIDEOS = ('prior.mp4', 'lattice.mp4', 'body4d.mp4', 'camera_frustum.mp4')
REUSE_CLI_RESULTS = False

def bootstrap():
    paths = [ROOT/'src', ENGINE, ROOT/'third_party/h3/src',
             ENGINE/'sam_body4d/models/sam3', ENGINE/'sam_body4d/models/sam_3d_body',
             ENGINE/'sam_body4d/models/diffusion_vas']
    sys.path[:0] = [str(p) for p in paths]

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')
    temporary.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''): h.update(chunk)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

def matches_identity(receipt, identity):
    # A verified layout migration can record a new reuse key while preserving
    # the original identity of the code and inputs that produced the files.
    return identity in (receipt.get('identity'), receipt.get('relocated_identity'))

def video_output_directory(output_root, name):
    if not name or Path(name).name != name or name == '..':
        raise ValueError(f'Invalid video name: {name!r}')
    return resolve(output_root, name)

def resolve(root, relative):
    root = Path(root).resolve()
    p = (root / relative).resolve()
    if not p.is_relative_to(root): raise ValueError(f'Artifact escapes data root: {relative}')
    return p

def source_playback_timing(path, start, count):
    """Capture the display duration of each selected source frame in stream ticks."""
    from itertools import islice
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        # One frame past the window supplies the last duration for an interior crop.
        stamps = [(frame.pts, frame.duration) for frame in
                  islice(container.decode(stream), start, start + count + 1)]
        if len(stamps) < count or any(pts is None for pts, _ in stamps):
            raise ValueError('Missing source frames or presentation timestamps')
        pts = [stamp for stamp, _ in stamps]
        if len(pts) == count:
            last_pts, last_duration = stamps[-1]
            if last_duration and last_duration > 0:
                end = last_pts + last_duration
            elif stream.duration is not None:
                end = (stream.start_time or 0) + stream.duration
            else:
                end = last_pts + (pts[-1] - pts[-2])
            pts.append(end)
        durations = [b - a for a, b in zip(pts, pts[1:])]
        if any(duration <= 0 for duration in durations):
            raise ValueError('Source frame timestamps must increase throughout the selected window')
        return dict(time_base=str(stream.time_base), durations=durations)

def model(name):
    names = {'base':'minimax_h3_ref2va_pruned_bf16.safetensors',
             'vae':'minimax_h3_video_vae_fp16.safetensors',
             'dmd':'minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors',
             'qwen':'qwen3vl_32b_minimax_h3_bf16.safetensors'}
    return WEIGHTS/'h3'/names[name]

def code_identity():
    # Paths are relative so moving a complete project does not invalidate its data.
    paths = sorted((ROOT/'src').rglob('*.py')) + sorted((ROOT/'third_party').rglob('*.py'))
    return digest({str(p.relative_to(ROOT)):sha(p) for p in paths})

bootstrap()
