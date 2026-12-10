"""Simple SMPL-X vertex colorization by segmentation labels."""

from pathlib import Path
import json

import numpy as np


def _zero_based(idx, n):
    idx = np.asarray(idx, dtype=np.int64).copy()
    if idx.size and idx.min() == 1 and idx.max() == n:
        idx -= 1
    return idx


def _normalize_rgb(color, name):
    rgb = np.asarray(color, dtype=np.float32).reshape(-1)
    if rgb.shape[0] != 3:
        raise ValueError(f"Expected {name} to have 3 values, got shape {rgb.shape}.")
    if rgb.max(initial=0.0) > 1.0:
        rgb = rgb / 255.0
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


BODY_MODELS = Path(__file__).resolve().parents[1] / "sam_body4d/body_models"


def compute_smplx_segment_vertex_colors(
    model_path=BODY_MODELS / "smplx/SMPLX_NEUTRAL.npz",
    segmentation_path=BODY_MODELS / "smplx_vert_segmentation.json",
    segment_colors=None,
    default_color=(0.42, 0.45, 0.48),
    strict=True,
):
    """Assign flat colors to SMPL-X vertices by segmentation labels.

    Args:
        model_path: SMPL-X neutral model npz containing ``v_template`` and ``f``.
        segmentation_path: JSON mapping segment names to vertex indices.
        segment_colors: Optional dict mapping segment name to ``(r, g, b)``.
            Colors can be in 0-1 float range or 0-255 integer range.
        default_color: Color assigned to every vertex before segment overrides.
        strict: If True, raise an error for unknown segment names in
            ``segment_colors``. If False, silently ignore unknown names.

    Returns:
        Dict with ``vertex_rgb``, ``face_rgb``, ``faces``, ``vertices``,
        ``segments``, ``segment_names``, and ``applied_segment_colors``.
    """
    model_path = Path(model_path)
    segmentation_path = Path(segmentation_path)
    segment_colors = {} if segment_colors is None else dict(segment_colors)

    smplx_data = np.load(model_path, allow_pickle=True)
    verts = np.asarray(smplx_data["v_template"], dtype=np.float32)
    faces = _zero_based(smplx_data["f"], len(verts))
    num_vertices = len(verts)

    seg_raw = json.loads(segmentation_path.read_text())
    segments = {
        name: _zero_based(values, num_vertices)
        for name, values in seg_raw.items()
    }

    unknown_segments = sorted(set(segment_colors) - set(segments))
    if unknown_segments and strict:
        available = ", ".join(sorted(segments))
        unknown = ", ".join(unknown_segments)
        raise KeyError(
            f"Unknown SMPL-X segment name(s): {unknown}. "
            f"Available segment names: {available}"
        )

    vertex_rgb = np.full(
        (num_vertices, 3),
        _normalize_rgb(default_color, "default_color"),
        dtype=np.float32,
    )
    applied_segment_colors = {}
    for segment_name, color in segment_colors.items():
        if segment_name not in segments:
            continue
        rgb = _normalize_rgb(color, f"segment_colors[{segment_name!r}]")
        vertex_rgb[segments[segment_name]] = rgb
        applied_segment_colors[segment_name] = rgb

    face_rgb = np.clip(vertex_rgb[faces].mean(axis=1), 0.0, 1.0)
    return {
        "vertex_rgb": vertex_rgb.astype(np.float32),
        "face_rgb": face_rgb.astype(np.float32),
        "faces": faces.astype(np.int32),
        "vertices": verts.astype(np.float32),
        "segments": segments,
        "segment_names": np.asarray(sorted(segments)),
        "applied_segment_colors": applied_segment_colors,
    }
