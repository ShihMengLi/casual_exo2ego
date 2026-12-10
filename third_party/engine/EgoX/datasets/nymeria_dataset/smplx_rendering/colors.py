"""Transfer the shared EgoHTR/caption harmonic colors onto native SMPL."""

from pathlib import Path
import pickle

import numpy as np
from scipy import sparse

from EgoX.datasets.egohtr.smplx_rendering.render import sha256
from human_model_colorization.smplx_harmonic_vertex_colors import compute_smplx_harmonic_vertex_colors

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_MODEL = REPO_ROOT / "sam_body4d/body_models/smplx/SMPLX_NEUTRAL.npz"
DEFAULT_SEGMENTATION = REPO_ROOT / "sam_body4d/body_models/smplx_vert_segmentation.json"
DEFAULT_TRANSFER = REPO_ROOT / "sam_body4d/body_models/model_transfer/smplx2smpl_deftrafo_setup.pkl"


def load_color_transfer(path, source_vertices, target_vertices):
    """Load convex vertex correspondence, excluding deformation normal columns.

    The local transfer setup stores [vertex weights | normal weights]. Only
    vertex interpolation applies to RGB. No positions or poses are transferred.
    """
    with Path(path).open("rb") as stream:
        setup = pickle.load(stream, encoding="latin1")
    if not isinstance(setup, dict) or "mtx" not in setup or not sparse.issparse(setup["mtx"]):
        raise ValueError("Expected a sparse SMPL-X-to-SMPL transfer setup with 'mtx'")
    full = setup["mtx"].tocsr().astype(np.float64)
    if full.shape != (target_vertices, 2*source_vertices):
        raise ValueError(f"Color transfer topology mismatch: {full.shape}; expected {(target_vertices, 2*source_vertices)}")
    weights = full[:, :source_vertices].copy()
    weights.sum_duplicates()
    if not np.isfinite(weights.data).all() or np.any(weights.data < -1e-10):
        raise ValueError("Color transfer requires finite nonnegative barycentric weights")
    # The supplied correspondence contains roundoff around -5e-14.
    weights.data = np.maximum(weights.data, 0)
    weights.eliminate_zeros()
    sums = np.asarray(weights.sum(axis=1)).ravel()
    if not np.allclose(sums, 1, atol=1e-8, rtol=0):
        raise ValueError("Every SMPL color transfer row must sum to one")
    return (sparse.diags(1/sums) @ weights).tocsr()


def shared_smpl_colors(num_vertices, *, model_path=DEFAULT_MODEL,
                       segmentation_path=DEFAULT_SEGMENTATION, transfer_path=DEFAULT_TRANSFER):
    """Evaluate the unmodified shared colorizer, then resample its RGB field."""
    reference = compute_smplx_harmonic_vertex_colors(
        model_path=model_path, segmentation_path=segmentation_path)
    source_rgb = np.asarray(reference["vertex_rgb"], dtype=np.float32)
    if (source_rgb.shape != (10475, 3) or num_vertices != 6890
            or not np.isfinite(source_rgb).all() or source_rgb.min() < 0 or source_rgb.max() > 1):
        raise ValueError("Expected finite shared SMPL-X colors (10475 vertices) and native SMPL (6890 vertices)")
    weights = load_color_transfer(transfer_path, len(source_rgb), num_vertices)
    vertex_rgb = np.asarray(weights @ source_rgb, dtype=np.float32)
    if not np.isfinite(vertex_rgb).all() or vertex_rgb.min() < 0 or vertex_rgb.max() > 1:
        raise ValueError("Color transfer produced invalid RGB values")
    provenance = {
        "method": "shared_smplx_harmonic_transfer",
        "function": "human_model_colorization.smplx_harmonic_vertex_colors.compute_smplx_harmonic_vertex_colors",
        "color_parameters": "shared function defaults, same as EgoHTR and caption body rendering",
        "reference_model": str(Path(model_path).resolve()), "reference_model_sha256": sha256(model_path),
        "reference_segmentation": str(Path(segmentation_path).resolve()),
        "reference_segmentation_sha256": sha256(segmentation_path),
        "transfer": str(Path(transfer_path).resolve()), "transfer_sha256": sha256(transfer_path),
        "transfer_method": "barycentric RGB interpolation; vertex-weight block only",
        "source_vertices": len(source_rgb), "target_vertices": num_vertices,
        "geometry_or_pose_transferred": False,
    }
    return vertex_rgb, provenance
