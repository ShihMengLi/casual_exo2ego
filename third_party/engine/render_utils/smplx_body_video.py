"""Load reconstructed SMPL-X meshes and render colored body videos."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class BodyRenderConfig:
    mesh_root: Path
    smplx_model_path: Path
    segmentation_path: Path
    body_id: int = 0

    def validate(self) -> None:
        required = (
            ("reconstructed body mesh root", self.mesh_root, self.mesh_root.is_dir()),
            ("SMPL-X model", self.smplx_model_path, self.smplx_model_path.is_file()),
            (
                "SMPL-X segmentation",
                self.segmentation_path,
                self.segmentation_path.is_file(),
            ),
        )
        missing = {name: str(path) for name, path, valid in required if not valid}
        if missing:
            raise FileNotFoundError(
                f"Missing body-render inputs: {json.dumps(missing, indent=2)}"
            )

    def vertices_path(self, clip_name: str) -> Path:
        return (
            self.mesh_root
            / clip_name
            / f"verts_joints_body_id-{self.body_id:02d}.npz"
        )


def _to_numpy(value: Any, *, dtype: np.dtype | None = None) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def load_reconstructed_smplx_vertices(
    config: BodyRenderConfig,
    *,
    clip_name: str,
    expected_num_frames: int,
) -> np.ndarray:
    """Load one clip's saved world-space SMPL-X vertices."""
    path = config.vertices_path(clip_name)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing reconstructed SMPL-X body for {clip_name}: {path}"
        )
    try:
        with np.load(path, allow_pickle=False) as data:
            if "pred_vertices" not in data.files:
                raise KeyError("missing 'pred_vertices'")
            vertices = np.asarray(data["pred_vertices"], dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"Failed to load reconstructed body {path}: {exc}") from exc

    if (
        vertices.ndim != 3
        or vertices.shape[0] != expected_num_frames
        or vertices.shape[1] == 0
        or vertices.shape[2] != 3
    ):
        raise ValueError(
            f"Expected pred_vertices [{expected_num_frames},V,3] in {path}, "
            f"got {vertices.shape}"
        )
    if not np.isfinite(vertices).all():
        raise ValueError(f"Reconstructed body contains non-finite vertices: {path}")
    return np.ascontiguousarray(vertices)


def load_colored_smplx_assets(config: BodyRenderConfig) -> dict[str, Any]:
    """Build the harmonic SMPL-X colors shared by export and training."""
    from human_model_colorization.smplx_harmonic_vertex_colors import (
        compute_smplx_harmonic_vertex_colors,
    )

    config.validate()
    color_data = compute_smplx_harmonic_vertex_colors(
        model_path=config.smplx_model_path,
        segmentation_path=config.segmentation_path,
    )
    return {
        "faces": np.asarray(color_data["faces"], dtype=np.int64),
        "vertex_rgb": np.asarray(color_data["vertex_rgb"], dtype=np.float32),
        "vertex_segmentation": json.loads(config.segmentation_path.read_text()),
    }


def render_colored_body_video(
    vertices_fv3: np.ndarray | torch.Tensor,
    *,
    w2c_f44: np.ndarray | torch.Tensor,
    intrinsics_f33: np.ndarray | torch.Tensor,
    image_hw: tuple[int, int],
    assets: dict[str, Any],
    body_parts_to_render: str = "full_body",
    device: torch.device | str = "cuda",
    near: float = 0.03,
    antialias_scale: int = 1,
    background_color=(0.0, 0.0, 0.0),
    allow_empty: bool = True,
    render_label: str | None = None,
) -> torch.Tensor:
    """Render an RGB body video and normalize it to VAE input range [-1, 1].

    When no selected faces are visible in any frame, return the background-only
    video with a warning by default. Set ``allow_empty=False`` to retain strict
    validation and raise an error instead.
    """
    from render_utils.colored_smplx import (
        render_colored_smplx_pytorch3d_black_frame,
    )

    vertices = _to_numpy(vertices_fv3, dtype=np.float32)
    w2cs = _to_numpy(w2c_f44, dtype=np.float32)
    intrinsics = _to_numpy(intrinsics_f33, dtype=np.float32)
    if w2cs.shape != (len(vertices), 4, 4):
        raise ValueError(f"Expected w2c [F,4,4], got {w2cs.shape}")
    if intrinsics.shape != (len(vertices), 3, 3):
        raise ValueError(f"Expected intrinsics [F,3,3], got {intrinsics.shape}")
    if vertices.shape[1] != len(assets["vertex_rgb"]):
        raise ValueError(
            f"SMPL-X mesh/color vertex mismatch: {vertices.shape[1]} vs "
            f"{len(assets['vertex_rgb'])}"
        )

    rendered_frames = []
    visible_face_total = 0
    for frame_index in range(len(vertices)):
        frame, visible_faces = render_colored_smplx_pytorch3d_black_frame(
            image_hw,
            vertices[frame_index],
            w2cs[frame_index],
            intrinsics[frame_index],
            None,
            assets["faces"],
            assets["vertex_rgb"],
            device=device,
            camera_model="pinhole",
            coord_xform="opencv",
            near=near,
            antialias_scale=antialias_scale,
            ambient=0.52,
            diffuse=0.62,
            specular=0.0,
            body_parts_to_render=body_parts_to_render,
            vertex_segmentation=assets["vertex_segmentation"],
            background_color=background_color,
            return_tensor=True,
        )
        rendered_frames.append(frame.permute(2, 0, 1))
        visible_face_total += visible_faces
    if visible_face_total == 0:
        label = f" in {render_label}" if render_label else ""
        message = (
            f"Colored SMPL-X render produced no visible faces for "
            f"{body_parts_to_render!r}{label}; returning a background-only video"
        )
        if not allow_empty:
            raise RuntimeError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    video = torch.stack(rendered_frames, dim=0).to(dtype=torch.float32)
    return video.div_(127.5).sub_(1.0).contiguous()
