from __future__ import annotations

from pathlib import Path

import numpy as np
import smplx
import torch

from .rot_utils import matrix_to_axis_angle
from .smplx_to_smpl_fit import fit_smpl_from_smplx_track, load_smplx2smpl_matrix


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BODY_MODEL_ROOT = DEFAULT_REPO_ROOT / "sam_body4d/body_models"


def _as_float32_np(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _broadcast_track_param(value, num_frames: int, name: str) -> np.ndarray:
    value = _as_float32_np(value)
    if value.ndim == 1:
        value = value[None]
    if len(value) == num_frames:
        return value
    if len(value) == 1:
        return np.repeat(value, num_frames, axis=0)
    raise ValueError(f"{name} has {len(value)} rows, expected 1 or {num_frames}")


def _resolve_smplx2smpl_path(body_model_root: Path, repo_root: Path) -> Path:
    smplx2smpl_path = body_model_root / "model_transfer" / "smplx2smpl_deftrafo_setup.pkl"
    if smplx2smpl_path.exists():
        return smplx2smpl_path
    return repo_root / "human_model_transfer" / "smplx2smpl_deftrafo_setup.pkl"


def convert_human_models_smplx_to_smpl(
    human_models,
    *,
    body_model_root: str | Path = DEFAULT_BODY_MODEL_ROOT,
    repo_root: str | Path = DEFAULT_REPO_ROOT,
    num_iters: int = 30,
    device: torch.device | str | None = None,
):
    smplx_result = human_models.get("smplx")
    if smplx_result is None or not smplx_result.get("objects"):
        raise RuntimeError("human_models does not contain SMPL-X objects to convert.")

    body_model_root = Path(body_model_root)
    repo_root = Path(repo_root)
    conversion_device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    smplx_model = smplx.SMPLX(
        str(body_model_root / "smplx"),
        gender="neutral",
        num_betas=10,
        use_pca=False,
        flat_hand_mean=True,
    ).to(conversion_device)
    smpl_model = smplx.SMPL(
        str(body_model_root / "smpl"),
        gender="neutral",
        num_betas=10,
    ).to(conversion_device)

    smplx2smpl_path = _resolve_smplx2smpl_path(body_model_root, repo_root)
    smplx2smpl_matrix = load_smplx2smpl_matrix(smplx2smpl_path, device=conversion_device)

    smpl_objects = {}
    for obj_id, obj_smplx in smplx_result["objects"].items():
        params = obj_smplx.get("parameters", {})
        for required_key in ("global_orient", "body_pose", "betas", "transl"):
            if required_key not in params:
                raise KeyError(f"Missing SMPL-X parameter {required_key!r} for object {obj_id}")

        global_orient = _as_float32_np(params["global_orient"])
        if global_orient.ndim == 1:
            global_orient = global_orient[None]
        num_frames = len(global_orient)
        global_orient = global_orient.reshape(num_frames, -1)[:, :3]
        body_pose = _broadcast_track_param(params["body_pose"], num_frames, f"object {obj_id} body_pose")
        body_pose = body_pose.reshape(num_frames, -1)[:, :63]
        betas = _broadcast_track_param(params["betas"], num_frames, f"object {obj_id} betas")
        betas = betas.reshape(num_frames, -1)[:, :10]
        transl = _broadcast_track_param(params["transl"], num_frames, f"object {obj_id} transl")
        transl = transl.reshape(num_frames, -1)[:, :3]
        eye_jaw_pose = np.zeros((num_frames, 9), dtype=np.float32)
        smplx_pose_aa = np.concatenate([global_orient, body_pose, eye_jaw_pose], axis=1)

        fit_result = fit_smpl_from_smplx_track(
            smplx_pose_aa,
            betas,
            transl,
            smpl_model=smpl_model,
            smplx_model=smplx_model,
            smplx2smpl_matrix=smplx2smpl_matrix,
            num_iters=num_iters,
            device=conversion_device,
        )

        smpl_axis_angle = (
            matrix_to_axis_angle(fit_result["pred_rotmat"].reshape(-1, 3, 3))
            .reshape(num_frames, 24, 3)
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        smpl_objects[int(obj_id)] = {
            "parameters": {
                "global_orient": smpl_axis_angle[:, 0],
                "body_pose": smpl_axis_angle[:, 1:].reshape(num_frames, 69),
                "betas": fit_result["pred_shape"].numpy().astype(np.float32),
                "transl": fit_result["pred_trans"].numpy().astype(np.float32),
            },
            "vertices": np.asarray(fit_result["vertices"], dtype=np.float32),
            "pred_pose": fit_result["pred_pose"].numpy().astype(np.float32),
            "pred_rotmat": fit_result["pred_rotmat"].numpy().astype(np.float32),
            "empty_ids": np.asarray(obj_smplx.get("empty_ids", []), dtype=np.int64),
        }

    return {
        "faces": np.asarray(smpl_model.faces, dtype=np.int64),
        "objects": smpl_objects,
    }
