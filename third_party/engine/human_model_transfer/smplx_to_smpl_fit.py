from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .rot_utils import axis_angle_to_matrix, matrix_to_rotation_6d


def _infer_device(module: torch.nn.Module, device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    try:
        return next(module.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _to_float_tensor(value: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=torch.float32)
    return torch.from_numpy(np.asarray(value)).to(device=device, dtype=torch.float32)


def load_smplx2smpl_matrix(
    transfer_setup_path: str | Path,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    transfer_setup_path = Path(transfer_setup_path)
    with open(transfer_setup_path, "rb") as f:
        transfer_setup = pickle.load(f, encoding="latin1")

    if "mtx" in transfer_setup:
        smplx2smpl_matrix = transfer_setup["mtx"]
        if hasattr(smplx2smpl_matrix, "todense"):
            smplx2smpl_matrix = smplx2smpl_matrix.todense()
        smplx2smpl_matrix = np.asarray(smplx2smpl_matrix, dtype=np.float32)
        smplx2smpl_matrix = smplx2smpl_matrix[:, : smplx2smpl_matrix.shape[1] // 2]
    elif "matrix" in transfer_setup:
        smplx2smpl_matrix = np.asarray(transfer_setup["matrix"], dtype=np.float32)
    else:
        raise KeyError(f"Unsupported transfer setup keys: {list(transfer_setup.keys())}")

    if device is None:
        return torch.from_numpy(np.asarray(smplx2smpl_matrix)).float()
    return torch.from_numpy(np.asarray(smplx2smpl_matrix)).to(device=torch.device(device), dtype=torch.float32)


def fit_smpl_to_smplx_track(
    pose_aa: np.ndarray | torch.Tensor,
    betas: np.ndarray | torch.Tensor,
    trans: np.ndarray | torch.Tensor,
    *,
    smpl_model: torch.nn.Module,
    smplx_model: torch.nn.Module,
    smplx2smpl_matrix: np.ndarray | torch.Tensor,
    num_iters: int = 30,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    device = _infer_device(smpl_model, device)

    pose_t = _to_float_tensor(pose_aa, device)
    betas_t = _to_float_tensor(betas, device)
    trans_t = _to_float_tensor(trans, device)
    smplx2smpl_matrix = _to_float_tensor(smplx2smpl_matrix, device)

    with torch.no_grad():
        pred_smplx = smplx_model(
            global_orient=pose_t[:, :3],
            body_pose=pose_t[:, 3:66],
            jaw_pose=pose_t[:, 66:69],
            leye_pose=pose_t[:, 69:72],
            reye_pose=pose_t[:, 72:75],
            left_hand_pose=torch.zeros(len(pose_t), 45, device=device),
            right_hand_pose=torch.zeros(len(pose_t), 45, device=device),
            expression=torch.zeros(len(pose_t), 10, device=device),
            betas=betas_t,
            transl=trans_t,
        )
        target_vertices = torch.einsum("sv,tvc->tsc", smplx2smpl_matrix, pred_smplx.vertices)

    global_orient = pose_t[:, :3].clone().detach().requires_grad_(True)
    body_pose = torch.zeros((len(pose_t), 69), device=device)
    body_pose[:, :63] = pose_t[:, 3:66]
    body_pose = body_pose.detach().requires_grad_(True)
    betas_var = betas_t.clone().detach().requires_grad_(True)
    transl = trans_t.clone().detach().requires_grad_(True)

    transl_optimizer = torch.optim.LBFGS([transl], max_iter=15, lr=1.0, line_search_fn="strong_wolfe")

    def transl_closure() -> torch.Tensor:
        transl_optimizer.zero_grad()
        pred_smpl = smpl_model(
            global_orient=global_orient.detach(),
            body_pose=body_pose.detach(),
            betas=betas_var.detach(),
            transl=transl,
        )
        loss = (pred_smpl.vertices - target_vertices).pow(2).mean()
        loss.backward()
        return loss

    transl_optimizer.step(transl_closure)

    optimizer = torch.optim.LBFGS(
        [global_orient, body_pose, betas_var, transl],
        max_iter=num_iters,
        lr=1.0,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        pred_smpl = smpl_model(
            global_orient=global_orient,
            body_pose=body_pose,
            betas=betas_var,
            transl=transl,
        )
        loss = (pred_smpl.vertices - target_vertices).pow(2).mean()
        loss = loss + 1e-4 * body_pose[:, 63:].pow(2).mean() + 1e-4 * betas_var.pow(2).mean()
        loss.backward()
        return loss

    optimizer.step(closure)

    with torch.no_grad():
        pred_smpl = smpl_model(
            global_orient=global_orient,
            body_pose=body_pose,
            betas=betas_var,
            transl=transl,
        )
        rotmat = axis_angle_to_matrix(
            torch.cat([global_orient[:, None, :], body_pose.reshape(-1, 23, 3)], dim=1).reshape(-1, 3)
        ).reshape(-1, 24, 3, 3)
        pose_r6d = matrix_to_rotation_6d(rotmat).reshape(-1, 144)

    return {
        "pred_pose": pose_r6d.detach().cpu().float(),
        "pred_shape": betas_var.detach().cpu().float(),
        "pred_rotmat": rotmat.detach().cpu().float(),
        "pred_trans": transl.detach().cpu().float(),
        "vertices": pred_smpl.vertices.detach().cpu().float().numpy(),
    }


def fit_smpl_from_smplx_track(
    pose_aa: np.ndarray | torch.Tensor,
    betas: np.ndarray | torch.Tensor,
    trans: np.ndarray | torch.Tensor,
    *,
    smpl_model: torch.nn.Module,
    smplx_model: torch.nn.Module,
    smplx2smpl_matrix: np.ndarray | torch.Tensor,
    num_iters: int = 30,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    return fit_smpl_to_smplx_track(
        pose_aa,
        betas,
        trans,
        smpl_model=smpl_model,
        smplx_model=smplx_model,
        smplx2smpl_matrix=smplx2smpl_matrix,
        num_iters=num_iters,
        device=device,
    )
