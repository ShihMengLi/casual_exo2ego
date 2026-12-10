from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import smplx
import torch
import trimesh

from external.vchoutas_smplx.transfer_model.config.defaults import conf as default_conf
from external.vchoutas_smplx.transfer_model.transfer_model import run_fitting
from external.vchoutas_smplx.transfer_model.utils.def_transfer import read_deformation_transfer
from .rot_utils import matrix_to_axis_angle
from smplx import build_layer


def _build_transfer_exp_cfg(
    *,
    default_conf,
    output_dir: Path,
    body_models_root: Path,
    model_transfer_root: Path,
    use_cuda: bool,
    batch_size: int,
    optim_maxiters: int,
    lbfgs_max_iter: int,
):
    exp_cfg = default_conf.copy()
    exp_cfg.merge_with(
        {
            "output_folder": str(output_dir),
            "use_cuda": bool(use_cuda),
            "interactive": False,
            "batch_size": int(batch_size),
            "summary_steps": 100,
            "deformation_transfer_path": str(model_transfer_root / "smpl2smplx_deftrafo_setup.pkl"),
            "mask_ids_fname": str(model_transfer_root / "smplx_mask_ids.npy"),
            "edge_fitting": {
                "per_part": False,
            },
            "optim": {
                "type": "lbfgs",
                "maxiters": int(optim_maxiters),
                "gtol": 1e-6,
                "lbfgs": {
                    "line_search_fn": "strong_wolfe",
                    "max_iter": int(lbfgs_max_iter),
                },
            },
            "body_model": {
                "model_type": "smplx",
                "gender": "neutral",
                "folder": str(body_models_root),
                "use_compressed": False,
                "use_face_contour": True,
                "smplx": {
                    "betas": {
                        "num": 10,
                    },
                    "expression": {
                        "num": 10,
                    },
                },
            },
        }
    )
    return exp_cfg


def _write_transfer_config(
    config_path,
    *,
    input_mesh_dir,
    output_dir,
    body_models_root,
    model_transfer_root,
    use_cuda,
    batch_size=1,
    optim_maxiters=40,
    lbfgs_max_iter=20,
):
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    text = f"""\
datasets:
  mesh_folder:
    data_folder: "{Path(input_mesh_dir)}"
output_folder: "{Path(output_dir)}"
use_cuda: {str(bool(use_cuda)).lower()}
interactive: false
batch_size: {int(batch_size)}
deformation_transfer_path: "{Path(model_transfer_root) / "smpl2smplx_deftrafo_setup.pkl"}"
mask_ids_fname: "{Path(model_transfer_root) / "smplx_mask_ids.npy"}"
edge_fitting:
  per_part: false
optim:
  type: lbfgs
  maxiters: {int(optim_maxiters)}
  gtol: 1.0e-6
  lbfgs:
    line_search_fn: strong_wolfe
    max_iter: {int(lbfgs_max_iter)}
body_model:
  model_type: smplx
  gender: neutral
  folder: "{Path(body_models_root)}"
  use_compressed: false
  use_face_contour: true
  smplx:
    betas:
      num: 10
    expression:
      num: 10
"""
    config_path.write_text(text)


def _detach_transfer_payload(var_dict):
    payload = {}
    for key, value in var_dict.items():
        if isinstance(value, torch.Tensor):
            payload[key] = value.detach().cpu()
        elif isinstance(value, np.ndarray):
            payload[key] = value.copy()
        else:
            payload[key] = value
    return payload


def _transfer_payload_mesh(payload):
    vertices = _to_numpy(payload["vertices"], np.float32)
    if vertices.ndim == 3:
        vertices = vertices[0]
    faces = _to_numpy(payload["faces"], np.int64)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _split_transfer_payload(payload, index, batch_size):
    split_payload = {}
    for key, value in payload.items():
        if isinstance(value, torch.Tensor):
            if value.ndim > 0 and value.shape[0] == batch_size:
                split_payload[key] = value[index : index + 1].detach().cpu()
            else:
                split_payload[key] = value.detach().cpu()
        elif isinstance(value, np.ndarray):
            if value.ndim > 0 and value.shape[0] == batch_size:
                split_payload[key] = value[index : index + 1].copy()
            else:
                split_payload[key] = value.copy()
        else:
            split_payload[key] = value
    return split_payload


def _run_transfer_model_in_memory(
    *,
    source_mesh,
    body_models_root: Path,
    model_transfer_root: Path,
    output_dir: Path,
    use_cuda: bool,
    optim_maxiters: int,
    lbfgs_max_iter: int,
):
    return _run_transfer_model_batch_in_memory(
        source_meshes=[source_mesh],
        body_models_root=body_models_root,
        model_transfer_root=model_transfer_root,
        output_dir=output_dir,
        use_cuda=use_cuda,
        optim_maxiters=optim_maxiters,
        lbfgs_max_iter=lbfgs_max_iter,
    )


def _run_transfer_model_batch_in_memory(
    *,
    source_meshes,
    body_models_root: Path,
    model_transfer_root: Path,
    output_dir: Path,
    use_cuda: bool,
    optim_maxiters: int,
    lbfgs_max_iter: int,
):
    source_meshes = list(source_meshes)
    if not source_meshes:
        raise ValueError("source_meshes must contain at least one mesh")

    device = torch.device("cuda" if torch.cuda.is_available() and use_cuda else "cpu")
    exp_cfg = _build_transfer_exp_cfg(
        default_conf=default_conf,
        output_dir=output_dir,
        body_models_root=body_models_root,
        model_transfer_root=model_transfer_root,
        use_cuda=use_cuda,
        batch_size=len(source_meshes),
        optim_maxiters=optim_maxiters,
        lbfgs_max_iter=lbfgs_max_iter,
    )

    body_model = build_layer(exp_cfg.body_model.folder, **exp_cfg.body_model).to(device=device).float()
    def_matrix = read_deformation_transfer(exp_cfg.deformation_transfer_path, device=device)

    mask_ids = None
    mask_ids_fname = Path(exp_cfg.mask_ids_fname)
    if mask_ids_fname.exists():
        mask_ids = torch.from_numpy(np.load(mask_ids_fname)).to(device=device)

    batch = {
        "vertices": torch.as_tensor(
            np.stack([np.asarray(mesh.vertices, dtype=np.float32) for mesh in source_meshes], axis=0),
            device=device,
            dtype=torch.float32,
        ),
        "faces": torch.as_tensor(
            np.stack([np.asarray(mesh.faces, dtype=np.int32) for mesh in source_meshes], axis=0),
            device=device,
            dtype=torch.int32,
        ),
        "indices": torch.arange(len(source_meshes), device=device, dtype=torch.long),
        "paths": [f"in_memory_mesh_{idx:06d}" for idx in range(len(source_meshes))],
    }

    autocast_kwargs = {"device_type": device.type, "enabled": False}
    if device.type == "cuda":
        autocast_kwargs["dtype"] = torch.float32
    import time
    start_t = time.time()
    with torch.autocast(**autocast_kwargs):
        var_dict = run_fitting(exp_cfg, batch, body_model, def_matrix, mask_ids)
    print(f"Transfer batch size {len(source_meshes)} time: {time.time() - start_t:.2f} seconds")
    return _detach_transfer_payload(var_dict), exp_cfg


def transfer_smpl_meshes_to_smplx(
    *,
    source_items,
    repo_root,
    work_dir,
    body_models_root=None,
    model_transfer_root=None,
    use_cuda=True,
    optim_maxiters=40,
    lbfgs_max_iter=20,
    batch_size=8,
):
    repo_root = Path(repo_root)
    work_dir = Path(work_dir)
    body_models_root = Path(body_models_root) if body_models_root is not None else repo_root / "JOSH" / "body_models"
    model_transfer_root = (
        Path(model_transfer_root)
        if model_transfer_root is not None
        else body_models_root / "model_transfer"
    )
    input_mesh_dir = work_dir / "input_smpl_mesh"
    output_dir = work_dir / "output_smplx"
    input_mesh_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_items = list(source_items)
    if not source_items:
        return []

    batch_size = max(1, int(batch_size))
    results = []
    for batch_start in range(0, len(source_items), batch_size):
        batch_items = source_items[batch_start : batch_start + batch_size]
        payload, _ = _run_transfer_model_batch_in_memory(
            source_meshes=[item["source_mesh"] for item in batch_items],
            body_models_root=body_models_root,
            model_transfer_root=model_transfer_root,
            output_dir=output_dir,
            use_cuda=use_cuda,
            optim_maxiters=optim_maxiters,
            lbfgs_max_iter=lbfgs_max_iter,
        )
        current_batch_size = len(batch_items)

        for batch_idx, item in enumerate(batch_items):
            frame_idx = int(item["frame_idx"])
            track_id = int(item["track_id"])
            source_mesh = item["source_mesh"]
            mesh_stem = f"frame_{frame_idx:06d}_track_{track_id:04d}_official_transfer"
            input_obj_path = input_mesh_dir / f"{mesh_stem}.obj"
            output_obj_path = output_dir / f"{mesh_stem}.obj"
            output_pkl_path = output_dir / f"{mesh_stem}.pkl"
            config_path = work_dir / f"smpl2smplx_frame_{frame_idx:06d}.yaml"

            item_payload = _split_transfer_payload(payload, batch_idx, current_batch_size)
            converted_mesh = _transfer_payload_mesh(item_payload)
            fit_summary = {
                "pkl_keys": sorted(item_payload.keys()),
                "vertices_shape": tuple(item_payload["vertices"].shape) if "vertices" in item_payload else None,
                "method": "in_memory_transfer_model.run_fitting",
                "batch_size": current_batch_size,
            }
            results.append(
                {
                    "track_id": track_id,
                    "frame_idx": frame_idx,
                    "source_obj_path": str(input_obj_path),
                    "output_obj_path": str(output_obj_path),
                    "output_pkl_path": str(output_pkl_path),
                    "config_path": str(config_path),
                    "command": None,
                    "stdout": "",
                    "source_mesh": source_mesh,
                    "mesh": converted_mesh,
                    "payload": item_payload,
                    "fit_summary": fit_summary,
                    "in_memory": True,
                }
            )
    return results


def transfer_frame_smpl_to_smplx(
    scene_data,
    repo_root,
    work_dir,
    frame_idx=60,
    track_id=None,
    entry_idx=0,
    transfer_repo=None,
    body_models_root=None,
    model_transfer_root=None,
    use_cuda=True,
    optim_maxiters=40,
    lbfgs_max_iter=20,
):
    repo_root = Path(repo_root)
    work_dir = Path(work_dir)
    _ = transfer_repo
    body_models_root = Path(body_models_root) if body_models_root is not None else repo_root / "JOSH" / "body_models"
    model_transfer_root = (
        Path(model_transfer_root)
        if model_transfer_root is not None
        else body_models_root / "model_transfer"
    )

    frame_entries = scene_data["pred_smpl"][int(frame_idx)]
    if track_id is None:
        source_entry = frame_entries[int(entry_idx)]
    else:
        source_entry = next(entry for entry in frame_entries if int(entry[0]) == int(track_id))
    track_id = int(source_entry[0])
    source_mesh = source_entry[1]

    result = transfer_smpl_meshes_to_smplx(
        source_items=[
            {
                "frame_idx": int(frame_idx),
                "track_id": track_id,
                "source_mesh": source_mesh,
            }
        ],
        repo_root=repo_root,
        work_dir=work_dir,
        body_models_root=body_models_root,
        model_transfer_root=model_transfer_root,
        use_cuda=use_cuda,
        optim_maxiters=optim_maxiters,
        lbfgs_max_iter=lbfgs_max_iter,
        batch_size=1,
    )[0]

    return result


def _to_numpy(value, dtype=None):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    return arr.astype(dtype, copy=False) if dtype is not None else arr


def _to_torch(value, *, device, dtype=torch.float32):
    if isinstance(value, torch.Tensor):
        value = value.detach()
    else:
        value = torch.as_tensor(value)
    return value.to(device=device, dtype=dtype)


def _match_source_object(source_objects, track_id):
    for key in (track_id, str(track_id)):
        if key in source_objects:
            return int(track_id), source_objects[key]
    if len(source_objects) == 1:
        only_id = next(iter(source_objects))
        return int(only_id), source_objects[only_id]
    raise KeyError(f"Could not match track {track_id} to source objects {sorted(source_objects)}")


def _select_param_row(value, frame_idx, start_frame, name, width=None):
    arr = _to_numpy(value, np.float32)
    if arr.ndim == 1:
        arr = arr[None]
    arr = arr.reshape(arr.shape[0], -1)

    candidates = []
    frame_idx = int(frame_idx)
    local_idx = frame_idx - int(start_frame)
    if 0 <= frame_idx < len(arr):
        candidates.append(frame_idx)
    if 0 <= local_idx < len(arr):
        candidates.append(local_idx)
    if len(arr) == 1:
        candidates.append(0)
    if not candidates:
        raise ValueError(f"Cannot select {name} for frame {frame_idx}; parameter rows={len(arr)}")

    row = arr[candidates[0] : candidates[0] + 1]
    if width is not None:
        if row.shape[1] < width:
            padded = np.zeros((1, width), dtype=np.float32)
            padded[:, : row.shape[1]] = row
            row = padded
        else:
            row = row[:, :width]
    return row.astype(np.float32, copy=False)


def _select_hand_pose_row_as_axis_angle(value, frame_idx, start_frame, name):
    arr = _to_numpy(value, np.float32)
    if arr.ndim == 1:
        arr = arr[None]

    original_shape = tuple(arr.shape)
    rows = arr.shape[0]
    arr_flat = arr.reshape(rows, -1)
    row = _select_param_row(arr_flat, frame_idx, start_frame, name)

    if row.shape[1] == 45:
        return row.astype(np.float32, copy=False), original_shape

    if row.shape[1] == 135:
        hand_mats = torch.as_tensor(row.reshape(-1, 15, 3, 3), dtype=torch.float32)
        hand_aa = matrix_to_axis_angle(hand_mats.reshape(-1, 3, 3)).reshape(1, 45)
        return hand_aa.cpu().numpy().astype(np.float32), original_shape

    raise ValueError(
        f"Expected {name} to be 45D axis-angle or 15x3x3 rotation matrices; "
        f"got original shape {original_shape} flattened to {row.shape}. "
        "6D/PCA hand parameters must be decoded to MANO/SMPL-X axis-angle before copying."
    )


def _payload_matrix_to_axis_angle(payload, key, joints):
    value = _to_torch(payload[key], device=torch.device("cpu"), dtype=torch.float32)
    if value.ndim >= 4 and value.shape[-2:] == (3, 3):
        return matrix_to_axis_angle(value.reshape(-1, 3, 3)).reshape(1, joints * 3)
    return value.reshape(1, joints * 3).cpu()


def _payload_row(payload, key, width, default=None):
    if key in payload:
        arr = _to_numpy(payload[key], np.float32).reshape(1, -1)
    else:
        arr = np.zeros((1, width), dtype=np.float32) if default is None else _to_numpy(default, np.float32).reshape(1, -1)

    if arr.shape[1] < width:
        padded = np.zeros((1, width), dtype=np.float32)
        padded[:, : arr.shape[1]] = arr
        return padded
    return arr[:, :width].astype(np.float32, copy=False)


def _load_transfer_payload(record):
    payload = record.get("payload")
    if payload is not None:
        return payload

    transfer_pkl_path = record.get("transfer_pkl_path") or record.get("output_pkl_path")
    if transfer_pkl_path is None:
        raise KeyError("Transfer record must contain `payload`, `transfer_pkl_path`, or `output_pkl_path`")

    with Path(transfer_pkl_path).open("rb") as f:
        return pickle.load(f)


def _prepare_hand_transfer_record(
    *,
    record,
    human_models,
    repo_root,
    output_mesh_path=None,
    output_mesh_dir=None,
    frame_idx=None,
    track_id=None,
    start_frame=0,
    body_model_root=None,
):
    repo_root = Path(repo_root)
    body_model_root = Path(body_model_root) if body_model_root is not None else repo_root / "JOSH" / "body_models"
    payload = _load_transfer_payload(record)

    frame_idx = int(record.get("frame_idx", frame_idx if frame_idx is not None else 60))
    track_id = int(record.get("track_id", track_id if track_id is not None else 1))
    if output_mesh_path is None:
        output_mesh_path = record.get("output_mesh_path")
    if output_mesh_path is None:
        if output_mesh_dir is None:
            raise ValueError("Either output_mesh_path or output_mesh_dir is required")
        output_mesh_path = Path(output_mesh_dir) / f"frame_{frame_idx:06d}_official_transfer_with_sam_body4d_hands.obj"
    output_mesh_path = Path(output_mesh_path)

    smplx_result = human_models.get("smplx") if isinstance(human_models, dict) else None
    source_objects = smplx_result.get("objects", {}) if isinstance(smplx_result, dict) else {}
    if not source_objects:
        raise RuntimeError('Missing human_models["smplx"]["objects"]; run the SAM-Body4D cell first.')
    source_obj_id, source_obj = _match_source_object(source_objects, track_id)
    source_params = source_obj.get("parameters", {})
    if "left_hand_pose" not in source_params or "right_hand_pose" not in source_params:
        raise KeyError("Source SMPL-X parameters do not contain left_hand_pose/right_hand_pose")

    left_hand_pose_np, left_hand_source_shape = _select_hand_pose_row_as_axis_angle(
        source_params["left_hand_pose"],
        frame_idx,
        start_frame,
        "left_hand_pose",
    )
    right_hand_pose_np, right_hand_source_shape = _select_hand_pose_row_as_axis_angle(
        source_params["right_hand_pose"],
        frame_idx,
        start_frame,
        "right_hand_pose",
    )

    return {
        "track_id": track_id,
        "frame_idx": frame_idx,
        "source_object_id": int(source_obj_id),
        "output_mesh_path": output_mesh_path,
        "payload": payload,
        "body_model_root": body_model_root,
        "transl": _payload_row(payload, "transl", 3),
        "betas": _to_numpy(payload["betas"], np.float32).reshape(1, -1),
        "global_orient": _payload_matrix_to_axis_angle(payload, "global_orient", 1).cpu().numpy().astype(np.float32),
        "body_pose": _payload_matrix_to_axis_angle(payload, "body_pose", 21).cpu().numpy().astype(np.float32),
        "jaw_pose": (
            _payload_matrix_to_axis_angle(payload, "jaw_pose", 1).cpu().numpy().astype(np.float32)
            if "jaw_pose" in payload
            else np.zeros((1, 3), dtype=np.float32)
        ),
        "leye_pose": _payload_row(payload, "leye_pose", 3),
        "reye_pose": _payload_row(payload, "reye_pose", 3),
        "expression": _payload_row(payload, "expression", 10),
        "left_hand_pose": left_hand_pose_np,
        "right_hand_pose": right_hand_pose_np,
        "left_hand_source_shape": left_hand_source_shape,
        "right_hand_source_shape": right_hand_source_shape,
    }


def apply_sam_body4d_hands_to_transfer_batch(
    *,
    transfer_records,
    human_models,
    repo_root,
    output_mesh_dir=None,
    start_frame=0,
    track_id=None,
    body_model_root=None,
    device=None,
    batch_size=128,
):
    repo_root = Path(repo_root)
    output_mesh_dir = Path(output_mesh_dir) if output_mesh_dir is not None else None
    if output_mesh_dir is not None:
        output_mesh_dir.mkdir(parents=True, exist_ok=True)
    body_model_root = Path(body_model_root) if body_model_root is not None else repo_root / "JOSH" / "body_models"
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    batch_size = max(1, int(batch_size))

    prepared_records = []
    skipped_frames = []
    for record in transfer_records:
        try:
            prepared_records.append(
                _prepare_hand_transfer_record(
                    record=record,
                    human_models=human_models,
                    repo_root=repo_root,
                    output_mesh_dir=output_mesh_dir,
                    track_id=track_id,
                    start_frame=start_frame,
                    body_model_root=body_model_root,
                )
            )
        except ValueError as exc:
            frame_idx = int(record.get("frame_idx", -1))
            skipped_frames.append((frame_idx, str(exc)))

    if not prepared_records:
        return {"results": [], "skipped_frames": skipped_frames}

    num_betas = max(record["betas"].shape[1] for record in prepared_records)
    faces = None
    results = []

    model = smplx.SMPLX(
        str(body_model_root / "smplx"),
        gender="neutral",
        num_betas=num_betas,
        use_pca=False,
        flat_hand_mean=True,
    ).to(device).float().eval()
    faces = np.asarray(model.faces, dtype=np.int64)

    autocast_kwargs = {"device_type": device.type, "enabled": False}
    if device.type == "cuda":
        autocast_kwargs["dtype"] = torch.float32

    for batch_start in range(0, len(prepared_records), batch_size):
        batch_records = prepared_records[batch_start : batch_start + batch_size]
        betas_np = np.zeros((len(batch_records), num_betas), dtype=np.float32)
        for row_idx, record in enumerate(batch_records):
            betas_np[row_idx, : record["betas"].shape[1]] = record["betas"][0]

        tensors = {
            "global_orient": torch.as_tensor(np.concatenate([r["global_orient"] for r in batch_records]), device=device, dtype=torch.float32),
            "body_pose": torch.as_tensor(np.concatenate([r["body_pose"] for r in batch_records]), device=device, dtype=torch.float32),
            "betas": torch.as_tensor(betas_np, device=device, dtype=torch.float32),
            "transl": torch.as_tensor(np.concatenate([r["transl"] for r in batch_records]), device=device, dtype=torch.float32),
            "left_hand_pose": torch.as_tensor(np.concatenate([r["left_hand_pose"] for r in batch_records]), device=device, dtype=torch.float32),
            "right_hand_pose": torch.as_tensor(np.concatenate([r["right_hand_pose"] for r in batch_records]), device=device, dtype=torch.float32),
            "jaw_pose": torch.as_tensor(np.concatenate([r["jaw_pose"] for r in batch_records]), device=device, dtype=torch.float32),
            "leye_pose": torch.as_tensor(np.concatenate([r["leye_pose"] for r in batch_records]), device=device, dtype=torch.float32),
            "reye_pose": torch.as_tensor(np.concatenate([r["reye_pose"] for r in batch_records]), device=device, dtype=torch.float32),
            "expression": torch.as_tensor(np.concatenate([r["expression"] for r in batch_records]), device=device, dtype=torch.float32),
        }

        with torch.no_grad(), torch.autocast(**autocast_kwargs):
            out = model(**tensors)

        vertices = out.vertices.detach().cpu().float().numpy()
        for row_idx, record in enumerate(batch_records):
            mesh = trimesh.Trimesh(vertices=vertices[row_idx], faces=faces, process=False)
            record["output_mesh_path"].parent.mkdir(parents=True, exist_ok=True)
            mesh.export(record["output_mesh_path"])
            results.append(
                {
                    "track_id": int(record["track_id"]),
                    "frame_idx": int(record["frame_idx"]),
                    "source_object_id": int(record["source_object_id"]),
                    "output_mesh_path": str(record["output_mesh_path"]),
                    "mesh": mesh,
                    "num_betas": num_betas,
                    "left_hand_source_shape": record["left_hand_source_shape"],
                    "right_hand_source_shape": record["right_hand_source_shape"],
                    "batch_size": len(batch_records),
                }
            )

    return {"results": results, "skipped_frames": skipped_frames}


def apply_sam_body4d_hands_to_transfer_frame(
    *,
    transfer_pkl_path,
    human_models,
    repo_root,
    output_mesh_path,
    frame_idx=60,
    track_id=1,
    start_frame=0,
    body_model_root=None,
    device=None,
):
    batch_result = apply_sam_body4d_hands_to_transfer_batch(
        transfer_records=[
            {
                "transfer_pkl_path": Path(transfer_pkl_path),
                "frame_idx": int(frame_idx),
                "track_id": int(track_id),
                "output_mesh_path": Path(output_mesh_path),
            }
        ],
        human_models=human_models,
        repo_root=repo_root,
        start_frame=start_frame,
        body_model_root=body_model_root,
        device=device,
        batch_size=1,
    )
    if not batch_result["results"]:
        skipped = batch_result["skipped_frames"][0][1] if batch_result["skipped_frames"] else "unknown error"
        raise ValueError(skipped)
    return batch_result["results"][0]
