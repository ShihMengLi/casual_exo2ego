import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch


def smplx_runtime_from_config(config, project_root: str) -> Dict[str, object]:
    cfg = config.get("mhr_2_smplx", {}) if config is not None else {}
    default_body_model_path = os.path.join(project_root, "body_models")
    body_model_path = cfg.get("body_model_path", cfg.get("asset_path", default_body_model_path))

    # Upstream used an assets path and stripped "/assets" before conversion.
    if str(body_model_path).endswith("/assets"):
        body_model_path = str(body_model_path)[: -len("/assets")]

    return {
        "smplx_export": bool(cfg.get("enable", False)),
        "body_model_path": str(body_model_path),
        "backend_env": str(cfg.get("backend_env", "mhr2smpl")),
        "backend_python": str(cfg.get("backend_python", "")),
        "export_meshes": bool(cfg.get("export_meshes", True)),
    }


def prepare_mhr_export_dir(output_dir: str, faces: np.ndarray) -> str:
    mhr_dir = os.path.join(output_dir, "mhr_params")
    os.makedirs(mhr_dir, exist_ok=True)
    np.save(os.path.join(mhr_dir, "mhr_faces.npy"), np.asarray(faces))
    return mhr_dir


def save_mhr_frame(output_dir: str, image_path: str, outputs) -> None:
    mhr_dir = os.path.join(output_dir, "mhr_params")
    os.makedirs(mhr_dir, exist_ok=True)
    frame_name = os.path.splitext(os.path.basename(image_path))[0]
    data = np.asarray(outputs if outputs is not None else [], dtype=object)
    np.savez_compressed(os.path.join(mhr_dir, f"{frame_name}_data.npz"), data=data)


def _require_smplx_models(body_model_path: str) -> None:
    smplx_dir = (
        os.path.join(body_model_path, "smplx")
        if os.path.isdir(os.path.join(body_model_path, "smplx"))
        else body_model_path
    )
    required = ["SMPLX_NEUTRAL.npz", "SMPLX_NEUTRAL.pkl"]
    missing = [name for name in required if not os.path.exists(os.path.join(smplx_dir, name))]
    if missing:
        raise FileNotFoundError(
            f"Missing SMPL-X model files in {smplx_dir}: {', '.join(missing)}"
        )


def run_mhr_to_smplx(
    output_dir: str,
    body_model_path: str,
    backend_env: str = "mhr2smpl",
    backend_python: str = "",
    project_root: str | None = None,
) -> str:
    _require_smplx_models(body_model_path)
    if project_root is None:
        project_root = str(Path(__file__).resolve().parents[1])

    mhr_dir = os.path.join(output_dir, "mhr_params")
    backend_script = os.path.join(project_root, "scripts", "mhr_smpl_conversion", "mhr2smpl.py")
    save_path = os.path.join(output_dir, "smplx_params.npz")
    if backend_python:
        cmd = [backend_python, backend_script]
    elif backend_env and backend_env.lower() not in {"current", "none"}:
        cmd = [
            "conda",
            "run",
            "--no-capture-output",
            "-n",
            backend_env,
            "python",
            backend_script,
        ]
    else:
        cmd = [sys.executable, backend_script]
    cmd.extend(
        [
            "--body_model_path",
            body_model_path,
            "--mhr_path",
            mhr_dir,
            "--mhr_faces_path",
            os.path.join(mhr_dir, "mhr_faces.npy"),
            "--save_path",
            save_path,
        ]
    )
    print("MHR -> SMPL-X:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    return save_path


def load_smplx_params(params_path: str, device: torch.device) -> Tuple[Dict[int, dict], Dict[int, list]]:
    data = np.load(params_path, allow_pickle=True)
    smplx_params: Dict[int, dict] = {}
    empty_ids: Dict[int, list] = {}

    for key in data.files:
        obj_id_raw, param_name = key.split("::", 1)
        obj_id = int(obj_id_raw)
        if param_name == "empty_ids":
            empty_ids[obj_id] = data[key].astype(np.int64).tolist()
            continue
        smplx_params.setdefault(obj_id, {})
        tensor = torch.from_numpy(data[key])
        if tensor.dtype != torch.float32:
            tensor = tensor.float()
        smplx_params[obj_id][param_name] = tensor.to(device)

    return smplx_params, empty_ids


def export_smplx_meshes(
    output_dir: str,
    body_model_path: str,
    frame_paths: Iterable[str],
    params_path: str | None = None,
    device: torch.device | None = None,
) -> str:
    import smplx
    import trimesh

    if params_path is None:
        params_path = os.path.join(output_dir, "smplx_params.npz")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frame_paths = list(frame_paths)
    smplx_params, empty_ids = load_smplx_params(params_path, device)
    smplx_dir = (
        os.path.join(body_model_path, "smplx")
        if os.path.isdir(os.path.join(body_model_path, "smplx"))
        else body_model_path
    )
    chunk_size = 128
    smpl_model = smplx.SMPLX(
        model_path=smplx_dir,
        gender="neutral",
        batch_size=min(chunk_size, max(len(frame_paths), 1)),
    ).to(device)

    mesh_root = os.path.join(output_dir, "smplx_4d_individual")
    vertices_to_save = {}
    os.makedirs(mesh_root, exist_ok=True)

    for obj_id, params in smplx_params.items():
        obj_dir = os.path.join(mesh_root, str(obj_id))
        os.makedirs(obj_dir, exist_ok=True)

        vertices_chunks = []
        num_frames = len(frame_paths)
        for start in range(0, num_frames, chunk_size):
            end = min(start + chunk_size, num_frames)
            chunk_params = {}
            for name, value in params.items():
                if value.shape[0] == num_frames:
                    chunk_params[name] = value[start:end]
                elif value.shape[0] == 1:
                    chunk_params[name] = value.expand(end - start, *value.shape[1:])
                else:
                    chunk_params[name] = value
            vertices_chunks.append(smpl_model(**chunk_params).vertices.detach().cpu().numpy())
        vertices = np.concatenate(vertices_chunks, axis=0)
        vertices_to_save[f"{obj_id}::vertices"] = vertices
        vertices_to_save[f"{obj_id}::empty_ids"] = np.asarray(empty_ids.get(obj_id, []), dtype=np.int64)

        for frame_idx, image_path in enumerate(frame_paths):
            frame_name = os.path.splitext(os.path.basename(image_path))[0]
            mesh = trimesh.Trimesh(vertices[frame_idx], smpl_model.faces, process=False)
            mesh.export(os.path.join(obj_dir, f"{frame_name}.ply"))

    np.savez_compressed(os.path.join(output_dir, "smplx_vertices.npz"), **vertices_to_save)
    return mesh_root
