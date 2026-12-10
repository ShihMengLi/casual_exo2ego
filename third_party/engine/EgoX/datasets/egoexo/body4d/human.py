"""Compact SMPL-X parameters on disk; full geometry only when needed."""

import numpy as np

from EgoX.datasets.demo.pi3x_body4d_josh.common import load_npz, save_npz
from EgoX.datasets.egohtr.smplx_rendering.render import sha256

STORAGE_FORMAT = "smplx_parameters_v1"
MODEL_FILE = "smplx/SMPLX_NEUTRAL.npz"
MODEL_CONVENTION = "SMPL-X neutral, use_pca=False, flat_hand_mean=True"
GEOMETRY_KEYS = {"vertices", "joints", "faces", "head_rotation"}


def parameters(data):
    params = {key[6:]: np.asarray(value) for key, value in data.items() if key.startswith("param_")}
    widths = dict(global_orient=3, transl=3, body_pose=63, left_hand_pose=45, right_hand_pose=45,
                  jaw_pose=3, leye_pose=3, reye_pose=3)
    n = len(data["frame_indices"])
    if n < 1:
        raise ValueError("SMPL-X parameters need at least one frame")
    for name in ("jaw_pose", "leye_pose", "reye_pose"):
        params.setdefault(name, np.zeros((n, 3), np.float32))
    for name in (*widths, "betas", "expression"):
        value = params.get(name)
        if (value is None or value.ndim != 2 or value.shape[0] != n or value.shape[1] < 1
                or (name in widths and value.shape[1] != widths[name]) or not np.isfinite(value).all()):
            raise ValueError(f"Invalid or missing SMPL-X parameter: {name}")
    return params


def save_human(path, data, body_model_root, *, resources=None):
    """Keep original float32 parameters and metadata, without derived arrays."""
    params = parameters(data)
    compact = {key: value for key, value in data.items() if key not in GEOMETRY_KEYS}
    compact.update({f"param_{key}": value for key, value in params.items()})
    compact.update(storage_format=STORAGE_FORMAT, model_file=MODEL_FILE,
                   model_convention=MODEL_CONVENTION,
                   model_sha256=(sha256 if resources is None else resources.model_sha256)(body_model_root / MODEL_FILE))
    save_npz(path, **compact)


def reconstruct(data, body_model_root, *, device="cpu", batch_size=8, resources=None):
    """Rebuild mesh, joints and head axes using the shared neutral model."""
    import torch
    import smplx
    from EgoX.datasets.demo.ego_projection.camera import eye_cameras

    if batch_size < 1:
        raise ValueError("SMPL-X batch size must be positive")
    if "storage_format" in data:
        if (str(data["storage_format"]) != STORAGE_FORMAT or str(data.get("model_file")) != MODEL_FILE
                or str(data.get("model_convention")) != MODEL_CONVENTION):
            raise ValueError("Unsupported SMPL-X storage format or model convention")
        digest = (sha256 if resources is None else resources.model_sha256)(body_model_root / MODEL_FILE)
        if str(data.get("model_sha256")) != digest:
            raise ValueError("SMPL-X model differs from the model used for inference")
    params = parameters(data)
    n = len(data["frame_indices"])
    if resources is None:
        model = smplx.SMPLX(str(body_model_root / "smplx"), gender="neutral", use_pca=False,
                            flat_hand_mean=True, num_betas=params["betas"].shape[1],
                            num_expression_coeffs=params["expression"].shape[1]).to(device).eval()
    else:
        model = resources.smplx(body_model_root, device=device, num_betas=params["betas"].shape[1],
                                num_expression_coeffs=params["expression"].shape[1])
    vertices, joints = [], []
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.inference_mode(), torch.autocast(torch.device(device).type, enabled=False):
            for start in range(0, n, batch_size):
                result = model(**{key: torch.as_tensor(value[start:start+batch_size], device=device)
                                  for key, value in params.items()})
                vertices.append(result.vertices.cpu().numpy())
                joints.append(result.joints.cpu().numpy())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    vertices, joints = np.concatenate(vertices), np.concatenate(joints)
    # Undo eye_cameras' OpenCV conversion to recover anatomical head axes.
    head = eye_cameras(dict(params, joints=joints), model.parents.cpu().numpy())[:, :3, :3] @ np.diag([-1., -1., 1.])
    return dict(data, **{f"param_{key}": value for key, value in params.items()},
                vertices=vertices, joints=joints, faces=model.faces, head_rotation=head)


def load_human(path, body_model_root, *, device="cpu", batch_size=8, resources=None):
    data = load_npz(path)
    if "storage_format" not in data and GEOMETRY_KEYS <= data.keys():
        return data  # Older full-geometry archives remain readable.
    if "storage_format" not in data:
        raise ValueError("Missing SMPL-X storage format or legacy geometry")
    return reconstruct(data, body_model_root, device=device, batch_size=batch_size, resources=resources)
