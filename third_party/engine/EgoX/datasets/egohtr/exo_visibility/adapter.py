"""Read EgoHTR exports and reconstruct their original matrix-valued SMPL-X poses."""

import json
from pathlib import Path

import numpy as np

SCHEMA = "egohtr_100frame_world_smplx_v2"
PARAMETERS = {"betas": (10,), "body_pose": (21, 3, 3),
              "global_orient": (3, 3), "transl": (3,)}


def model_path(clip, model_dir):
    metadata = json.loads((clip / "metadata.json").read_text())
    gender = metadata["human_pose0"]["model_variant"]
    if gender not in ("male", "female", "neutral"):
        raise ValueError(f"Unsupported SMPL-X gender: {gender}")
    return model_dir / f"SMPLX_{gender.upper()}.npz"


def pinhole_directory(clip, view, pinhole_root):
    return Path(pinhole_root).resolve() / clip.parent.name / clip.name / view


def camera_files(clip, view, pinhole_root=None, *, camera_setting=None):
    if camera_setting not in (None, "pinhole_crop"):
        raise ValueError(f"Unsupported pinhole camera setting: {camera_setting}")
    if pinhole_root is None:
        if camera_setting is not None:
            raise ValueError("A pinhole camera setting requires pinhole_root")
        return [clip / f"{view}_extrinsics.txt", clip / f"{view}_distortion.json"]
    directory = pinhole_directory(clip, view, pinhole_root)
    metadata_path = directory.parent / "metadata.json"
    if camera_setting is not None:
        directory /= camera_setting
    return [metadata_path, directory / "report.json",
            directory / "intrinsics.txt", directory / "extrinsics.txt"]


def camera_validity(transforms, info, n, view):
    for key in ("camera_pose_valid", "source_rgb_frame_indices", "device_timestamps_ns", "rgb_time_errors_ns"):
        if len(info[key]) != n:
            raise ValueError(f"All {view} per-frame inputs must have length {n}")
    valid = np.asarray(info["camera_pose_valid"], dtype=bool) & np.isfinite(transforms).all(axis=(1, 2))
    rotations = transforms[valid, :3, :3]
    if (not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-5)
            or not np.allclose(transforms[valid, 3], [0, 0, 0, 1])):
        raise ValueError(f"Invalid {view} world-to-camera rigid transforms")
    return valid


def load_pinhole_camera(clip, view, metadata, pinhole_root, *, camera_setting=None):
    """Use the prepared view's K, world-to-camera poses and output rectangle."""
    paths = camera_files(clip, view, pinhole_root, camera_setting=camera_setting)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing prepared pinhole camera file: {path}; run pinhole rectification first")
    prepared = json.loads(paths[0].read_text())
    if (prepared.get("schema") != "egohtr_pinhole_rectification_v1" or not prepared.get("complete")
            or Path(prepared.get("source_clip", "")).resolve() != clip.resolve()):
        raise ValueError(f"Expected completed pinhole rectification for {clip}: {paths[0]}")
    for key in ("num_frames", "fps", "source_frame_ids", "timestamps_ns", "world_frame", "length_unit", "extrinsics"):
        if prepared.get(key) != metadata.get(key):
            raise ValueError(f"Pinhole {key} disagrees with source metadata: {paths[0]}")
    info = metadata["views"].get(view)
    if info is None or view not in prepared.get("views", {}):
        raise ValueError(f"View {view} is not in the source/pinhole export")
    report = json.loads(paths[1].read_text())
    if report.get("camera_model") != "pinhole":
        raise ValueError(f"Inconsistent pinhole view report: {paths[1]}")
    if camera_setting is None:
        if report != prepared["views"][view]:
            raise ValueError(f"Inconsistent pinhole view report: {paths[1]}")
    else:
        setting = prepared["views"][view].get("camera_settings", {}).get(camera_setting, {})
        expected = {"report": f"{camera_setting}/report.json", "camera_model": "pinhole",
                    "image_size_wh": report.get("output_image_size_wh"),
                    "valid_output_fraction": report.get("valid_output_fraction")}
        if (report.get("camera_setting") != camera_setting
                or any(setting.get(key) != value for key, value in expected.items())):
            raise ValueError(f"Inconsistent pinhole camera setting: {paths[1]}")
    size = report["output_image_size_wh"]
    if (len(size) != 2 or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in size)
            or report.get("valid_output_fraction") != 1.0):
        raise ValueError(f"Expected a fully supported pinhole image rectangle: {paths[1]}")
    n = metadata["num_frames"]
    intrinsics = np.loadtxt(paths[2]).reshape(n, 3, 3)
    if (not np.isfinite(intrinsics).all() or np.any(intrinsics[:, [0, 1], [0, 1]] <= 0)
            or not np.allclose(intrinsics[:, 2], [0, 0, 1])
            or not np.allclose(intrinsics, report["intrinsics"], rtol=0, atol=1e-8)):
        raise ValueError(f"Invalid or inconsistent {view} pinhole intrinsics")
    transforms = np.loadtxt(paths[3]).reshape(n, 4, 4)
    valid = camera_validity(transforms, info, n, view)
    calibration = [{"model": "pinhole", "intrinsics": K, "image_size_wh": size} for K in intrinsics]
    return {"info": info, "valid": valid, "missing": False,
            "transforms": transforms, "calibration": calibration, "report": report}


def load_camera(clip, view, metadata, optional=False, pinhole_root=None, *, camera_setting=None):
    if pinhole_root is not None:
        return load_pinhole_camera(clip, view, metadata, pinhole_root, camera_setting=camera_setting)
    if camera_setting is not None:
        raise ValueError("A pinhole camera setting requires pinhole_root")
    n = metadata["num_frames"]
    info = metadata["views"].get(view)
    paths = [clip / f"{view}_extrinsics.txt", clip / f"{view}_distortion.json"]
    if optional and (info is None or not all(p.is_file() for p in paths)):
        return {"info": info, "valid": np.zeros(n, bool), "missing": True}
    if info is None:
        raise ValueError(f"View {view} is not in the export")
    transforms = np.loadtxt(paths[0]).reshape(n, 4, 4)
    distortion = json.loads(paths[1].read_text())
    if distortion.get("model") != "FISHEYE624":
        raise ValueError(f"Expected EgoHTR FISHEYE624 calibration for {view}")
    frames = distortion["frames"]
    for values in (frames, info["camera_pose_valid"], info["source_rgb_frame_indices"],
                   info["device_timestamps_ns"], info["rgb_time_errors_ns"]):
        if len(values) != n:
            raise ValueError(f"All {view} per-frame inputs must have length {n}")
    size = distortion["image_size_wh"]
    if size != info["image_size_wh"] or len(size) != 2 or min(size) <= 0:
        raise ValueError(f"{view} calibration and exported image sizes disagree")
    if [row["source_frame_id"] for row in frames] != metadata["source_frame_ids"]:
        raise ValueError(f"{view} calibration frame IDs disagree with metadata")
    calibration = []
    for row in frames:
        params = np.asarray(row["projection_params"])
        if params.shape != (15,) or not np.isfinite(params).all() or params[0] <= 0:
            raise ValueError(f"Invalid {view} FISHEYE624 parameters")
        calibration.append({**row, "image_size_wh": size,
                            "valid_radius_px": distortion["valid_radius_px"],
                            "max_solid_angle_rad": distortion["max_solid_angle_rad"]})
    for key in ("valid_radius_px", "max_solid_angle_rad"):
        if not np.isfinite(distortion[key]) or distortion[key] <= 0:
            raise ValueError(f"Invalid {view} {key}")
    valid = camera_validity(transforms, info, n, view)
    return {"info": info, "valid": valid, "missing": False,
            "transforms": transforms, "calibration": calibration}


def load_inputs(clip, view, pinhole_root=None, *, camera_setting=None):
    metadata = json.loads((clip / "metadata.json").read_text())
    if metadata.get("schema") != SCHEMA or metadata.get("camera_model") != "FISHEYE624":
        raise ValueError(f"Expected an EgoHTR v2 FISHEYE624 export: {clip}; pinhole v1 exports are unsupported")
    if (not metadata.get("complete") or metadata.get("extrinsics") != "world_to_camera"
            or metadata.get("length_unit") != "meter"):
        raise ValueError(f"Expected a completed world-to-camera export in meters: {clip}")
    n, fps = metadata["num_frames"], float(metadata["fps"])
    if n < 1 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Frame count and FPS must be positive")
    with np.load(clip / "human_pose0.npz", allow_pickle=False) as data:
        human = {key: data[key] for key in data.files}
    for key, shape in PARAMETERS.items():
        if human[f"smplx_{key}"].shape != (n, *shape):
            raise ValueError(f"Unexpected smplx_{key} shape")
    for key, shape in {"smplx_joints_world": (n, 127, 3), "smplx_joints_valid": (n, 127),
                       "smplx_valid": (n,), "source_frame_ids": (n,), "timestamps_ns": (n,)}.items():
        if human[key].shape != shape:
            raise ValueError(f"Unexpected {key} shape")
    if (str(human["model_type"]) != "SMPL-X" or str(human["coordinate_system"]) != "world"
            or not bool(human["flat_hand_mean"])
            or str(human["gender"]) != metadata["human_pose0"]["model_variant"]):
        raise ValueError("Body model convention or gender disagrees with the export")
    times = human["timestamps_ns"]
    if np.any(np.diff(times) <= 0) or not np.array_equal(times, metadata["timestamps_ns"]):
        raise ValueError("Body and metadata timestamps must match and increase")
    if (not np.array_equal(human["source_frame_ids"], metadata["source_frame_ids"])
            or np.any(np.diff(human["source_frame_ids"]) <= 0)):
        raise ValueError("Body and metadata source frame IDs must match and increase")
    valid = human["smplx_valid"].astype(bool).copy()
    for key in PARAMETERS:
        valid &= np.isfinite(human[f"smplx_{key}"]).reshape(n, -1).all(axis=1)
    return metadata, human, valid, load_camera(clip, view, metadata, pinhole_root=pinhole_root,
                                             camera_setting=camera_setting)


class BodyModel:
    def __init__(self, path, config, device="cpu"):
        import smplx
        import torch

        torch.set_num_threads(config["torch_threads"])
        self.path = Path(path)
        self.gender = self.path.stem.removeprefix("SMPLX_").lower()
        self.torch, self.device = torch, device
        self.model = smplx.SMPLXLayer(str(path), gender=self.gender, ext="npz", use_pca=False,
                                     flat_hand_mean=True, use_face_contour=False).eval().to(device)
        self.faces = np.asarray(self.model.faces)

    def reconstruct(self, human, indices):
        if str(human["gender"]) != self.gender or not np.array_equal(human["smplx_faces"], self.faces):
            raise ValueError("SMPL-X gender or mesh topology disagrees with the export")
        inputs = {key: self.torch.as_tensor(human[f"smplx_{key}"][indices], dtype=self.torch.float32,
                                          device=self.device) for key in PARAMETERS}
        inputs["global_orient"] = inputs["global_orient"][:, None]
        with self.torch.inference_mode():
            result = self.model(**inputs)
        vertices, joints = result.vertices.cpu().numpy(), result.joints.cpu().numpy()
        valid = human["smplx_joints_valid"][indices].astype(bool)
        if not np.allclose(joints[valid], human["smplx_joints_world"][indices][valid], atol=5e-4, rtol=0):
            raise ValueError("Reconstructed joints differ from the export; use its original SMPL-X model")
        if not np.isfinite(vertices).all() or not np.isfinite(joints).all():
            raise ValueError("SMPL-X reconstruction produced nonfinite geometry")
        return vertices, joints
