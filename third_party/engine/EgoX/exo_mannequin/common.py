"""Input validation, compositing, and video I/O for exo mannequin renders."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLIP = "upenn_0317_Violin_3_8_2699_2747"
DEFAULT_PI3 = REPO_ROOT / "pi3/output_for_egoexo_data" / DEFAULT_CLIP
DEFAULT_MOTION = (
    REPO_ROOT
    / "mamma/output_for_egoexo_data_uniegomotion-clips/ma_3d/debug4_pi3/pi3_debug4_mamma"
    / DEFAULT_CLIP
)
DEFAULT_FACES = REPO_ROOT / "mamma/visualization/assets/smplx_faces.npy"


@dataclass
class Clip:
    root: Path
    vertices: np.ndarray
    faces: np.ndarray
    intrinsics: np.ndarray
    w2c: np.ndarray
    image_hw: tuple[int, int]
    mapping: dict

    @property
    def frames(self) -> int:
        return len(self.vertices)


def load_clip(pi3_dir: Path, motion_dir: Path, faces_path: Path, body_id: int) -> Clip:
    mapping = json.loads((pi3_dir / "undistort_depth_frame_view_mapping.json").read_text())
    with np.load(pi3_dir / mapping["camera_parameters_file"], allow_pickle=False) as data:
        if str(data["extrinsics_convention"]) != "world_to_camera":
            raise ValueError("Expected world_to_camera extrinsics.")
        if str(data["camera_coordinate_convention"]) != "opencv":
            raise ValueError("Expected OpenCV camera coordinates: x right, y down, z forward.")
        if str(data["clip_tag"]) != mapping["clip_tag"]:
            raise ValueError("Camera file and frame mapping describe different clips.")
        k = np.asarray(data["exo_intrinsics"], dtype=np.float32)
        w2c = np.asarray(data["exo_w2c"], dtype=np.float32)
        image_hw = tuple(int(x) for x in data["exo_image_hw"])
    with np.load(motion_dir / f"verts_joints_body_id-{body_id:02d}.npz", allow_pickle=False) as data:
        vertices = np.asarray(data["pred_vertices"], dtype=np.float32)
    faces = np.load(faces_path, allow_pickle=False)
    n, v = int(mapping["num_frames"]), int(mapping["num_views"])
    if n < 1 or v < 1:
        raise ValueError("Frame and view counts must be positive.")
    if vertices.ndim != 3 or vertices.shape[0] != n or vertices.shape[2] != 3 or not vertices.shape[1]:
        raise ValueError(f"Expected pred_vertices [{n},V,3], got {vertices.shape}.")
    if k.shape != (n, v, 3, 3) or w2c.shape != (n, v, 4, 4):
        raise ValueError(f"Camera shapes do not match mapping: K={k.shape}, w2c={w2c.shape}.")
    if len(image_hw) != 2 or min(image_hw) < 1:
        raise ValueError(f"Invalid image dimensions: {image_hw}.")
    if any(not np.isfinite(a).all() for a in (vertices, k, w2c)):
        raise ValueError("Mesh or camera arrays contain non-finite values.")
    if not np.allclose(w2c[..., 3, :], [0, 0, 0, 1]):
        raise ValueError("Extrinsics must be homogeneous 4x4 transforms.")
    if (k[..., 0, 0] <= 0).any() or (k[..., 1, 1] <= 0).any():
        raise ValueError("Focal lengths must be positive.")
    if not np.allclose(k[..., 2, :], [0, 0, 1]) or not np.allclose(k[..., 0, 1], 0) or not np.allclose(k[..., 1, 0], 0):
        raise ValueError("The renderer requires standard pinhole intrinsics with zero skew.")
    if faces.ndim != 2 or faces.shape[1] != 3 or not faces.size or faces.dtype.kind not in "iu":
        raise ValueError("Faces must be a nonempty integer array [F,3].")
    if faces.min() < 0 or faces.max() >= vertices.shape[1]:
        raise ValueError("Face vertex indices do not match the saved mesh.")
    if [f["exported_frame_index"] for f in mapping["frames"]] != list(range(n)):
        raise ValueError("Frame mapping must list every exported frame in order.")
    if sorted(view["view_index"] for view in mapping["views"]) != list(range(v)):
        raise ValueError("View mapping must contain each view exactly once.")
    if any(not 0 <= view["camera_parameters_view_index"] < v for view in mapping["views"]):
        raise ValueError("Camera view index is outside the calibration array.")
    fps = float(mapping["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Mapping FPS must be finite and positive.")
    return Clip(pi3_dir, vertices, faces.astype(np.int64), k, w2c, image_hw, mapping)


def project_vertices(vertices: np.ndarray, k: np.ndarray, w2c: np.ndarray):
    camera = vertices @ w2c[:3, :3].T + w2c[:3, 3]
    homogeneous = camera @ k.T
    xy = np.full((len(vertices), 2), np.nan, dtype=np.float32)
    front = camera[:, 2] > 0
    xy[front] = homogeneous[front, :2] / homogeneous[front, 2:3]
    return xy, camera[:, 2]


def composite(mesh_rgb, coverage, background_rgb, opacity=1.0):
    """Composite a black-background render, already premultiplied by coverage.

    Supersampled edge pixels already contain partial coverage. Multiplying the
    mesh by coverage again would make a dark outline around the silhouette.
    """
    alpha = coverage[..., None] * opacity
    return np.rint(
        mesh_rgb.astype(np.float32) * opacity
        + np.asarray(background_rgb, dtype=np.float32) * (1.0 - alpha)
    ).clip(0, 255).astype(np.uint8)


class SourceVideo:
    def __init__(self, path: Path, image_hw, expected_frames: int):
        self.cap = cv2.VideoCapture(str(path))
        self.path, self.image_hw = path, image_hw
        self.next_index = 0
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"Cannot open source video: {path}")
        count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count != expected_frames:
            self.cap.release()
            raise ValueError(f"{path}: expected {expected_frames} frames, found {count}.")

    def read(self, index: int):
        if index != self.next_index:
            if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise RuntimeError(f"Cannot seek {self.path} to exported frame {index}.")
        ok, bgr = self.cap.read()
        if not ok:
            raise RuntimeError(f"Cannot read exported frame {index} from {self.path}.")
        self.next_index = index + 1
        if bgr.shape[:2] != self.image_hw:
            raise ValueError(f"Video dimensions {bgr.shape[:2]} differ from calibration {self.image_hw}.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def close(self):
        self.cap.release()


class VideoWriter:
    """Encode RGB frames with ffmpeg; publish the MP4 only after successful close."""

    def __init__(self, path: Path, fps: float, image_hw):
        exe = shutil.which("ffmpeg")
        if exe is None:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        height, width = image_hw
        self.path, self.image_hw = path, image_hw
        self.temp = path.with_name(path.stem + ".partial.mp4")
        self.log = tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(
                [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
                 "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                 "-threads", "2", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(self.temp)],
                stdin=subprocess.PIPE, stderr=self.log,
            )
        except BaseException:
            self.log.close()
            raise

    def write(self, rgb):
        if rgb.shape != (*self.image_hw, 3) or rgb.dtype != np.uint8:
            raise ValueError("Video frames must be uint8 RGB at the calibrated resolution.")
        self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def close(self, *, success: bool):
        try:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
            code = self.proc.wait()
            self.log.seek(0)
            detail = self.log.read().decode(errors="replace")
            if success and code == 0:
                self.temp.replace(self.path)
            elif success:
                raise RuntimeError(f"ffmpeg failed for {self.path}: {detail}")
        finally:
            self.log.close()
            self.temp.unlink(missing_ok=True)


def write_rgb(path: Path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not write {path}.")
