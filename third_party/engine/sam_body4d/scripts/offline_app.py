import os
ROOT = os.path.dirname(os.path.dirname(__file__))

import uuid
from datetime import datetime

def gen_id():
    t = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    u = uuid.uuid4().hex[:8]
    return f"{t}_{u}"

import argparse
import time
import cv2
import glob
import numpy as np
import torch.nn.functional as F
import torchvision
from PIL import Image
from tqdm import tqdm
from omegaconf import OmegaConf

from sam_body4d.utils import draw_point_marker, mask_painter, images_to_mp4, DAVIS_PALETTE, is_super_long_or_wide, keep_largest_component, is_skinny_mask, bbox_from_mask, gpu_profile, resize_mask_with_unique_label

from sam_body4d.models.sam_3d_body.sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from sam_body4d.models.sam_3d_body.notebook.utils import process_image_with_mask
# Diffusion-VAS is optional; imported only when completion is enabled.
from sam_body4d.third_party.MHR.tools.mhr_smpl_conversion import Conversion
import smplx
from types import SimpleNamespace

# from sam_body4d.utils.smplx_export import (
#     export_smplx_meshes,
#     prepare_mhr_export_dir,
#     run_mhr_to_smplx,
#     save_mhr_frame,
#     smplx_runtime_from_config,
# )

import torch
# select the device for computation
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"using device: {device}")
if device.type == "cuda":
    # use bfloat16 for the entire notebook
    # torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
elif device.type == "mps":
    print(
        "\nSupport for MPS devices is preliminary. SAM 3 is trained with CUDA and might "
        "give numerically different outputs and sometimes degraded performance on MPS. "
        "See e.g. https://github.com/pytorch/pytorch/issues/84936 for a discussion."
    )


class MeshOnlyMHRModel(torch.nn.Module):
    """Minimal MHR topology wrapper for MHR-vertex to SMPL-X fitting."""

    def __init__(self, faces, vertices):
        super().__init__()
        self.character = SimpleNamespace(
            mesh=SimpleNamespace(
                faces=np.asarray(faces, dtype=np.int64),
                vertices=np.asarray(vertices, dtype=np.float32),
            )
        )

    def to(self, device):
        return self


def mhr_vertices_from_sam3d_output(person_output):
    vertices = np.asarray(person_output["pred_vertices"], dtype=np.float32).copy()
    vertices += np.asarray(person_output["pred_cam_t"], dtype=np.float32)
    return vertices * 100.0  # Conversion expects MHR vertices in centimeters.


def focal_length_from_sam3d_output(person_output):
    focal_length = person_output["focal_length"]
    if isinstance(focal_length, torch.Tensor):
        focal_length = focal_length.detach().cpu().numpy()
    return np.asarray(focal_length, dtype=np.float32)


def fill_missing_mhr_vertices(vertices_by_frame):
    filled = list(vertices_by_frame)
    valid_ids = [idx for idx, vertices in enumerate(filled) if vertices is not None]
    if len(valid_ids) == 0:
        return None, list(range(len(filled)))

    first_valid = valid_ids[0]
    for idx in range(0, first_valid):
        filled[idx] = filled[first_valid]

    previous = filled[first_valid]
    for idx in range(first_valid + 1, len(filled)):
        if filled[idx] is None:
            filled[idx] = previous
        else:
            previous = filled[idx]

    empty_ids = [idx for idx, vertices in enumerate(vertices_by_frame) if vertices is None]
    return np.stack(filled, axis=0), empty_ids


def build_sam3_from_config(cfg):
    """
    Construct and return your SAM-3 model from config.
    You replace this with your real init code.
    """
    from sam_body4d.models.sam3.sam3.model_builder import build_sam3_video_model

    sam3_model = build_sam3_video_model(checkpoint_path=cfg.sam3['ckpt_path'])
    predictor = sam3_model.tracker
    predictor.backbone = sam3_model.detector.backbone

    return sam3_model, predictor


def read_frame_at(path: str, idx: int):
    """Read a specific frame (by index) from a video file."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame)


def build_sam3_3d_body_config(cfg):
    mhr_path = cfg.sam_3d_body['mhr_path']
    fov_path = cfg.sam_3d_body['fov_path']
    detector_path = cfg.sam_3d_body['detector_path']
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model, model_cfg = load_sam_3d_body(
        cfg.sam_3d_body['ckpt_path'], device=device, mhr_path=mhr_path
    )
    
    human_detector, human_segmentor, fov_estimator = None, None, None
    from sam_body4d.models.sam_3d_body.tools.build_fov_estimator import FOVEstimator
    fov_estimator = FOVEstimator(name='moge2', device=device, path=fov_path)
    from sam_body4d.models.sam_3d_body.tools.build_detector import HumanDetector
    human_detector = HumanDetector(name="vitdet", device=device, path=detector_path)

    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=human_detector,
        human_segmentor=human_segmentor,
        fov_estimator=fov_estimator,
    )

    return estimator


def build_diffusion_vas_config(cfg):
    from sam_body4d.models.diffusion_vas.demo import init_amodal_segmentation_model, init_rgb_model, init_depth_model, load_and_transform_masks, load_and_transform_rgbs, rgb_to_depth
    model_path_mask = cfg.completion['model_path_mask']
    model_path_rgb = cfg.completion['model_path_rgb']
    depth_encoder = cfg.completion['depth_encoder']
    model_path_depth = cfg.completion['model_path_depth']
    max_occ_len = min(cfg.completion['max_occ_len'], cfg.sam_3d_body['batch_size'])

    generator = torch.manual_seed(23)

    pipeline_mask = init_amodal_segmentation_model(model_path_mask)
    pipeline_rgb = init_rgb_model(model_path_rgb)
    depth_model = init_depth_model(model_path_depth, depth_encoder)

    return pipeline_mask, pipeline_rgb, depth_model, max_occ_len, generator


class OfflineApp:
    def __init__(self, config_path: str = os.path.join(ROOT, "configs", "body4d.yaml")):
        """Initialize CONFIG, SAM3_MODEL, and global RUNTIME dict."""
        self.CONFIG = OmegaConf.load(config_path)
        self.sam3_model, self.predictor = build_sam3_from_config(self.CONFIG)
        self.sam3_3d_body_model = build_sam3_3d_body_config(self.CONFIG)

        if self.CONFIG.completion.get('enable', False):
            self.pipeline_mask, self.pipeline_rgb, self.depth_model, self.max_occ_len, self.generator = build_diffusion_vas_config(self.CONFIG)
        else:
            self.pipeline_mask, self.pipeline_rgb, self.depth_model, self.max_occ_len, self.generator = None, None, None, None, None
        
        self.RUNTIME = {}  # clear any old state
        self.OUTPUT_DIR = os.path.join(self.CONFIG.runtime['output_dir'], gen_id())
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        self.RUNTIME['batch_size'] = self.CONFIG.sam_3d_body.get('batch_size', 1)
        self.RUNTIME['detection_resolution'] = self.CONFIG.completion.get('detection_resolution', [256, 512])
        self.RUNTIME['completion_resolution'] = self.CONFIG.completion.get('completion_resolution', [512, 1024])
        self.RUNTIME['smpl_export'] = self.CONFIG.runtime.get('smpl_export', False)
        smplx_cfg = self.CONFIG.get("mhr_2_smplx", {})
        self.RUNTIME['smplx_export'] = bool(smplx_cfg.get('enable', False))
        self.RUNTIME['smplx_body_model_path'] = str(
            smplx_cfg.get('body_model_path', os.path.join(ROOT, "body_models"))
        )
        self.RUNTIME['smplx_export_meshes'] = bool(smplx_cfg.get('export_meshes', True))
        # self.RUNTIME.update(smplx_runtime_from_config(self.CONFIG, ROOT))
        self.RUNTIME['bboxes'] = None

    def create_smplx_converter(self, first_mhr_vertices, num_frames):
        """Build static conversion resources; batch adapters may override to reuse them."""
        body_model_path = self.RUNTIME['smplx_body_model_path']
        smplx_model_path = (
            os.path.join(body_model_path, "smplx")
            if os.path.isdir(os.path.join(body_model_path, "smplx"))
            else body_model_path
        )
        if not os.path.exists(os.path.join(smplx_model_path, "SMPLX_NEUTRAL.npz")):
            raise FileNotFoundError(f"SMPL-X neutral model not found in: {smplx_model_path}")

        smplx_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        smplx_model = smplx.SMPLX(
            model_path=smplx_model_path,
            gender="neutral",
            use_pca=False,
            flat_hand_mean=True,
        ).to(smplx_device)

        mhr_model = MeshOnlyMHRModel(self.sam3_3d_body_model.faces, first_mhr_vertices)
        converter = Conversion(
            mhr_model=mhr_model,
            smpl_model=smplx_model,
            method="pytorch",
            batch_size=min(256, max(num_frames, 1)),
        )
        return smplx_model, converter

    def convert_smplx_from_mhr_vertices(self, mhr_vertices_by_obj, frame_paths):
        smplx_outputs_by_obj = {}
        first_mhr_vertices = None
        prepared_by_obj = {}

        for obj_id, vertices_by_frame in mhr_vertices_by_obj.items():
            mhr_vertices, empty_ids = fill_missing_mhr_vertices(vertices_by_frame)
            if mhr_vertices is None:
                print(f"[WARN] Skipping SMPL-X conversion for object {obj_id}: no MHR vertices.")
                continue
            prepared_by_obj[obj_id] = (mhr_vertices, empty_ids)
            if first_mhr_vertices is None:
                first_mhr_vertices = mhr_vertices[0]

        if first_mhr_vertices is None:
            print("[WARN] Skipping SMPL-X conversion: no MHR vertices were collected.")
            return None

        smplx_model, converter = self.create_smplx_converter(first_mhr_vertices, len(frame_paths))

        for obj_id, (mhr_vertices, empty_ids) in prepared_by_obj.items():
            result = converter.convert_mhr2smpl(
                mhr_vertices=mhr_vertices,
                single_identity=True,
                is_tracking=False,
                return_smpl_meshes=False,
                return_smpl_parameters=True,
                return_smpl_vertices=True,
                return_fitting_errors=True,
                batch_size=256,
            )
            obj_id = int(obj_id)
            # Save for debugging, remember to remove !
            """
            # Visualize the MHR vertices and SMPL-X vertices for debugging, remember to remove!
            from sam_body4d.models.sam_3d_body.sam_3d_body.visualization.renderer import Renderer
            from sam_body4d.utils.painter import color_list

            img = torchvision.io.read_image(frame_paths[0]).permute(1, 2, 0).numpy().copy()
            verts_cam = np.asarray(result.result_vertices[0], dtype=np.float32)

            fx = fy = 1012.2021
            cx = img.shape[1] / 2.0
            cy = img.shape[0] / 2.0

            z = verts_cam[:, 2]
            valid = z > 1e-6

            u = fx * (verts_cam[:, 0] / z) + cx
            v = fy * (verts_cam[:, 1] / z) + cy

            u = u[valid].astype(np.int32)
            v = v[valid].astype(np.int32)

            in_img = (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
            u = u[in_img]
            v = v[in_img]

            overlay = img.copy()
            for x, y in zip(u, v):
                cv2.circle(overlay, (x, y), 1, color_list[obj_id + 4], -1)
            """
            for name, value in result.result_parameters.items():
                if isinstance(value, torch.Tensor):
                    value = value.detach().cpu().numpy()
                obj_smplx_output = smplx_outputs_by_obj.setdefault(obj_id, {})
                obj_smplx_output.setdefault("parameters", {})[name] = np.asarray(value)

            obj_smplx_output = smplx_outputs_by_obj.setdefault(obj_id, {})
            obj_smplx_output["vertices"] = np.asarray(result.result_vertices)
            obj_smplx_output["empty_ids"] = np.asarray(empty_ids, dtype=np.int64)
            if result.result_errors is not None:
                obj_smplx_output["fitting_errors"] = np.asarray(result.result_errors)

        return {
            "faces": np.asarray(smplx_model.faces),
            "objects": smplx_outputs_by_obj,
        }

    def build_mhr_return(self, mhr_vertices_by_obj, focal_lengths_by_obj, frame_paths):
        mhr_outputs_by_obj = {}
        for obj_id, vertices_by_frame in mhr_vertices_by_obj.items():
            mhr_vertices, empty_ids = fill_missing_mhr_vertices(vertices_by_frame)
            if mhr_vertices is None:
                print(f"[WARN] Skipping MHR return for object {obj_id}: no MHR vertices.")
                continue
            focal_lengths, _ = fill_missing_mhr_vertices(focal_lengths_by_obj.get(obj_id, [None] * len(frame_paths)))
            mhr_outputs_by_obj[int(obj_id)] = {
                "vertices_cm": mhr_vertices,
                "focal_lengths": focal_lengths,
                "empty_ids": np.asarray(empty_ids, dtype=np.int64),
            }

        return {
            "faces": np.asarray(self.sam3_3d_body_model.faces),
            "frame_paths": list(frame_paths),
            "objects": mhr_outputs_by_obj,
        }

    def on_mask_generation(
        self,
        video_path: str = None,
        start_frame_idx: int = 0,
        max_frame_num_to_track: int = 1800,
        save_outputs: bool = True,
    ):
        """
        Mask generation across the video.
        Currently runs SAM-3 propagation and renders a mask video.
        """
        print("[DEBUG] Mask Generation button clicked.")

        # run propagation throughout the video and collect the results in a dict
        video_segments = {}  # video_segments contains the per-frame segmentation results
        for frame_idx, obj_ids, low_res_masks, video_res_masks, obj_scores, iou_scores in self.predictor.propagate_in_video(
            self.RUNTIME['inference_state'],
            start_frame_idx=0,
            max_frame_num_to_track=max_frame_num_to_track,
            reverse=False,
            propagate_preflight=True,
        ):
            video_segments[frame_idx] = {
                out_obj_id: (video_res_masks[i] > 0.0).cpu().numpy()
                for i, out_obj_id in enumerate(self.RUNTIME['out_obj_ids'])
            } 

        # render the segmentation results every few frames
        vis_frame_stride = 1
        out_h = self.RUNTIME['inference_state']['video_height']
        out_w = self.RUNTIME['inference_state']['video_width']
        # img_to_video = []

        IMAGE_PATH = os.path.join(self.OUTPUT_DIR, 'images') # for sam3-3d-body
        MASKS_PATH = os.path.join(self.OUTPUT_DIR, 'masks')  # for sam3-3d-body
        if save_outputs:
            os.makedirs(IMAGE_PATH, exist_ok=True)
            os.makedirs(MASKS_PATH, exist_ok=True)

        generated_images = []
        generated_masks = []
        image_paths = []
        mask_paths = []
        frame_indices = []

        for out_frame_idx in range(0, len(video_segments), vis_frame_stride):
            img = self.RUNTIME['inference_state']['images'][out_frame_idx].detach().float().cpu()
            img = (img + 1) / 2
            img = img.clamp(0, 1)
            img = F.interpolate(
                img.unsqueeze(0),
                size=(out_h, out_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            img = img.permute(1, 2, 0)
            img = (img.numpy() * 255).astype("uint8")
            img_pil = Image.fromarray(img).convert('RGB')
            msk = np.zeros_like(img[:, :, 0])
            for out_obj_id, out_mask in video_segments[out_frame_idx].items():
                mask = (out_mask[0] > 0).astype(np.uint8) * 255
                # img = mask_painter(img, mask, mask_color=4 + out_obj_id)
                msk[mask == 255] = out_obj_id
            # img_to_video.append(img)

            frame_index = out_frame_idx + start_frame_idx
            generated_images.append(img)
            generated_masks.append(msk)
            frame_indices.append(frame_index)

            if save_outputs:
                image_path = os.path.join(IMAGE_PATH, f"{frame_index:08d}.jpg")
                mask_path = os.path.join(MASKS_PATH, f"{frame_index:08d}.png")
                msk_pil = Image.fromarray(msk).convert('P')
                msk_pil.putpalette(DAVIS_PALETTE)
                img_pil.save(image_path)
                msk_pil.save(mask_path)
                image_paths.append(image_path)
                mask_paths.append(mask_path)

        out_video_path = os.path.join(self.OUTPUT_DIR, f"video_mask_{time.time():.0f}.mp4")
        # images_to_mp4(img_to_video, out_video_path, fps=self.RUNTIME['video_fps'])

        result = {
            "video_path": out_video_path,
            "images": generated_images,
            "masks": generated_masks,
            "image_paths": image_paths,
            "mask_paths": mask_paths,
            "frame_indices": frame_indices,
            "saved": save_outputs,
        }
        self.RUNTIME["mask_generation"] = result
        return result

    @staticmethod
    def _image_size(image_or_path):
        if isinstance(image_or_path, (str, os.PathLike)):
            return Image.open(image_or_path).size
        image = np.asarray(image_or_path)
        return image.shape[1], image.shape[0]

    @staticmethod
    def _camera_intrinsics_from_fov(width, height, fov_degrees, fov_axis="horizontal"):
        fov_degrees = float(fov_degrees)
        if not 0.0 < fov_degrees < 180.0:
            raise ValueError(f"fov_degrees must be in (0, 180), got {fov_degrees}")

        if fov_axis == "horizontal":
            image_extent = float(width)
        elif fov_axis == "vertical":
            image_extent = float(height)
        elif fov_axis == "diagonal":
            image_extent = float((width ** 2 + height ** 2) ** 0.5)
        else:
            raise ValueError(f"fov_axis must be 'horizontal', 'vertical', or 'diagonal', got {fov_axis!r}")

        focal = image_extent / (2.0 * np.tan(np.deg2rad(fov_degrees) / 2.0))
        return np.array(
            [
                [focal, 0.0, width / 2.0],
                [0.0, focal, height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _slice_cam_int(cam_int, start, end):
        if cam_int is None:
            return None
        if isinstance(cam_int, (list, tuple)):
            return list(cam_int[start:end]) if len(cam_int) > 1 else cam_int
        if isinstance(cam_int, torch.Tensor):
            return cam_int[start:end] if cam_int.ndim == 3 and cam_int.shape[0] > 1 else cam_int
        cam_int_array = np.asarray(cam_int)
        return cam_int_array[start:end] if cam_int_array.ndim == 3 and cam_int_array.shape[0] > 1 else cam_int_array

    def on_4d_generation(self, video_path: str=None, mask_data=None, cam_int=None, fov_degrees=None, fov_axis="horizontal"):
        """
        Placeholder for 4D generation.
        Later:
        - run sam3_3d_body_model on per-frame images + masks
        - render 4D visualization video
        For now, just log and return None.

        Args:
            cam_int: Optional camera intrinsics, either one (3, 3) matrix or
                per-frame (N, 3, 3) matrices. Supplying this skips MoGe FOV
                estimation.
            fov_degrees: Optional scalar or per-frame FOV in degrees. Used to
                construct cam_int when cam_int is not provided.
            fov_axis: Which image extent the FOV refers to: "horizontal",
                "vertical", or "diagonal".
        """
        print("[DEBUG] 4D Generation button clicked.")

        IMAGE_PATH = os.path.join(self.OUTPUT_DIR, 'images') # for sam3-3d-body
        MASKS_PATH = os.path.join(self.OUTPUT_DIR, 'masks')  # for sam3-3d-body
        image_extensions = [
            "*.jpg",
            "*.jpeg",
            "*.png",
            "*.gif",
            "*.bmp",
            "*.tiff",
            "*.webp",
        ]
        mask_data = mask_data or self.RUNTIME.get("mask_generation")
        if mask_data is not None:
            images_list = mask_data.get("image_paths") or mask_data.get("images") or []
            masks_list = mask_data.get("mask_paths") or mask_data.get("masks") or []
        else:
            images_list = sorted(
                [
                    image
                    for ext in image_extensions
                    for image in glob.glob(os.path.join(IMAGE_PATH, ext))
                ]
            )
            masks_list = sorted(
                [
                    image
                    for ext in image_extensions
                    for image in glob.glob(os.path.join(MASKS_PATH, ext))
                ]
            )

        batch_size = self.RUNTIME['batch_size']
        n = len(images_list)
        if n == 0 or len(masks_list) == 0:
            raise RuntimeError("No generated images/masks found. Run on_mask_generation first.")
        if n != len(masks_list):
            raise RuntimeError(f"Image/mask count mismatch: {n} images, {len(masks_list)} masks.")
        if cam_int is not None and fov_degrees is not None:
            raise ValueError("Pass either cam_int or fov_degrees, not both.")
        if cam_int is not None:
            print("Using provided camera intrinsics; skipping FOV estimator.")
        elif fov_degrees is not None:
            print(f"Using provided {fov_axis} FOV; skipping FOV estimator.")
            fov_values = fov_degrees
            is_sequence_fov = isinstance(fov_values, (list, tuple, np.ndarray)) and np.asarray(fov_values).ndim > 0
            if is_sequence_fov and len(fov_values) != n:
                raise ValueError(f"Expected {n} fov_degrees values, got {len(fov_values)}.")
            cam_int = []
            for frame_idx, image_item in enumerate(images_list):
                W, H = self._image_size(image_item)
                frame_fov = fov_values[frame_idx] if is_sequence_fov else fov_values
                cam_int.append(self._camera_intrinsics_from_fov(W, H, frame_fov, fov_axis=fov_axis))
        mhr_vertices_by_obj = {
            int(obj_id): [None] * n for obj_id in self.RUNTIME['out_obj_ids']
        }
        focal_lengths_by_obj = {
            int(obj_id): [None] * n for obj_id in self.RUNTIME['out_obj_ids']
        }
        
        # Optional, detect occlusions
        pred_res = self.RUNTIME['detection_resolution']
        pred_res_hi = self.RUNTIME['completion_resolution']
        modal_pixels_list = []
        if self.pipeline_mask is not None:
            if not all(isinstance(path, (str, os.PathLike)) for path in images_list + masks_list):
                raise RuntimeError("Diffusion-VAS completion still requires saved image/mask paths.")
            for obj_id in self.RUNTIME['out_obj_ids']:
                modal_pixels, ori_shape = load_and_transform_masks(self.OUTPUT_DIR + "/masks", resolution=pred_res, obj_id=obj_id)
                modal_pixels_list.append(modal_pixels)
            rgb_pixels, _, raw_rgb_pixels = load_and_transform_rgbs(self.OUTPUT_DIR + "/images", resolution=pred_res)
            depth_pixels = rgb_to_depth(rgb_pixels, self.depth_model)

        mhr_shape_scale_dict = {}   # each element is a list storing input parameters for mhr_forward
        obj_ratio_dict = {}         # avoid fake completion by obj ratio on the first frame

        for i in tqdm(range(0, n, batch_size)):
            batch_images = images_list[i:i + batch_size]
            batch_masks  = masks_list[i:i + batch_size]

            W, H = self._image_size(batch_masks[0])

            # Optional, detect occlusions
            idx_dict = {}
            idx_path = {}
            occ_dict = {}
            if len(modal_pixels_list) > 0:
                print("detect occlusions ...")
                pred_amodal_masks_dict = {}
                for (modal_pixels, obj_id) in zip(modal_pixels_list, self.RUNTIME['out_obj_ids']):
                    # detect occlusions for each object
                    # predict amodal masks (amodal segmentation)
                    pred_amodal_masks = self.pipeline_mask(
                        modal_pixels[:, i:i + batch_size, :, :, :],
                        depth_pixels[:, i:i + batch_size, :, :, :],
                        height=pred_res[0],
                        width=pred_res[1],
                        num_frames=modal_pixels[:, i:i + batch_size, :, :, :].shape[1],
                        decode_chunk_size=8,
                        motion_bucket_id=127,
                        fps=8,
                        noise_aug_strength=0.02,
                        min_guidance_scale=1.5,
                        max_guidance_scale=1.5,
                        generator=self.generator,
                    ).frames[0]

                    # for completion
                    pred_amodal_masks_com = [np.array(img.resize((pred_res_hi[1], pred_res_hi[0]))) for img in pred_amodal_masks]
                    pred_amodal_masks_com = np.array(pred_amodal_masks_com).astype('uint8')
                    pred_amodal_masks_com = (pred_amodal_masks_com.sum(axis=-1) > 600).astype('uint8')
                    pred_amodal_masks_com = [keep_largest_component(pamc) for pamc in pred_amodal_masks_com]
                    # for iou
                    pred_amodal_masks = [np.array(img.resize((W, H))) for img in pred_amodal_masks]
                    pred_amodal_masks = np.array(pred_amodal_masks).astype('uint8')
                    pred_amodal_masks = (pred_amodal_masks.sum(axis=-1) > 600).astype('uint8')
                    pred_amodal_masks = [keep_largest_component(pamc) for pamc in pred_amodal_masks]    # avoid small noisy masks
                    # compute iou
                    masks = [(np.array(Image.open(bm).convert('P'))==obj_id).astype('uint8') for bm in batch_masks]
                    ious = []
                    masks_margin_shrink = [bm.copy() for bm in masks]
                    mask_H, mask_W = masks_margin_shrink[0].shape
                    for bi, (a, b) in enumerate(zip(masks, pred_amodal_masks)):
                        # mute objects near margin
                        zero_mask_cp = np.zeros_like(masks_margin_shrink[bi])
                        zero_mask_cp[masks_margin_shrink[bi]==1] = 255
                        mask_binary_cp = zero_mask_cp.astype(np.uint8)
                        mask_binary_cp[:int(mask_H*0.05), :] = mask_binary_cp[-int(mask_H*0.05):, :] = mask_binary_cp[:, :int(mask_W*0.05)] = mask_binary_cp[:, -int(mask_W*0.05):] = 0
                        if mask_binary_cp.max() == 0:   # margin objects
                            ious.append(1.0)
                            continue
                        area_a = (a > 0).sum()
                        area_b = (b > 0).sum()
                        if area_a == 0 and area_b == 0:
                            ious.append(1.0)
                        elif area_a > area_b:
                            ious.append(1.0)
                        else:
                            inter = np.logical_and(a > 0, b > 0).sum()
                            uni = np.logical_or(a > 0, b > 0).sum()
                            obj_iou = inter / (uni + 1e-6)
                            ious.append(obj_iou)

                        if i == 0 and bi == 0:
                            if ious[0] < 0.7:
                                obj_ratio_dict[obj_id] = bbox_from_mask(b)
                            else:
                                obj_ratio_dict[obj_id] = bbox_from_mask(a)

                    # remove fake completions (empty or from MARGINs)
                    for pi, pamc in enumerate(pred_amodal_masks_com):
                        # zero predictions, back to original masks
                        if masks[pi].sum() > pred_amodal_masks[pi].sum():
                            ious[pi] = 1.0
                            pred_amodal_masks_com[pi] = resize_mask_with_unique_label(masks[pi], pred_res_hi[0], pred_res_hi[1], obj_id)
                        # elif len(obj_ratio_dict)>0 and not are_bboxes_similar(bbox_from_mask(pred_amodal_masks[pi]), obj_ratio_dict[obj_id]):
                        #     ious[pi] = 1.0
                        #     pred_amodal_masks_com[pi] = resize_mask_with_unique_label(masks[pi], pred_res_hi[0], pred_res_hi[1], obj_id)
                        elif is_super_long_or_wide(pred_amodal_masks[pi], obj_id):
                            ious[pi] = 1.0
                            pred_amodal_masks_com[pi] = resize_mask_with_unique_label(masks[pi], pred_res_hi[0], pred_res_hi[1], obj_id)
                        elif is_skinny_mask(pred_amodal_masks[pi]):
                            ious[pi] = 1.0
                            pred_amodal_masks_com[pi] = resize_mask_with_unique_label(masks[pi], pred_res_hi[0], pred_res_hi[1], obj_id)
                        # elif masks[pi].sum() == 0: # TODO: recover empty masks in future versions (to avoid severe fake completion)
                        #     ious[pi] = 1.0
                        #     pred_amodal_masks_com[pi] = resize_mask_with_unique_label(masks[pi], pred_res_hi[0], pred_res_hi[1], obj_id)

                    pred_amodal_masks_dict[obj_id] = pred_amodal_masks_com

                    # Confirm occlusions and keep completed masks/images in memory for HMR.
                    start, end = (idxs := [ix for ix,x in enumerate(ious) if x < 0.7]) and (idxs[0], idxs[-1]) or (None, None)

                    occ_dict[obj_id] = [1 if ix > 0.7 else 0 for ix in ious]

                    if start is not None and end is not None:
                        start = max(0, start-2)
                        end = min(modal_pixels[:, i:i + batch_size, :, :, :].shape[1]-1, end+2)
                        idx_dict[obj_id] = (start, end)
                        idx_path[obj_id] = {'images': {}, 'masks': {}}
                        for idx_ in range(start, end):
                            mask_idx_ = pred_amodal_masks[idx_].copy()
                            mask_idx_[mask_idx_ > 0] = obj_id
                            idx_path[obj_id]['masks'][idx_] = mask_idx_

                # completion
                for obj_id, (start, end) in idx_dict.items(): 
                    # prepare inputs
                    modal_pixels_current, ori_shape = load_and_transform_masks(self.OUTPUT_DIR + "/masks", resolution=pred_res_hi, obj_id=obj_id)
                    rgb_pixels_current, _, raw_rgb_pixels_current = load_and_transform_rgbs(self.OUTPUT_DIR + "/images", resolution=pred_res_hi)
                    modal_pixels_current = modal_pixels_current[:, i:i + batch_size, :, :, :]
                    modal_pixels_current = modal_pixels_current[:, start:end]
                    pred_amodal_masks_current = pred_amodal_masks_dict[obj_id][start:end]
                    modal_mask_union = (modal_pixels_current[0, :, 0, :, :].cpu().numpy() > 0).astype('uint8')
                    pred_amodal_masks_current = np.logical_or(pred_amodal_masks_current, modal_mask_union).astype('uint8')
                    pred_amodal_masks_tensor = torch.from_numpy(np.where(pred_amodal_masks_current == 0, -1, 1)).float().unsqueeze(0).unsqueeze(
                        2).repeat(1, 1, 3, 1, 1)

                    rgb_pixels_current = rgb_pixels_current[:, i:i + batch_size, :, :, :][:, start:end]
                    modal_obj_mask = (modal_pixels_current > 0).float()
                    modal_background = 1 - modal_obj_mask
                    rgb_pixels_current = (rgb_pixels_current + 1) / 2
                    modal_rgb_pixels = rgb_pixels_current * modal_obj_mask + modal_background
                    modal_rgb_pixels = modal_rgb_pixels * 2 - 1

                    print("content completion by diffusion-vas ...")
                    # predict amodal rgb (content completion)
                    pred_amodal_rgb = self.pipeline_rgb(
                        modal_rgb_pixels,
                        pred_amodal_masks_tensor,
                        height=pred_res_hi[0], # my_res[0]
                        width=pred_res_hi[1],  # my_res[1]
                        num_frames=end-start,
                        decode_chunk_size=8,
                        motion_bucket_id=127,
                        fps=8,
                        noise_aug_strength=0.02,
                        min_guidance_scale=1.5,
                        max_guidance_scale=1.5,
                        generator=self.generator,
                    ).frames[0]

                    pred_amodal_rgb = [np.array(img) for img in pred_amodal_rgb]

                    # Completed RGB images are consumed by process_image_with_mask below.
                    pred_amodal_rgb = np.array(pred_amodal_rgb).astype('uint8')
                    pred_amodal_rgb_save = np.array([cv2.resize(frame, (ori_shape[1], ori_shape[0]), interpolation=cv2.INTER_LINEAR)
                                                    for frame in pred_amodal_rgb])
                    idx_ = start
                    for img in pred_amodal_rgb_save:
                        idx_path[obj_id]['images'][idx_] = img
                        idx_ += 1

            else:
                for obj_id in self.RUNTIME['out_obj_ids']:
                    occ_dict[obj_id] = [1] * len(batch_masks)

            # Process with external mask
            batch_cam_int = self._slice_cam_int(cam_int, i, i + len(batch_images))
            mask_outputs, id_batch, empty_frame_list = process_image_with_mask(self.sam3_3d_body_model, batch_images, batch_masks, idx_path, idx_dict, mhr_shape_scale_dict, occ_dict, cam_int=batch_cam_int)
            
            num_empth_ids = 0
            for frame_id in range(len(batch_images)):
                image_path = batch_images[frame_id]
                if frame_id in empty_frame_list:
                    mask_output = None
                    id_current = None
                    num_empth_ids += 1
                else:
                    mask_output = mask_outputs[frame_id-num_empth_ids]
                    id_current = id_batch[frame_id-num_empth_ids]
                if mask_output is not None:
                    global_frame_id = i + frame_id
                    for obj_id, person_output in zip(id_current, mask_output):
                        obj_id = int(obj_id)
                        mhr_vertices_by_obj.setdefault(obj_id, [None] * n)[global_frame_id] = (
                            mhr_vertices_from_sam3d_output(person_output)
                        )
                        focal_lengths_by_obj.setdefault(obj_id, [None] * n)[global_frame_id] = (
                            focal_length_from_sam3d_output(person_output)
                        )
                # Debugging, remember to remove!
                """
                from sam_body4d.models.sam_3d_body.sam_3d_body.visualization.renderer import Renderer
                from sam_body4d.utils.painter import color_list

                obj_id = int(obj_id)
                global_frame_id = i + frame_id

                verts_cam = mhr_vertices_by_obj[obj_id][global_frame_id] / 100.0  # cm -> m
                cam_t = np.zeros(3, dtype=np.float32)

                renderer = Renderer(
                    focal_length=person_output["focal_length"],
                    faces=self.sam3_3d_body_model.faces,
                )

                overlay = (
                    renderer(
                        verts_cam,
                        cam_t,
                        img.copy(),
                        mesh_base_color=color_list[obj_id + 4],
                        scene_bg_color=(1, 1, 1),
                    )
                    * 255
                ).astype(np.uint8)
                """
        mhr_result = self.build_mhr_return(
            mhr_vertices_by_obj,
            focal_lengths_by_obj,
            images_list,
        )
        smplx_result = None
        if self.RUNTIME.get('smplx_export', False):
            smplx_result = self.convert_smplx_from_mhr_vertices(mhr_vertices_by_obj, images_list)

        return {
            "video_path": None,
            "mhr": mhr_result,
            "smplx": smplx_result,
        }


def inference(args):
    # init configs and cover with cmd options
    predictor = OfflineApp()
    if args.output_dir is not None:
        predictor.OUTPUT_DIR = args.output_dir
        os.makedirs(predictor.OUTPUT_DIR, exist_ok=True)

    # human detection on the frame where human FIRST appear
    if os.path.isfile(args.input_video) and args.input_video.endswith(".mp4"):
        input_type = "video"
        image = read_frame_at(args.input_video, 0)
        width, height = image.size
        for starting_frame_idx in range(10, 100):
            image = np.array(read_frame_at(args.input_video, starting_frame_idx))
            outputs = predictor.sam3_3d_body_model.process_one_image(image, bbox_thr=0.6,)
            if len(outputs) > 0:
                break
        
        inference_state = predictor.predictor.init_state(video_path=args.input_video)
        predictor.predictor.clear_all_points_in_video(inference_state)
        predictor.RUNTIME['inference_state'] = inference_state
        predictor.RUNTIME['out_obj_ids'] = []

        # 1. load bbox (first frame)
        for obj_id, output in enumerate(outputs):
            # Let's add a box at (x_min, y_min, x_max, y_max) = (300, 0, 500, 400) to get started
            xmin, ymin, xmax, ymax = output['bbox']
            rel_box = [[xmin / width, ymin / height, xmax / width, ymax / height]]
            rel_box = np.array(rel_box, dtype=np.float32)
            _, predictor.RUNTIME['out_obj_ids'], low_res_masks, video_res_masks = predictor.predictor.add_new_points_or_box(
                inference_state=predictor.RUNTIME['inference_state'],
                frame_idx=starting_frame_idx,
                obj_id=obj_id+1,
                box=rel_box,
            )

    elif os.path.isdir(args.input_video):
        input_type = "images"
        image_list = glob.glob(os.path.join(args.input_video, '*.jpg'))
        image_list.sort()
        image = Image.open(image_list[0]).convert('RGB')
        width, height = image.size
        starting_frame_idx = 0
        for image_path in image_list:
            outputs = predictor.sam3_3d_body_model.process_one_image(image_path, bbox_thr=0.6,)
            if len(outputs) > 0:
                break
            starting_frame_idx += 1

        inference_state = predictor.predictor.init_state(video_path=image_list)
        predictor.predictor.clear_all_points_in_video(inference_state)
        predictor.RUNTIME['inference_state'] = inference_state
        predictor.RUNTIME['out_obj_ids'] = []

        # 1. load bbox (first frame)
        for obj_id, output in enumerate(outputs):
            # Let's add a box at (x_min, y_min, x_max, y_max) = (300, 0, 500, 400) to get started
            xmin, ymin, xmax, ymax = output['bbox']
            rel_box = [[xmin / width, ymin / height, xmax / width, ymax / height]]
            rel_box = np.array(rel_box, dtype=np.float32)
            _, predictor.RUNTIME['out_obj_ids'], low_res_masks, video_res_masks = predictor.predictor.add_new_points_or_box(
                inference_state=predictor.RUNTIME['inference_state'],
                frame_idx=starting_frame_idx,
                obj_id=obj_id+1,
                box=rel_box,
            )

    # 2. tracking
    predictor.on_mask_generation(start_frame_idx=0)
    # 3. hmr upon masks
    with torch.autocast("cuda", enabled=False):
        predictor.on_4d_generation()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline 4D Body Generation from Videos")
    parser.add_argument("--output_dir", type=str, help="Path to the output directory")
    parser.add_argument("--input_video", type=str, required=True, help="Path to the input video (either *.mp4 or a directory containing image sequences)")
    args = parser.parse_args()

    input_path = args.input_video
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"--input_video does not exist: {input_path}")
    if os.path.isfile(input_path):
        if not input_path.lower().endswith(".mp4"):
            raise ValueError(
                f"--input_video must be an .mp4 file or a directory, got file: {input_path}"
            )
    elif os.path.isdir(input_path):
        # Optional: check whether the directory contains images
        valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
        images = [
            f for f in os.listdir(input_path)
            if f.lower().endswith(valid_ext)
        ]
        if len(images) == 0:
            raise ValueError(
                f"--input_video directory contains no image files: {input_path}"
            )
    else:
        raise ValueError(
            f"--input_video must be an .mp4 file or a directory: {input_path}"
        )

    inference(args)
