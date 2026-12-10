"""Model adapters based on debug2.ipynb; every exported clip retains all frames."""
from __future__ import annotations

import gc
from pathlib import Path
import subprocess

import numpy as np
import torch

from EgoX.datasets.demo.pi3x_body4d_josh.common import (ROOT, body_models_from_npz, check_frames, decode_video, load_npz,
                    main_person_box, mask_boxes, save_json, save_npz, scene_alignment)


def array(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def pi3(args, video, output):
    from pi3.models.pi3x import Pi3X
    from pi3.utils import image_utils
    from pi3.utils.geometry import recover_intrinsic_from_rays_d

    frames, fps = decode_video(video)
    n, h, w = frames.shape[:3]
    rh, rw = image_utils._choose_resize_hw_from_pixel_limit(h, w, pixel_limit=args.pixel_limit, multiple=14)
    imgs = image_utils.resize_bfhwc(torch.from_numpy(frames)[None], rh, rw, mode="bilinear")
    imgs = imgs.permute(0, 1, 4, 2, 3).to(args.device, dtype=torch.float32) / 255
    model = Pi3X.from_pretrained(args.model_id, cache_dir=str(args.cache_dir)).to(args.device).eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(imgs=imgs, orig_hw=(h, w), head_chunk_size=args.head_chunk_size)
    estimated_K = array(recover_intrinsic_from_rays_d(prediction["rays"][0].float(), force_center_principal_point=True))
    K = np.median(estimated_K, axis=0).astype(np.float32)
    # JOSH uses one square-pixel pinhole camera. Use the same K for SAM and JOSH.
    K[0, 0] = K[1, 1] = (K[0, 0] + K[1, 1]) / 2
    depth = array(prediction["local_points"][0, ..., 2].float())
    if np.any(depth <= 0):
        raise ValueError("Pi3X returned non-positive Z depth")
    save_npz(output / "pi3.npz", depth=depth, confidence=array(prediction["conf"][0, ..., 0].float().sigmoid()),
             c2w=array(prediction["camera_poses"][0].float()), intrinsics=np.repeat(K[None], n, axis=0),
             estimated_intrinsics=estimated_K, image_hw=[h, w], inference_hw=[rh, rw],
             fps=fps, frame_indices=np.arange(n), timestamps=np.arange(n) / fps,
             coordinate_system="OpenCV camera: x right, y down, z forward; c2w camera-to-world",
             depth_type="camera Z; original Pi3X scale")


def _track_main_person(args, video, frames, cfg):
    from PIL import Image
    from sam_body4d.scripts.offline_app import build_sam3_from_config
    from sam3.model.sam3_image_processor import Sam3Processor

    model, tracker = build_sam3_from_config(cfg)
    processor = Sam3Processor(model.detector, confidence_threshold=args.person_score, device=args.device)
    seed = None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for index, rgb in enumerate(frames):
            state = processor.set_image(Image.fromarray(rgb))
            state = processor.set_text_prompt("person", state)
            choice = main_person_box(array(state["boxes"]), array(state["scores"]),
                                     rgb.shape[:2], args.min_person_area)
            if choice is not None:
                seed = index, choice[0], choice[1]
                break
        if seed is None:
            raise RuntimeError(f"No main person detected in {video}")
        index, box, score = seed
        h, w = frames.shape[1:3]
        state = tracker.init_state(video_path=str(video), offload_video_to_cpu=True)
        if state["num_frames"] != len(frames):
            raise ValueError("SAM tracker and RGB decoder disagree on frame count")
        tracker.add_new_points_or_box(state, frame_idx=index, obj_id=1,
                                      box=(box / [w, h, w, h]).reshape(1, 4).astype(np.float32))
        masks = np.zeros(frames.shape[:3], dtype=np.uint8)
        visited = set()
        for reverse in ([False, True] if index else [False]):
            for result in tracker.propagate_in_video(state, start_frame_idx=index,
                    max_frame_num_to_track=len(frames), reverse=reverse, propagate_preflight=True):
                frame_idx, obj_ids, _, logits = result[:4]
                obj_pos = list(obj_ids).index(1)
                masks[frame_idx] = array(logits[obj_pos] > 0).reshape(h, w).astype(np.uint8)
                visited.add(int(frame_idx))
        if visited != set(range(len(frames))):
            raise ValueError("SAM tracker did not return every input frame")
    return masks, {"track_id": 1, "seed_frame": index, "seed_box_xyxy": box.tolist(),
                   "seed_score": score, "selection": "largest person box in first frame with qualifying detections"}


class NoBodyMeshError(RuntimeError):
    """Body4D could not reconstruct this person's geometry in any frame."""


def body(args, video, output, camera_path=None, *, frame_data=None, person_tracker=None, resources=None):
    """Estimate SMPL-X; callers may supply resized RGB and a calibrated selector.

    ``frame_data`` is (RGB frames, fps) on the supplied calibration grid. The
    tracker receives those frames and must return masks on that same grid.
    Existing demo callers keep the original decoding and largest-person rule.
    A supplied resources object retains models/conversion assets across clips;
    the lightweight app and its runtime/shape-tracking dictionaries stay local.
    """
    from omegaconf import OmegaConf
    from PIL import Image
    # Older Detectron/Pillow code is imported by the Body4D package even without ViTDet.
    for name, replacement in (("LINEAR", Image.Resampling.BILINEAR), ("CUBIC", Image.Resampling.BICUBIC),
                              ("ANTIALIAS", Image.Resampling.LANCZOS)):
        if not hasattr(Image, name):
            setattr(Image, name, replacement)
    from sam_body4d.scripts.offline_app import OfflineApp, load_sam_3d_body, SAM3DBodyEstimator

    frames, fps = decode_video(video) if frame_data is None else frame_data
    camera = load_npz(camera_path or output / "pi3.npz")
    check_frames(camera, frames)
    cfg = OmegaConf.load(ROOT / "sam_body4d/configs/body4d.yaml")
    cfg.paths.ckpt_root = str(args.sam_checkpoint_root)
    cfg.completion.enable = False
    cfg.runtime.output_dir = str(output / "body_work")
    cfg.sam_3d_body.batch_size = args.body_batch_size
    cfg.mhr_2_smplx.body_model_path = str(args.body_model_root)
    cfg.mhr_2_smplx.enable = True
    cfg.mhr_2_smplx.export_meshes = False
    OmegaConf.save(cfg, output / "body4d.runtime.yaml")
    masks, selection = (person_tracker or _track_main_person)(args, video, frames, cfg)
    masks = np.asarray(masks)
    if masks.shape != frames.shape[:3] or not np.isin(masks, [0, 1]).all():
        raise ValueError("Person tracker must return binary masks on the calibrated RGB grid")
    gc.collect()
    torch.cuda.empty_cache()

    class ArrayBodyApp(OfflineApp):
        """Reuse Body4D inference/conversion after tracking; K and masks are supplied."""
        def __init__(self):
            self.CONFIG = cfg
            self.OUTPUT_DIR = str(output / "body_work")
            Path(self.OUTPUT_DIR).mkdir(exist_ok=True)
            if resources is None:
                model, model_cfg = load_sam_3d_body(cfg.sam_3d_body.ckpt_path,
                    device=torch.device(args.device), mhr_path=cfg.sam_3d_body.mhr_path)
                self.sam3_3d_body_model = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg,
                    human_detector=None, human_segmentor=None, fov_estimator=None)
            else:
                self.sam3_3d_body_model = resources.body_estimator(cfg)
            self.pipeline_mask = self.pipeline_rgb = self.depth_model = None
            self.RUNTIME = {"batch_size": args.body_batch_size, "out_obj_ids": [1], "video_fps": fps,
                "smpl_export": False, "smplx_export": True, "smplx_body_model_path": str(args.body_model_root),
                "smplx_export_meshes": False, "detection_resolution": [256, 512], "completion_resolution": [512, 1024]}

        def create_smplx_converter(self, first_mhr_vertices, num_frames):
            if resources is None:
                return super().create_smplx_converter(first_mhr_vertices, num_frames)
            return resources.converter(args.body_model_root, self.sam3_3d_body_model.faces,
                                       first_mhr_vertices, num_frames)

    app = ArrayBodyApp()
    # Use original decoded RGB, not SAM's resized/normalized video cache.
    mask_data = {"images": list(frames), "masks": list(masks), "frame_indices": list(range(len(frames)))}
    with torch.autocast("cuda", enabled=False):
        human = app.on_4d_generation(video_path=str(video), mask_data=mask_data, cam_int=camera["intrinsics"])
    result = human.get("smplx") or {}
    objects = result.get("objects", {})
    if not objects:
        raise NoBodyMeshError("Body4D returned no SMPL-X mesh for this person")
    if set(objects) != {1}:
        raise RuntimeError(f"Expected one SMPL-X track with id 1, got {list(objects)}")
    obj = objects[1]
    params = {k: array(v).astype(np.float32) for k, v in obj["parameters"].items()}
    for key in ("left_hand_pose", "right_hand_pose"):
        if key not in params:
            raise ValueError(f"SAM-Body4D did not return articulated {key}")
    if len(obj["vertices"]) != len(frames):
        raise ValueError("Body4D output lost video frames")
    observed = masks.reshape(len(frames), -1).any(axis=1)
    observed[np.asarray(obj.get("empty_ids", []), dtype=np.int64)] = False
    if not observed.any():
        raise NoBodyMeshError("Body4D returned no observed body frames for this person")
    save_npz(output / "body.npz", **{"param_" + k: v for k, v in params.items()},
             vertices=array(obj["vertices"]).astype(np.float32), faces=array(result["faces"]),
             track_id=1, frame_indices=camera["frame_indices"], image_hw=camera["image_hw"], observed=observed,
             coordinate_system="OpenCV camera space; missing observations filled by Body4D")
    save_npz(output / "masks.npz", masks=masks, frame_indices=camera["frame_indices"], track_id=1)
    selection["observed_frames"] = int(observed.sum())
    selection["total_frames"] = len(frames)
    save_json(output / "person.json", selection)


def contacts(args, video, output):
    import cv2
    from JOSH.third_party.deco.models.deco import DECO
    from human_model_transfer.conversion import convert_human_models_smplx_to_smpl

    frames, _ = decode_video(video)
    data = load_npz(output / "body.npz")
    check_frames(data, frames)
    masks = load_npz(output / "masks.npz")["masks"]
    boxes, valid = mask_boxes(masks)
    valid &= data["observed"]
    model = DECO("hrnet", True, torch.device(args.device))
    checkpoint = torch.load(args.deco_checkpoint, map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint["deco"], strict=True)
    model.eval()
    contact = np.zeros((len(frames), 6890), dtype=np.float32)
    with torch.no_grad():
        for i in np.flatnonzero(valid):
            x1, y1, x2, y2 = boxes[i]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            size = max(x2 - x1, y2 - y1) * 1.2
            h, w = frames[i].shape[:2]
            left, top = max(0, int(cx - size / 2)), max(0, int(cy - size / 2))
            right, bottom = min(w, int(cx + size / 2)), min(h, int(cy + size / 2))
            # Match the notebook/JOSH DECO preprocessing: BGR and [0, 1].
            crop = cv2.resize(frames[i, top:bottom, left:right, ::-1], (256, 256), interpolation=cv2.INTER_CUBIC)
            tensor = torch.from_numpy(crop.transpose(2, 0, 1).copy()).float()[None].to(args.device) / 255
            contact[i] = (array(model(tensor)[0]).reshape(6890) >= 0.5).astype(np.float32)
    del model, checkpoint
    gc.collect()
    torch.cuda.empty_cache()
    human = body_models_from_npz(data)
    smpl = convert_human_models_smplx_to_smpl(human, body_model_root=args.body_model_root, repo_root=ROOT,
                                            num_iters=args.smpl_fit_iters, device=args.device)["objects"][1]
    save_npz(output / "smpl_contacts.npz", pred_rotmat=smpl["pred_rotmat"], pred_pose=smpl["pred_pose"],
             pred_shape=smpl["parameters"]["betas"], pred_trans=smpl["parameters"]["transl"],
             frame_indices=data["frame_indices"], contact=contact, boxes=boxes, observed=data["observed"], track_id=1)


def optimize(args, video, output):
    import joblib
    from JOSH.josh import joint_opt as josh_module
    from JOSH.josh.utils import josh_utils
    from JOSH.josh.config import JOSHConfig
    from JOSH.josh.joint_opt import joint_opt, scene_to_results_josh
    from JOSH.josh.utils.image_utils import load_images_and_mask_sources, make_pairs
    from JOSH.third_party.mast3r.mast3r.model import AsymmetricMASt3R

    # The upstream adapters use module-level paths; configure them in this worker only.
    josh_module.SMPL_MODEL_DIR = args.body_model_root / "smpl"
    josh_utils.SMPL_MODEL_DIR = args.body_model_root / "smpl"

    frames, fps = decode_video(video)
    camera = load_npz(output / "pi3.npz")
    check_frames(camera, frames)
    masks = load_npz(output / "masks.npz")["masks"]
    human = load_npz(output / "smpl_contacts.npz")
    cfg = JOSHConfig()
    cfg.input_folder = str(output)
    cfg.output_folder = "josh_tracks"
    cfg.opt_interval = args.opt_interval
    cfg.optimize_focal = cfg.optimize_rotation = cfg.optimize_depth = False
    cfg.optimize_smpl = True
    cfg.smpl_reproj_loss_weight = 0.0
    cfg.shared_depth_scale_only = True
    cfg.visualize_results = False
    imgs, img_masks, n, indices, _ = load_images_and_mask_sources(
        list(frames), list(masks * 255), interval=args.opt_interval, max_num=len(frames), image_color_order="rgb")
    if n != len(frames) or len(indices) < 2:
        raise ValueError("JOSH must cover the complete clip with at least two keyframes")
    cfg.num_frames, cfg.img_idx = n, indices
    h, w = imgs[0]["img"].shape[-2:]
    K = camera["intrinsics"][0].copy()
    K[0] *= w / frames.shape[2]
    K[1] *= h / frames.shape[1]
    depths = torch.from_numpy(camera["depth"][indices])
    depths = torch.nn.functional.interpolate(depths[:, None], size=(h, w), mode="nearest")[:, 0].to(args.device)
    confidence = torch.from_numpy(camera["confidence"][indices])
    confidence = torch.nn.functional.interpolate(confidence[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0].to(args.device)
    yy, xx = torch.meshgrid(torch.arange(h, device=args.device), torch.arange(w, device=args.device), indexing="ij")
    points = torch.stack(((xx - K[0, 2]) * depths / K[0, 0], (yy - K[1, 2]) * depths / K[1, 1], depths), dim=-1)
    track = {key: torch.from_numpy(human[key]) for key in ("pred_rotmat", "pred_pose", "pred_shape")}
    track.update(pred_trans=torch.from_numpy(human["pred_trans"][:, None]), frame=torch.from_numpy(human["frame_indices"]),
                 boxes=human["boxes"], id=1, model_type="smpl", source="sam_body4d_main_person")
    smpl_inputs = [{"track": track, "contact": human["contact"], "track_path": None, "contact_path": None}]
    model = AsymmetricMASt3R.from_pretrained(args.mast3r_model_id, cache_dir=str(args.cache_dir)).to(args.device).eval()
    scene, human_indices, contact_debug = joint_opt(
        [f"frame_{i:06d}" for i in indices], make_pairs(imgs, scene_graph=cfg.scene_graph),
        make_pairs(img_masks, scene_graph=cfg.scene_graph), output / "josh_cache", model,
        pred_points=points, pred_conf=confidence, lr1=0.07, niter1=args.coarse_iters,
        lr2=0.014, niter2=args.fine_iters, device=args.device, shared_intrinsics=True,
        shared_depth_scale_only=True, init_K=torch.from_numpy(K).to(args.device),
        init_cam2w=torch.from_numpy(camera["c2w"][indices]).to(args.device), matching_conf_thr=0.0,
        loss_dust3r_w=0.0, old_focal=None, cfg=cfg, rescale_smpl_depth_by_focal=False,
        smpl_inputs=smpl_inputs, use_cache=False, save_smpl_reproj_debug_video=False)

    # This also works for a stationary camera, where translation ratios are undefined.
    _, optimized_depths, _ = scene.get_dense_pts3d(clean_depth=False)
    depth_ratios = [array(d).reshape(h, w) / array(depths[i]) for i, d in enumerate(optimized_depths)]
    depth_scale = float(np.median(np.stack(depth_ratios)))
    scale, full_c2w = scene_alignment(camera["c2w"], indices, array(scene.get_im_poses()), depth_scale)
    result = scene_to_results_josh(scene, None, human_indices, cfg, smpl_inputs=smpl_inputs,
        output_dir=output / "josh_tracks", rescale_smpl_depth_by_focal=False, full_cam2w=full_c2w)
    c2w = np.stack([f["pred_cam"] for f in result.frame_result]).astype(np.float32)
    if len(c2w) != len(frames):
        raise ValueError("Optimized camera output lost frames")
    K_full = array(result.intrinsics).astype(np.float32).copy()
    K_full[0] *= frames.shape[2] / w
    K_full[1] *= frames.shape[1] / h
    payload = {"pred_cam": c2w, "pred_smpl": [f["pred_smpl"] for f in result.frame_result],
               "smpl_params": result.smpl_params, "intrinsics": array(result.intrinsics), "img_idx": indices,
               "eval_metrics": result.eval_metrics, "contact_pair_debug": contact_debug}
    for key in ("depth_hw", "rgb_hw3", "conf_hw"):
        payload[key] = np.stack([f[key] for f in result.frame_result if key in f])
    tmp = output / "scene.pkl.tmp"
    joblib.dump(payload, tmp)
    tmp.replace(output / "scene.pkl")
    save_npz(output / "scene.npz", depth=camera["depth"] * scale, confidence=camera["confidence"], c2w=c2w,
             intrinsics=np.repeat(K_full[None], len(frames), axis=0), frame_indices=camera["frame_indices"],
             timestamps=camera["timestamps"], image_hw=camera["image_hw"], fps=fps, scene_scale=scale,
             optimization_frame_indices=indices, coordinate_system="OpenCV; world = normalized JOSH scene; first camera is identity",
             depth_type="camera Z; Pi3X depth scaled into optimized scene; scale inferred using body priors")
    save_json(output / "optimization.json", {"scene_scale": scale, "depth_scale": depth_scale,
        "keyframes": indices, "total_frames": len(frames), "contact_pairs": len(contact_debug["pairs"]),
        "scene_mode": "shared scale only", "human_mode": "SMPL optimization then SMPL-X fitting with SAM-Body4D fingers",
        "metric_scale": "inferred from human model priors; not calibrated ground truth"})


def smplx(args, video, output):
    import joblib
    import smplx as smplx_lib
    from human_model_transfer.smplx_transfer_diagnostic import transfer_smpl_meshes_to_smplx, _prepare_hand_transfer_record

    scene = joblib.load(output / "scene.pkl")
    body_data = load_npz(output / "body.npz")
    human = body_models_from_npz(body_data)
    items = []
    for i, entries in enumerate(scene["pred_smpl"]):
        entry = next((entry for entry in entries if int(entry[0]) == 1), None)
        if entry is None:
            raise ValueError(f"Missing optimized main-person mesh at frame {i}")
        items.append({"frame_idx": i, "track_id": 1, "source_mesh": entry[1]})
    transfers = transfer_smpl_meshes_to_smplx(source_items=items, repo_root=ROOT, work_dir=output / "smplx_transfer",
        body_models_root=args.body_model_root, model_transfer_root=args.transfer_root, use_cuda=True,
        optim_maxiters=args.transfer_iters, lbfgs_max_iter=args.lbfgs_iters, batch_size=args.transfer_batch_size)
    records = [_prepare_hand_transfer_record(record=r, human_models=human, repo_root=ROOT,
        output_mesh_dir=output / "smplx_transfer", start_frame=0, body_model_root=args.body_model_root) for r in transfers]
    keys = ("global_orient", "body_pose", "betas", "transl", "left_hand_pose", "right_hand_pose",
            "jaw_pose", "leye_pose", "reye_pose", "expression")
    params = {key: np.concatenate([r[key] for r in records]).astype(np.float32) for key in keys}
    if len(records) != len(body_data["frame_indices"]):
        raise ValueError("SMPL-X transfer lost frames")
    model = smplx_lib.SMPLX(str(args.body_model_root / "smplx"), gender="neutral", use_pca=False,
                           flat_hand_mean=True, num_betas=params["betas"].shape[1]).to(args.device).eval()
    vertices, joints = [], []
    with torch.no_grad():
        for start in range(0, len(records), args.transfer_batch_size):
            tensors = {k: torch.from_numpy(v[start:start + args.transfer_batch_size]).to(args.device) for k, v in params.items()}
            result = model(**tensors)
            vertices.append(array(result.vertices))
            joints.append(array(result.joints))
    save_npz(output / "smplx_world.npz", **params, vertices=np.concatenate(vertices), joints=np.concatenate(joints),
        faces=model.faces, frame_indices=body_data["frame_indices"], observed=body_data["observed"], track_id=1,
        coordinate_system="world = scene.npz world; axis-angle radians; SMPL-X neutral use_pca=False flat_hand_mean=True",
        hand_source="SAM-Body4D local finger rotations; body/root/wrists fitted to JOSH optimized SMPL")


def preview(args, video, output):
    import cv2
    from render_utils.colored_smplx import render_colored_smplx_pytorch3d

    frames, fps = decode_video(video)
    camera = load_npz(output / "scene.npz")
    human = load_npz(output / "smplx_world.npz")
    check_frames(camera, frames)
    if not np.array_equal(human["frame_indices"], camera["frame_indices"]):
        raise ValueError("Human and camera frame indices differ")
    h, w = frames.shape[1:3]
    resize = min(1.0, args.preview_long_side / max(h, w))
    rh, rw = max(2, round(h * resize / 2) * 2), max(2, round(w * resize / 2) * 2)
    colors = np.repeat(np.array([[0.18, 0.65, 0.92]], dtype=np.float32), human["vertices"].shape[1], axis=0)
    tmp = output / "overlay.tmp.mp4"
    cmd = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{rw}x{rh}", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "20",
           "-pix_fmt", "yuv420p", "-threads", "2", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i, frame in enumerate(frames):
            rgb = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
            K = camera["intrinsics"][i].copy()
            K[0] *= rw / w
            K[1] *= rh / h
            rendered, _ = render_colored_smplx_pytorch3d((rh, rw), human["vertices"][i],
                np.linalg.inv(camera["c2w"][i]), K, None, human["faces"], colors, device=args.device,
                camera_model="pinhole", rgb_frame=rgb, overlay_on_rgb=True, overlay_alpha=0.65)
            if not human["observed"][i]:
                cv2.putText(rendered, "body observation missing / filled", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 180, 0), 2)
            proc.stdin.write(np.ascontiguousarray(rendered).tobytes())
            if i == 0:
                cv2.imwrite(str(output / "overlay.jpg"), rendered[..., ::-1])
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed while writing overlay")
    except BaseException:
        proc.terminate()
        proc.wait()
        raise
    tmp.replace(output / "overlay.mp4")


FUNCTIONS = {"pi3": pi3, "body": body, "contacts": contacts, "optimize": optimize, "smplx": smplx, "preview": preview}
