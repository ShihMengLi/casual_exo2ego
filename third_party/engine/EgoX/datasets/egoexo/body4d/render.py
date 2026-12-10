"""Render independent left-eye body views with recorded Aria rotations/lenses."""

from contextlib import ExitStack

import cv2
import numpy as np
import torch

from EgoX.datasets.demo.pi3x_body4d_josh.common import decode_video, load_npz, save_npz
from EgoX.datasets.egoexo.body4d.geometry import LEFT_EYE_JOINT, left_eye_camera
from EgoX.datasets.egoexo.body4d.human import load_human
from EgoX.datasets.egoexo.smplx_rendering import cameras
from EgoX.datasets.egohtr.smplx_rendering import render as shared


EXO_OVERLAY_JPEG_QUALITY = 85


def write_exo_overlay_preview(path, image):
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                       [cv2.IMWRITE_JPEG_QUALITY, EXO_OVERLAY_JPEG_QUALITY]):
        raise RuntimeError(f"Could not save {path}")


def save_camera(folder, camera, transforms):
    np.savetxt(folder / "intrinsics.txt", camera["Ks"].reshape(-1, 9), fmt="%.17g")
    if transforms is not None:
        np.savetxt(folder / "extrinsics.txt", transforms.reshape(-1, 16), fmt="%.17g")
    shared.write_mask(folder / "valid_mask.png", camera["mask"])
    if camera["distortion"] is not None:
        shared.write_json(folder / "distortion.json", camera["distortion"])


def reference_frames(target, n, fps, label="Ego"):
    """Decode the matching prepared lens view without changing its timeline."""
    path = target["source"] / "video.mp4"
    frames, actual_fps = decode_video(path)
    if (len(frames) != n or frames.shape[1:3] != tuple(target["source_hw"])
            or not np.isclose(actual_fps, fps, atol=1e-3, rtol=0)):
        raise ValueError(f"{label} overlay reference disagrees with prepared camera/timeline: {path}")
    return frames


def render_exo_fisheye(args, inputs, human, display, output, fps):
    """Rasterize the original 3D mesh with the calibrated GoPro fisheye lens."""
    camera, meta = inputs["exo_fisheye"], inputs["meta"]
    n = meta["num_frames"]
    reference = reference_frames(camera, n, fps, label="Exo fisheye")
    folder = output / "exo_fisheye"
    folder.mkdir()
    renderer = cameras.CameraRenderer(camera, args)
    pixels, coverage_masks = [], []
    identity = np.repeat(np.eye(4)[None], n, axis=0)
    print("Rendering calibrated exo fisheye body and overlay", flush=True)
    with torch.inference_mode(), ExitStack() as stack:
        write_body = stack.enter_context(shared.video_writer(folder / "exo_body.mp4", camera["image_hw"], fps, args.ffmpeg))
        write_overlay = stack.enter_context(shared.video_writer(folder / "exo_overlay.mp4", camera["image_hw"], fps, args.ffmpeg))
        for i in range(n):
            rgb = np.full((*camera["image_hw"], 3), 255, dtype=np.uint8)
            overlay = cv2.resize(reference[i], camera["image_hw"][::-1], interpolation=cv2.INTER_AREA)
            coverage = np.zeros(camera["image_hw"], dtype=np.float32)
            if human["observed"][i]:
                body, coverage = renderer.render(human["vertices"][i], identity[i], display)
                rgb = shared.overlay_rgb(rgb, body, coverage, 1.)
                overlay = shared.overlay_rgb(overlay, body, coverage, args.overlay_alpha)
            write_body(rgb)
            write_overlay(overlay)
            pixels.append(int(np.count_nonzero(coverage)))
            coverage_masks.append(coverage > 0)
            if i == 0:
                shared.write_rgb(folder / "exo_body_000000.jpg", rgb)
                write_exo_overlay_preview(folder / "exo_overlay_000000.jpg", overlay)
    for name in ("exo_body.mp4", "exo_overlay.mp4"):
        shared.verify_video(folder / name, n, camera["image_hw"], fps, args.ffprobe)
    save_camera(folder, camera, identity)
    save_npz(folder / "cameras.npz", body_to_camera=identity, calibrated_exo_w2c=camera["Es"],
             intrinsics=camera["Ks"], observed=human["observed"], source_frame_numbers=meta["source_frame_numbers"])
    save_npz(folder / "coverage.npz", valid_mask=np.stack(coverage_masks), observed=human["observed"],
             source_frame_numbers=meta["source_frame_numbers"])
    report = dict(camera_model=camera["model"], camera_setting="fisheye", image_hw=list(camera["image_hw"]),
                  fps=fps, source_frame_numbers=meta["source_frame_numbers"],
                  inference_reference=str(inputs["source"]["source"] / "video.mp4"),
                  overlay_reference=str(camera["source"] / "video.mp4"), overlay_alpha=args.overlay_alpha,
                  extrinsics="exo body coordinates to camera; identity because prepared pinhole/fisheye poses agree",
                  render_method="3D mesh to covering pinhole raster, remapped along calibrated OpenCV fisheye rays",
                  inverse_projection_max_error_px=renderer.inverse_error, rendered_pixels=pixels,
                  missing_frames=np.flatnonzero(~human["observed"]).tolist(), mesh=display.selection,
                  body_scene_alignment=False, scene_occlusion=False)
    shared.write_json(folder / "camera.json", report)
    return report


def build_display_assets(args):
    from human_model_colorization.smplx_harmonic_vertex_colors import compute_smplx_harmonic_vertex_colors

    colored = compute_smplx_harmonic_vertex_colors(
        model_path=args.body_model_root / "smplx/SMPLX_NEUTRAL.npz", segmentation_path=args.segmentation)
    # Preserve the historical hand cuts unless the caller requests saved fingers.
    include_hands = not getattr(args, "no_hands", True)
    segmentation = shared.read_json(args.segmentation)
    display = shared.build_body_view_assets(colored["faces"], colored["vertices"], colored["vertex_rgb"],
                                           segmentation, "ego_cam0", args.style, include_hands=include_hands)
    exo_display = shared.build_body_view_assets(colored["faces"], colored["vertices"], colored["vertex_rgb"],
                                               segmentation, "exo_cam0", args.style, include_hands=include_hands)
    for mesh in (display, exo_display):
        mesh.selection["hands_rendered"] = include_hands
    return colored, display, exo_display


def render_skipped(args, inputs, skipped, output):
    """Keep synchronized videos when identity checks prevent body estimation."""
    meta = inputs["meta"]
    n, fps = meta["num_frames"], meta["fps"]
    if (skipped["body_inference"] != "skipped"
            or skipped["skip_reason"] not in {"ambiguous_people", "anchor_track_disagreement", "no_valid_camera_anchors"}
            or skipped["num_frames"] != n or not np.isclose(skipped["fps"], fps, atol=1e-3, rtol=0)
            or not np.array_equal(skipped["source_frame_numbers"], meta["source_frame_numbers"])):
        raise ValueError("Skipped body and prepared timeline disagree")
    observed = np.zeros(n, dtype=bool)
    counts, exo_report = {}, None
    views = [("exo_fisheye", "exo", inputs["exo_fisheye"])]
    views += [(target["setting"], "ego", target) for target in inputs["targets"]]
    for setting, kind, camera in views:
        reference = reference_frames(camera, n, fps, label=kind)
        folder = output / setting
        folder.mkdir()
        white = np.full((*camera["image_hw"], 3), 255, dtype=np.uint8)
        print(f"Writing white {setting} body video: {skipped['skip_reason']}", flush=True)
        with ExitStack() as stack:
            write = stack.enter_context(shared.video_writer(
                folder / f"{kind}_body.mp4", camera["image_hw"], fps, args.ffmpeg))
            write_overlay = stack.enter_context(shared.video_writer(
                folder / f"{kind}_overlay.mp4", camera["image_hw"], fps, args.ffmpeg,
                crf=args.ego_overlay_crf if kind == "ego" else 18))
            for i in range(n):
                overlay = cv2.resize(reference[i], camera["image_hw"][::-1], interpolation=cv2.INTER_AREA)
                write(white)
                write_overlay(overlay)
                if i == 0:
                    shared.write_rgb(folder / ("body_000000.jpg" if kind == "ego" else "exo_body_000000.jpg"), white)
                    if kind == "exo":
                        write_exo_overlay_preview(folder / "exo_overlay_000000.jpg", overlay)
                    else:
                        shared.write_rgb(folder / "ego_overlay_000000.jpg", overlay)
        for name in (f"{kind}_body.mp4", f"{kind}_overlay.mp4"):
            shared.verify_video(folder / name, n, camera["image_hw"], fps, args.ffprobe)
        # Without an estimated body there is no left-eye camera. Keep the
        # recorded calibration, but do not fabricate virtual ego extrinsics.
        transforms = np.repeat(np.eye(4)[None], n, axis=0) if kind == "exo" else None
        save_camera(folder, camera, transforms)
        calibration = dict(calibrated_exo_w2c=inputs["source"]["Es"], intrinsics=camera["Ks"])
        if kind == "exo":
            calibration["body_to_camera"] = transforms
        else:
            calibration["calibrated_ego_w2c"] = camera["Es"]
        save_npz(folder / "cameras.npz", **calibration, observed=observed,
                 source_frame_numbers=meta["source_frame_numbers"])
        save_npz(folder / "coverage.npz", valid_mask=np.zeros((n, *camera["image_hw"]), dtype=bool),
                 observed=observed, source_frame_numbers=meta["source_frame_numbers"])
        report = dict(skipped, camera_model=camera["model"], camera_setting=camera["setting"],
                      image_hw=list(camera["image_hw"]), rendered_pixels=[0] * n,
                      missing_frames=list(range(n)),
                      extrinsics="exo camera identity" if kind == "exo" else "unavailable: no estimated left eye",
                      overlay_reference=str(camera["source"] / "video.mp4"))
        shared.write_json(folder / "camera.json", report)
        if kind == "exo":
            exo_report = report
        else:
            counts[setting] = report["rendered_pixels"]
    shared.write_json(output / "render.json", dict(skipped, body_camera=None,
        missing_body_policy="entire clip white; human model inference skipped",
        missing_ego_overlay_policy="unchanged recorded ego RGB", ego_overlay_crf=args.ego_overlay_crf,
        exo_fisheye=exo_report, rendered_pixels=counts))


def run(args, inputs, inference_root, output, *, resources=None):
    skipped_path = inference_root / "body_skipped.json"
    if skipped_path.is_file():
        saved = load_npz(inference_root / "camera_inputs.npz")
        if ((inference_root / "human.npz").exists()
                or not np.allclose(saved["exo_w2c"], inputs["source"]["Es"])
                or not np.allclose(saved["ego_w2c"], inputs["targets"][0]["Es"])):
            raise ValueError("Skipped body and prepared cameras disagree")
        render_skipped(args, inputs, shared.read_json(skipped_path), output)
        return
    human = load_human(inference_root / "human.npz", args.body_model_root,
                       device=args.device, batch_size=args.body_batch_size, resources=resources)
    saved = load_npz(inference_root / "camera_inputs.npz")
    source, meta = inputs["source"], inputs["meta"]
    n = meta["num_frames"]
    if (not np.array_equal(human["source_frame_numbers"], meta["source_frame_numbers"])
            or human["vertices"].shape[0] != n or human["observed"].shape != (n,)
            or not np.allclose(saved["exo_w2c"], source["Es"])
            or not np.allclose(saved["ego_w2c"], inputs["targets"][0]["Es"])):
        raise ValueError("Saved body and prepared cameras/timeline disagree")
    colored, display, exo_display = (build_display_assets(args) if resources is None
                                   else resources.display_assets(args))
    if (human["vertices"].shape[1:] != colored["vertices"].shape
            or not np.array_equal(human["faces"], colored["faces"])):
        raise ValueError("Body4D topology differs from the harmonic SMPL-X color reference")
    fps = meta["fps"]
    exo_fisheye_report = render_exo_fisheye(args, inputs, human, exo_display, output, fps)
    counts = {}
    for target in inputs["targets"]:
        print(f"Rendering {target['setting']} from estimated left eye", flush=True)
        reference = reference_frames(target, n, fps)
        folder = output / target["setting"]
        folder.mkdir()
        c2exo, exo2camera = left_eye_camera(human["joints"], source["Es"], target["Es"],
                                           head_rotation=human["head_rotation"], offset=args.eye_offset)
        renderer = cameras.CameraRenderer(target, args)
        coverage_masks, pixels = [], []
        with torch.inference_mode(), ExitStack() as stack:
            write = stack.enter_context(shared.video_writer(folder / "ego_body.mp4", target["image_hw"], fps, args.ffmpeg))
            write_overlay = stack.enter_context(shared.video_writer(
                folder / "ego_overlay.mp4", target["image_hw"], fps, args.ffmpeg, crf=args.ego_overlay_crf))
            for i in range(n):
                rgb = np.full((*target["image_hw"], 3), 255, dtype=np.uint8)
                overlay = cv2.resize(reference[i], target["image_hw"][::-1], interpolation=cv2.INTER_AREA)
                coverage = np.zeros(target["image_hw"], dtype=np.float32)
                if human["observed"][i]:
                    body, coverage = renderer.render(human["vertices"][i], exo2camera[i], display)
                    rgb = shared.overlay_rgb(rgb, body, coverage, 1.)
                    overlay = shared.overlay_rgb(overlay, body, coverage, args.overlay_alpha)
                write(rgb)
                write_overlay(overlay)
                coverage_masks.append(coverage > 0)
                pixels.append(int(np.count_nonzero(coverage)))
                if i == 0:
                    shared.write_rgb(folder / "body_000000.jpg", rgb)
                    shared.write_rgb(folder / "ego_overlay_000000.jpg", overlay)
        shared.verify_video(folder / "ego_body.mp4", n, target["image_hw"], fps, args.ffprobe)
        shared.verify_video(folder / "ego_overlay.mp4", n, target["image_hw"], fps, args.ffprobe)
        save_camera(folder, target, exo2camera)
        save_npz(folder / "cameras.npz", camera_to_exo=c2exo, exo_to_camera=exo2camera,
                 calibrated_ego_w2c=target["Es"], calibrated_exo_w2c=source["Es"],
                 source_frame_numbers=meta["source_frame_numbers"], observed=human["observed"])
        save_npz(folder / "coverage.npz", valid_mask=np.stack(coverage_masks),
                 source_frame_numbers=meta["source_frame_numbers"], observed=human["observed"])
        shared.write_json(folder / "camera.json", dict(
            position="estimated SMPL-X anatomical left-eye joint", joint_index=LEFT_EYE_JOINT,
            offset_head_local=args.eye_offset, offset_axes="+X anatomical left, +Y up, +Z forward",
            rotation="recorded Aria RGB camera-to-world rotation expressed in prepared exo axes",
            extrinsics="exo body coordinates to virtual ego camera; NOT dataset world-to-camera",
            coordinate_units="independent SAM-Body4D model units; no scene scale or position fitting",
            camera_model=target["model"], image_hw=list(target["image_hw"]), fps=fps,
            overlay_reference=str(target["source"] / "video.mp4"), overlay_alpha=args.overlay_alpha,
            ego_overlay_crf=args.ego_overlay_crf,
            source_frame_numbers=meta["source_frame_numbers"], scene_alignment=False,
            inverse_projection_max_error_px=renderer.inverse_error,
            rendered_pixels=pixels, missing_frames=np.flatnonzero(~human["observed"]).tolist()))
        counts[target["setting"]] = pixels
    shared.write_json(output / "render.json", dict(
        style=args.style, mesh=display.selection, exo_mesh=exo_display.selection, hands_rendered=False,
        colorization="shared SMPL-X harmonic vertex colors",
        body_camera="left eye with recorded Aria rotation", head_local_offset=args.eye_offset,
        missing_body_policy="white frames; filled estimates retained in inference only",
        exo_fisheye=exo_fisheye_report,
        ego_overlay="estimated body alpha-blended on synchronized recorded ego RGB of the matching lens setting",
        overlay_alpha=args.overlay_alpha, missing_ego_overlay_policy="unchanged recorded ego RGB",
        ego_overlay_crf=args.ego_overlay_crf,
        body_scene_alignment=False, scene_occlusion=False, rendered_pixels=counts))
