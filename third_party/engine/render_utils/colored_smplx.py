"""SMPL-X mesh rendering helpers."""

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from pytorch3d.renderer import (
    BlendParams,
    DirectionalLights,
    HardPhongShader,
    Materials,
    MeshRasterizer,
    RasterizationSettings,
    TexturesVertex,
)
from pytorch3d.structures import Meshes
from pi3.utils import ego_camera_utils


SMPLX_PART_PRESETS = {
    "upper_body": (
        "spine",
        "spine1",
        "spine2",
        "neck",
        "head",
        "leftShoulder",
        "leftArm",
        "leftForeArm",
        "leftHand",
        "leftHandIndex1",
        "rightShoulder",
        "rightArm",
        "rightForeArm",
        "rightHand",
        "rightHandIndex1",
    ),
    "lower_body": (
        "hips",
        "leftUpLeg",
        "leftLeg",
        "leftFoot",
        "leftToeBase",
        "rightUpLeg",
        "rightLeg",
        "rightFoot",
        "rightToeBase",
    ),
    "torso": ("spine", "spine1", "spine2"),
    "arms": (
        "leftShoulder",
        "leftArm",
        "leftForeArm",
        "leftHand",
        "leftHandIndex1",
        "rightShoulder",
        "rightArm",
        "rightForeArm",
        "rightHand",
        "rightHandIndex1",
    ),
    "hands": ("leftHand", "leftHandIndex1", "rightHand", "rightHandIndex1"),
    "left_arm": (
        "leftShoulder",
        "leftArm",
        "leftForeArm",
        "leftHand",
        "leftHandIndex1",
    ),
    "right_arm": (
        "rightShoulder",
        "rightArm",
        "rightForeArm",
        "rightHand",
        "rightHandIndex1",
    ),
    "left_hand": ("leftHand", "leftHandIndex1"),
    "right_hand": ("rightHand", "rightHandIndex1"),
}


def _tensor_to_numpy(value, dtype=None):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _scale_intrinsics(K, scale):
    if torch.is_tensor(K):
        K_scaled = K.detach().clone().to(dtype=torch.float32)
        K_scaled[0, 0] *= scale
        K_scaled[0, 2] *= scale
        K_scaled[1, 1] *= scale
        K_scaled[1, 2] *= scale
        return K_scaled
    K_scaled = _tensor_to_numpy(K, dtype=np.float32).copy()
    K_scaled[0, 0] *= scale
    K_scaled[0, 2] *= scale
    K_scaled[1, 1] *= scale
    K_scaled[1, 2] *= scale
    return K_scaled


def _normalize_background_color(background_color):
    color = _tensor_to_numpy(background_color, dtype=np.float32).reshape(-1)
    if color.shape[0] != 3:
        raise ValueError(
            f"Expected background_color to have 3 values, got shape {color.shape}"
        )
    if color.max(initial=0.0) > 1.0:
        color = color / 255.0
    return tuple(float(x) for x in np.clip(color, 0.0, 1.0))


def _as_float_tensor(value, device):
    if torch.is_tensor(value):
        return value.to(device=device, dtype=torch.float32)
    return torch.as_tensor(np.asarray(value), dtype=torch.float32, device=device)


def _as_int64_tensor(value, device):
    if torch.is_tensor(value):
        return value.to(device=device, dtype=torch.int64)
    return torch.as_tensor(np.asarray(value), dtype=torch.int64, device=device)


def _prepare_rgb_frame_tensor(rgb_frame, image_hw, device):
    if torch.is_tensor(rgb_frame):
        rgb = rgb_frame.to(device=device)
    else:
        rgb = torch.as_tensor(np.asarray(rgb_frame), device=device)
    expected_shape = (int(image_hw[0]), int(image_hw[1]), 3)
    if tuple(rgb.shape) != expected_shape:
        raise ValueError(
            f"Expected rgb_frame shape {expected_shape}, got {tuple(rgb.shape)}"
        )
    if rgb.dtype == torch.uint8:
        return rgb.clone()

    rgb = torch.nan_to_num(rgb.to(dtype=torch.float32), nan=0.0, posinf=255.0, neginf=0.0)
    if bool((rgb.max() <= 1.0).detach().cpu().item()):
        rgb = rgb * 255.0
    return rgb.clamp(0.0, 255.0).round().to(dtype=torch.uint8)


def _resize_hwc_tensor_area(image_hwc, size_hw):
    image_chw = image_hwc.permute(2, 0, 1)[None].to(dtype=torch.float32)
    resized = torch.nn.functional.interpolate(image_chw, size=size_hw, mode="area")
    return resized[0].permute(1, 2, 0)


def _format_render_output(rendered_u8_t, return_tensor):
    if return_tensor:
        return rendered_u8_t
    return rendered_u8_t.detach().cpu().numpy()


def _format_render_mask(render_mask_t, return_tensor):
    if return_tensor:
        return render_mask_t
    return render_mask_t.detach().cpu().numpy()


def _resolve_smplx_part_vertex_ids(
    body_parts_to_render,
    vertex_segmentation,
    num_vertices,
):
    """Resolve semantic SMPL-X part selectors to zero-based vertex IDs."""
    if body_parts_to_render is None or (
        isinstance(body_parts_to_render, str)
        and body_parts_to_render in {"full_body", "all"}
    ):
        return None
    if vertex_segmentation is None:
        raise TypeError(
            "vertex_segmentation is required when body_parts_to_render is not "
            "'full_body'."
        )
    if isinstance(vertex_segmentation, (str, Path)):
        segmentation_path = Path(vertex_segmentation)
        vertex_segmentation = json.loads(segmentation_path.read_text())
    if not isinstance(vertex_segmentation, Mapping):
        raise TypeError(
            "vertex_segmentation must be a part-to-vertex mapping or a JSON path."
        )

    requested_parts = (
        [body_parts_to_render]
        if isinstance(body_parts_to_render, str)
        else list(body_parts_to_render)
    )
    if not requested_parts:
        raise ValueError("body_parts_to_render must contain at least one part.")
    expanded_parts = []
    for part_name in requested_parts:
        if not isinstance(part_name, str):
            raise TypeError("Each body part selector must be a string.")
        expanded_parts.extend(SMPLX_PART_PRESETS.get(part_name, (part_name,)))
    expanded_parts = tuple(dict.fromkeys(expanded_parts))
    missing_parts = [
        name for name in expanded_parts if name not in vertex_segmentation
    ]
    if missing_parts:
        available_parts = ", ".join(sorted(vertex_segmentation))
        preset_names = ", ".join(sorted(SMPLX_PART_PRESETS))
        raise KeyError(
            f"Unknown SMPL-X body parts {missing_parts}. Presets: {preset_names}. "
            f"Segmentation parts: {available_parts}."
        )

    if not vertex_segmentation:
        raise ValueError("vertex_segmentation must not be empty.")
    all_segmented_ids = np.concatenate(
        [
            _tensor_to_numpy(vertex_ids, dtype=np.int64).reshape(-1)
            for vertex_ids in vertex_segmentation.values()
        ]
    )
    segmentation_offset = int(
        all_segmented_ids.size > 0
        and all_segmented_ids.min() == 1
        and all_segmented_ids.max() == num_vertices
    )
    selected_vertex_ids = np.unique(
        np.concatenate(
            [
                _tensor_to_numpy(
                    vertex_segmentation[name], dtype=np.int64
                ).reshape(-1)
                for name in expanded_parts
            ]
        )
    ) - segmentation_offset
    if selected_vertex_ids.size == 0:
        raise ValueError(f"SMPL-X body parts {expanded_parts} contain no vertices.")
    if selected_vertex_ids.min() < 0 or selected_vertex_ids.max() >= num_vertices:
        raise ValueError(
            "SMPL-X vertex segmentation contains IDs outside the rendered vertex array."
        )
    return selected_vertex_ids


def render_colored_smplx_pytorch3d(
    image_hw,
    vertices_world,
    ego_w2c,
    ego_K,
    ego_dist,
    faces_to_render,
    vertex_rgb_float,
    device="cuda",
    near=0.03,
    antialias_scale=1,
    ambient=0.52,
    diffuse=0.62,
    specular=0.0,
    use_lighting=True,
    camera_model="aria_fisheye",
    coord_xform="opencv",
    background_color=(0.0, 0.0, 0.0),
    rgb_frame=None,
    overlay_on_rgb=False,
    overlay_alpha=1.0,
    return_tensor=False,
    return_mask=False,
    body_parts_to_render="full_body",
    vertex_segmentation=None,
):
    """Render a colored SMPL-X mesh on a configurable RGB canvas.

    Preferred call style renders world-space vertices with the ego camera:

        render_colored_smplx_pytorch3d(
            image_hw, vertices_world, w2c, K, dist, faces, vertex_rgb, ...
        )

    If return_tensor=True, the first return value is a torch.uint8 tensor with
    shape (H, W, 3) on the render device. Otherwise it remains a NumPy uint8
    array for backward compatibility. If return_mask=True, a float coverage
    mask with shape (H, W) is appended to the usual ``(image, face_count)``
    return tuple.

    body_parts_to_render may be "full_body" (the default), a preset from
    SMPLX_PART_PRESETS (for example "upper_body" or "left_hand"), an exact
    segmentation part name, or an iterable of those selectors. A
    vertex_segmentation mapping or JSON path is required for partial rendering.
    Only faces whose three vertices belong to the selected parts are rendered.
    """
    if camera_model not in {"aria_fisheye", "pinhole"}:
        raise ValueError(f"Unsupported camera_model={camera_model!r}.")
    if camera_model == "aria_fisheye" and ego_dist is None:
        raise TypeError("ego_dist is required for camera_model='aria_fisheye'.")

    height, width = image_hw
    height, width = int(height), int(width)
    device = torch.device(device)
    base_rgb_t = None
    if overlay_on_rgb:
        if rgb_frame is None:
            raise TypeError("rgb_frame is required when overlay_on_rgb=True.")
        base_rgb_t = _prepare_rgb_frame_tensor(rgb_frame, (height, width), device)
    overlay_alpha = float(np.clip(overlay_alpha, 0.0, 1.0))
    scale = max(int(antialias_scale), 1)
    render_h, render_w = height * scale, width * scale
    bg_color = _normalize_background_color(background_color)
    vertex_rgb_t = _as_float_tensor(vertex_rgb_float, device).clamp(0.0, 1.0)

    verts_t = _as_float_tensor(vertices_world, device)
    if verts_t.ndim != 2 or verts_t.shape[-1] != 3:
        raise ValueError(
            f"Expected vertices_world shape (V, 3), got {tuple(verts_t.shape)}"
        )

    faces_t_all = _as_int64_tensor(faces_to_render, device)
    if faces_t_all.ndim != 2 or faces_t_all.shape[1] != 3:
        raise ValueError(
            f"Expected faces_to_render shape (F, 3), got {tuple(faces_t_all.shape)}"
        )
    if faces_t_all.numel() and (
        bool((faces_t_all.min() < 0).detach().cpu().item())
        or bool((faces_t_all.max() >= len(verts_t)).detach().cpu().item())
    ):
        raise ValueError("faces_to_render contains vertex IDs outside vertices_world.")
    selected_vertex_ids = _resolve_smplx_part_vertex_ids(
        body_parts_to_render,
        vertex_segmentation,
        len(verts_t),
    )
    if selected_vertex_ids is not None:
        selected_vertex_mask = torch.zeros(
            len(verts_t), dtype=torch.bool, device=device
        )
        selected_vertex_mask[
            torch.as_tensor(selected_vertex_ids, dtype=torch.int64, device=device)
        ] = True
        faces_t_all = faces_t_all[selected_vertex_mask[faces_t_all].all(dim=1)]
    valid_vertices = torch.isfinite(verts_t).all(dim=1)
    valid_faces = valid_vertices[faces_t_all].all(dim=1)
    if not bool(valid_faces.any().detach().cpu().item()):
        empty_mask_t = torch.zeros(
            (height, width), device=device, dtype=torch.float32
        )
        if overlay_on_rgb:
            output = _format_render_output(base_rgb_t, return_tensor)
            if return_mask:
                return output, 0, _format_render_mask(empty_mask_t, return_tensor)
            return output, 0
        bg_u8_t = torch.tensor(bg_color, device=device, dtype=torch.float32)
        bg_u8_t = (bg_u8_t * 255.0).round().clamp(0, 255).to(dtype=torch.uint8)
        bg_u8_t = bg_u8_t.view(1, 1, 3).expand(height, width, 3).clone()
        output = _format_render_output(bg_u8_t, return_tensor)
        if return_mask:
            return output, 0, _format_render_mask(empty_mask_t, return_tensor)
        return output, 0

    faces_t = faces_t_all[valid_faces]
    verts_t = torch.nan_to_num(verts_t, nan=0.0, posinf=0.0, neginf=0.0)
    ego_K_render = _scale_intrinsics(ego_K, scale)
    if camera_model == "aria_fisheye":
        cameras = ego_camera_utils.build_aria_fisheye_camera(
            ego_w2c=ego_w2c,
            ego_K=ego_K_render,
            ego_dist12=ego_dist,
            image_hw=(render_h, render_w),
            device=device,
            # PyTorch3D FishEyeCameras rasterize this path correctly in NDC;
            # screen-space fisheye intrinsics can cull/rasterize to no pixels.
            intrinsics_space="ndc",
            coord_xform=coord_xform,
        )
    else:
        cameras = ego_camera_utils.build_pinhole_camera(
            ego_w2c=ego_w2c,
            ego_K=ego_K_render,
            image_hw=(render_h, render_w),
            device=device,
            intrinsics_space="screen",
            coord_xform=coord_xform,
        )
    mesh = Meshes(
        verts=[verts_t],
        faces=[faces_t],
        textures=TexturesVertex(verts_features=[vertex_rgb_t]),
    )

    raster_settings = RasterizationSettings(
        image_size=(render_h, render_w),
        faces_per_pixel=1,
        cull_backfaces=False,
        z_clip_value=near,
        cull_to_frustum=True,
        max_faces_per_bin=50000,
    )
    lights = DirectionalLights(
        device=device,
        direction=((0.0, 0.0, -1.0),),
        ambient_color=((float(ambient), float(ambient), float(ambient)),),
        diffuse_color=((float(diffuse), float(diffuse), float(diffuse)),),
        specular_color=((float(specular), float(specular), float(specular)),),
    )
    materials = Materials(
        device=device,
        specular_color=((float(specular), float(specular), float(specular)),),
        shininess=16,
    )
    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
    shader = HardPhongShader(
        device=device,
        cameras=cameras,
        lights=lights,
        materials=materials,
        blend_params=BlendParams(background_color=bg_color),
    )

    fragments = rasterizer(mesh)
    render_mask_t = fragments.pix_to_face[0, ..., 0] >= 0
    if use_lighting:
        rendered = shader(fragments, mesh)[0, ..., :3].clamp(0.0, 1.0)
    else:
        rendered = mesh.sample_textures(fragments)[0, ..., 0, :3].clamp(0.0, 1.0)
        bg = torch.tensor(bg_color, device=device, dtype=torch.float32)
        rendered = torch.where(render_mask_t[..., None], rendered, bg)
    rendered_u8_t = (rendered * 255.0).round().clamp(0, 255).to(dtype=torch.uint8)
    if scale > 1:
        rendered_u8_t = _resize_hwc_tensor_area(rendered_u8_t, (height, width))
        rendered_u8_t = rendered_u8_t.round().clamp(0, 255).to(dtype=torch.uint8)
        render_mask_t = torch.nn.functional.interpolate(
            render_mask_t[None, None].to(dtype=torch.float32),
            size=(height, width),
            mode="area",
        )[0, 0]
    else:
        render_mask_t = render_mask_t.to(dtype=torch.float32)
    if overlay_on_rgb:
        alpha = (render_mask_t * overlay_alpha).clamp(0.0, 1.0)[..., None]
        rendered_u8_t = (
            rendered_u8_t.to(dtype=torch.float32) * alpha
            + base_rgb_t.to(dtype=torch.float32) * (1.0 - alpha)
        ).round().clamp(0, 255).to(dtype=torch.uint8)
    visible_faces = fragments.pix_to_face[fragments.pix_to_face >= 0]
    face_count = int(torch.unique(visible_faces).numel()) if visible_faces.numel() else 0
    output = _format_render_output(rendered_u8_t, return_tensor)
    if return_mask:
        return output, face_count, _format_render_mask(render_mask_t, return_tensor)
    return output, face_count


render_colored_smplx_pytorch3d_black_frame = render_colored_smplx_pytorch3d
