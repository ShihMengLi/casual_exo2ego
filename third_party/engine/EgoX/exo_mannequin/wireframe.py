"""Stable quad-style edge selection and depth-tested surface wire rendering."""

from __future__ import annotations

import numpy as np


def quad_edge_mask(vertices, faces):
    """Hide diagonals of disjoint, reasonably rectangular triangle pairs.

    This infers a display grid, not the original authoring topology. Selection
    happens once on the rest template so edges do not change during animation.
    Columns correspond to the edge opposite each triangle vertex (barycentrics).
    Unpaired triangles, boundaries, and nonmanifold edges remain visible.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    edges = {}
    for fi, face in enumerate(faces):
        for opposite in range(3):
            a, b = sorted((int(face[(opposite + 1) % 3]), int(face[(opposite + 2) % 3])))
            edges.setdefault((a, b), []).append((fi, opposite))
    candidates = [(*uses[0], *uses[1], a, b) for (a, b), uses in edges.items() if len(uses) == 2]
    mask = np.ones((len(faces), 3), dtype=bool)
    if not candidates:
        return mask, 0
    candidates = np.asarray(candidates, dtype=np.int64)
    f0, e0, f1, e1, a, b = candidates.T
    c, d = faces[f0, e0], faces[f1, e1]
    quad = vertices[np.stack((a, c, b, d), axis=1)]
    sides = np.roll(quad, -1, axis=1) - quad
    lengths = np.linalg.norm(sides, axis=-1)
    unit = sides / np.maximum(lengths[..., None], 1e-12)
    corner_cos = -(unit * np.roll(unit, 1, axis=1)).sum(-1)
    turns = np.cross(unit, np.roll(unit, -1, axis=1))
    normal = turns.sum(1)
    convex = ((turns * normal[:, None]).sum(-1) > 1e-8).all(1)
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    normal_dot = (normals[f0] * normals[f1]).sum(-1)
    acceptable = convex & (np.abs(corner_cos).max(1) < 0.8) & (normal_dot > 0.5) & (lengths.min(1) > 1e-10)
    cost = (corner_cos ** 2).mean(1) + 0.25 * (1.0 - normal_dot)
    used = np.zeros(len(faces), dtype=bool)
    pairs = 0
    for index in np.argsort(cost, kind="stable"):
        if not acceptable[index]:
            continue
        i, ei, j, ej = candidates[index, :4]
        if used[i] or used[j]:
            continue
        mask[i, ei] = mask[j, ej] = False
        used[i] = used[j] = True
        pairs += 1
    return mask, pairs


def render_wireframe(image_hw, vertices_camera, intrinsics, faces, vertex_rgb,
                     edge_mask, *, device, antialias_scale=2,
                     wire_color=(30, 30, 30), wire_width=0.5,
                     lighting=None, camera_rotation=None, near=0.03,
                     vertex_region_scores=None, region_palette=None,
                     return_region_coverage=False):
    """Return premultiplied RGB, visible face count, and body coverage.

    Edge strokes are shaded from the frontmost rasterized triangle, so hidden
    limbs/back surfaces never draw through the body. No scene depth is used.
    wire_width is the total stroke width measured in final output pixels.
    Optional region scores classify the SAME visible surface samples: region 0
    keeps shaded wires, and regions 1..N use flat palette colors without wires.
    Classification precedes antialiasing, so a body/hand seam cannot expose the
    background. return_region_coverage adds an (H,W,N) fractional coverage array.
    """
    import torch
    import torch.nn.functional as functional
    from pytorch3d.renderer import (
        BlendParams, DirectionalLights, HardPhongShader, Materials,
        MeshRasterizer, RasterizationSettings, TexturesVertex,
    )
    from pytorch3d.structures import Meshes
    from pytorch3d.utils import cameras_from_opencv_projection

    height, width = image_hw
    scale = antialias_scale
    verts = torch.as_tensor(vertices_camera, dtype=torch.float32, device=device)
    faces = torch.as_tensor(faces, dtype=torch.int64, device=device)
    edge_mask = torch.as_tensor(edge_mask, dtype=torch.bool, device=device)
    region_scores = palette = None
    if vertex_region_scores is not None:
        region_scores = torch.as_tensor(vertex_region_scores, dtype=torch.float32, device=device)
        palette = torch.as_tensor(region_palette, dtype=torch.float32, device=device)
        if (region_scores.ndim != 2 or region_scores.shape[0] != len(verts)
                or region_scores.shape[1] < 2 or palette.shape != (region_scores.shape[1], 3)
                or not bool(torch.isfinite(region_scores).all()) or bool((region_scores < 0).any())
                or bool((region_scores.sum(-1) <= 0).any())
                or not bool(torch.isfinite(palette).all()) or bool(((palette < 0) | (palette > 255)).any())):
            raise ValueError('Expected nonnegative per-vertex region scores and an RGB 0..255 palette')
        palette = palette / 255.
    elif region_palette is not None or return_region_coverage:
        raise ValueError('Region palette/coverage requires vertex_region_scores')
    k = torch.as_tensor(intrinsics, dtype=torch.float32, device=device).clone()
    k[:2] *= scale
    camera = cameras_from_opencv_projection(
        R=torch.eye(3, device=device)[None], tvec=torch.zeros((1, 3), device=device),
        camera_matrix=k[None],
        image_size=torch.tensor([[height * scale, width * scale]], dtype=torch.float32, device=device),
    )
    mesh = Meshes(verts=[verts], faces=[faces], textures=TexturesVertex(verts_features=[vertex_rgb]))
    rasterizer = MeshRasterizer(cameras=camera, raster_settings=RasterizationSettings(
        image_size=(height * scale, width * scale), faces_per_pixel=1,
        # Tiny tolerance closes floating-point cracks along shared edges.
        # Without it, an exactly-on-edge sample can miss both front triangles
        # and incorrectly expose a surface behind them (especially on CPU).
        blur_radius=1e-8, clip_barycentric_coords=True,
        cull_backfaces=False, z_clip_value=near, cull_to_frustum=True,
        perspective_correct=True, max_faces_per_bin=50000,
    ))
    shader = HardPhongShader(
        device=device, cameras=camera,
        lights=DirectionalLights(device=device, direction=((0, 0, -1),),
            ambient_color=((0.45,) * 3,), diffuse_color=((0.65,) * 3,), specular_color=((0.0,) * 3,)),
        materials=Materials(device=device, specular_color=((0.0,) * 3,), shininess=16),
        blend_params=BlendParams(background_color=(0, 0, 0)),
    )
    fragments = rasterizer(mesh)
    face_ids = fragments.pix_to_face[0, ..., 0]
    valid = face_ids >= 0
    if lighting is None:
        rendered = shader(fragments, mesh)[0, ..., :3].clamp(0, 1)
    else:
        from pytorch3d.ops import interpolate_face_attributes
        from lighting import linear_to_srgb
        if camera_rotation is None:
            raise ValueError("Environment lighting requires the current world-to-camera rotation.")
        radiance = lighting.shade_vertices(mesh.verts_normals_packed(), camera_rotation, vertex_rgb)
        pixels = interpolate_face_attributes(fragments.pix_to_face, fragments.bary_coords, radiance[faces])
        rendered = linear_to_srgb(pixels[0, ..., 0, :]).clamp(0, 1)
        rendered[~valid] = 0
    if bool(valid.any()):
        # Homogeneous line equations remain valid when an original triangle
        # crosses the camera plane. Dividing its vertices by clamped Z (or
        # using signed barycentrics as distances) creates false strokes on
        # close ego-view limbs with vertices behind the camera.
        ids = face_ids[valid]
        homogeneous = verts @ k.T
        tri = homogeneous[faces]
        lines = torch.cross(tri[:, [1, 2, 0]], tri[:, [2, 0, 1]], dim=-1)
        lengths = lines[..., :2].norm(dim=-1)
        yx = torch.nonzero(valid).to(torch.float32)
        pixels = torch.cat((yx[:, [1, 0]] + 0.5, torch.ones_like(yx[:, :1])), dim=-1)
        distances = (lines[ids] * pixels[:, None]).sum(-1).abs() / lengths[ids].clamp_min(1e-12)
        distances = distances.masked_fill(lengths[ids] <= 1e-12, float("inf"))
        distances = distances.masked_fill(~edge_mask[ids], float("inf"))
        distance = distances.min(-1).values
        stroke = (wire_width * scale / 2 + 0.5 - distance).clamp(0, 1)
        line_rgb = torch.tensor(wire_color, device=device, dtype=torch.float32) / 255.0
        rendered[valid] = rendered[valid] * (1 - stroke[:, None]) + line_rgb * stroke[:, None]
    coverage = valid.float()
    region_coverage = None
    if region_scores is not None:
        from pytorch3d.ops import interpolate_face_attributes
        evidence = interpolate_face_attributes(fragments.pix_to_face, fragments.bary_coords,
                                               region_scores[faces])[0, ..., 0, :]
        regions = evidence.argmax(dim=-1)
        flat = valid & (regions > 0)
        # Override after wire shading: segmented fingers/palms stay flat and
        # unlit. Body samples and hand samples partition one shared silhouette.
        rendered[flat] = palette[regions[flat]]
        if return_region_coverage:
            region_coverage = functional.one_hot(regions, region_scores.shape[1]).float()
            region_coverage *= valid[..., None]
    if scale > 1:
        rendered = functional.interpolate(rendered.permute(2, 0, 1)[None], size=image_hw, mode="area")[0].permute(1, 2, 0)
        coverage = functional.interpolate(coverage[None, None], size=image_hw, mode="area")[0, 0]
        if region_coverage is not None:
            region_coverage = functional.interpolate(region_coverage.permute(2, 0, 1)[None],
                size=image_hw, mode="area")[0].permute(1, 2, 0)
    rgb = (rendered * 255).round().to(torch.uint8).cpu().numpy()
    count = int(torch.unique(face_ids[valid]).numel())
    result = (rgb, count, coverage.cpu().numpy())
    if return_region_coverage:
        return (*result, region_coverage.cpu().numpy())
    return result
