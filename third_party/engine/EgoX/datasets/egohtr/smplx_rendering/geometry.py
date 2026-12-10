"""Camera geometry and mesh selection for calibrated EgoHTR body renders."""

import numpy as np

from EgoX.datasets.egohtr.fisheye_camera import project_fisheye624


HAND_PARTS = ("leftHand", "leftHandIndex1", "rightHand", "rightHandIndex1")
EXCLUDED_PARTS = ("head", "neck", *HAND_PARTS)
VIEW_EXCLUDED_PARTS = {"ego_cam0": EXCLUDED_PARTS, "exo_cam0": HAND_PARTS}


def resize_intrinsics(K, source_hw, target_hw):
    """Resize integer-centered OpenCV pixels, preserving the field of view."""
    sy, sx = np.asarray(target_hw) / np.asarray(source_hw)
    out = np.asarray(K, dtype=np.float64).copy()
    out[..., 0, :] *= sx
    out[..., 1, :] *= sy
    out[..., 0, 2] += .5 * sx - .5
    out[..., 1, 2] += .5 * sy - .5
    return out


def resize_fisheye(params, source_hw, target_hw):
    sy, sx = np.asarray(target_hw) / np.asarray(source_hw)
    if not np.isclose(sx, sy):
        raise ValueError("FISHEYE624 requires uniform image scaling")
    out = np.asarray(params, dtype=np.float64).copy()
    out[..., 0] *= sx
    out[..., 1:3] = (out[..., 1:3] + .5) * sx - .5
    return out


def select_body_faces(faces, segmentation, num_vertices, *, excluded_parts=EXCLUDED_PARTS):
    """Exclude every face touching the requested parts, including seams.

    Restrict to explicitly retained segments as well, so unlabelled internal
    mouth/eye geometry cannot survive the head removal.
    """
    missing = set(excluded_parts) - set(segmentation)
    if missing:
        raise ValueError(f"Missing excluded SMPL-X segments: {sorted(missing)}")
    ids = np.concatenate([np.asarray(v, dtype=np.int64) for v in segmentation.values()])
    offset = int(ids.min() == 1 and ids.max() == num_vertices)
    if ids.min() < offset or ids.max() >= num_vertices + offset:
        raise ValueError("Segmentation vertex IDs do not match the model")
    keep = np.zeros(num_vertices, dtype=bool)
    for name, values in segmentation.items():
        if name not in excluded_parts:
            keep[np.asarray(values, dtype=np.int64) - offset] = True
    for name in excluded_parts:
        keep[np.asarray(segmentation[name], dtype=np.int64) - offset] = False
    selected = np.asarray(faces, dtype=np.int64)[keep[faces].all(axis=1)]
    if not len(selected):
        raise ValueError("Body selection removed every face")
    return selected, keep


def _mesh_edges(faces):
    """Validate face/edge topology and return consistently oriented edges."""
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("Expected a nonempty triangle mesh")
    sorted_faces = np.sort(faces, axis=1)
    if np.any(np.diff(sorted_faces, axis=1) == 0):
        raise ValueError("Degenerate triangle with repeated vertex IDs")
    if len(np.unique(sorted_faces, axis=0)) != len(faces):
        raise ValueError("Duplicate mesh faces")
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Nonmanifold edge shared by more than two faces")
    directions = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    balance = np.bincount(inverse, weights=directions)
    if np.any(balance[counts == 2] != 0):
        raise ValueError("Inconsistent mesh face winding")
    return edges, inverse, counts


def mesh_boundary_loops(faces):
    """Find disjoint directed loops; reject branched/pinched cut boundaries."""
    edges, inverse, counts = _mesh_edges(faces)
    boundary = edges[counts[inverse] == 1]
    if (len(np.unique(boundary[:, 0])) != len(boundary)
            or len(np.unique(boundary[:, 1])) != len(boundary)
            or set(boundary[:, 0]) != set(boundary[:, 1])):
        raise ValueError("Nonmanifold or branched mesh boundary")
    successor = dict(boundary.tolist())
    loops = []
    while successor:
        start = min(successor)
        loop, current = [], start
        while True:
            loop.append(current)
            current = successor.pop(current)
            if current == start:
                break
        if len(loop) < 3:
            raise ValueError("A boundary must have at least three vertices")
        loops.append(np.asarray(loop, dtype=np.int64))
    return loops


def _cap_projection(points):
    """Find a simple planar projection of a slightly nonplanar cut contour.

    A wrist cut can backtrack in its least-squares plane because adjacent
    boundary vertices lie at different distances along the forearm. Search
    nearby viewing directions instead of triangulating overlapping edges.
    """
    _, singular, axes = np.linalg.svd(points, full_matrices=False)
    if singular[1] <= 1e-10:
        raise ValueError("Cannot cap a collapsed boundary")

    def simple(xy):
        scale = np.max(np.ptp(xy, axis=0))
        tolerance = scale**2 * 1e-12
        if np.any(np.linalg.norm(xy-np.roll(xy, -1, axis=0), axis=1) <= scale*1e-10):
            return False
        for i in range(len(xy)):
            for j in range(i+2, len(xy)):
                if i == 0 and j == len(xy)-1:
                    continue
                a, b = xy[i], xy[(i+1) % len(xy)]
                c, d = xy[j], xy[(j+1) % len(xy)]
                if np.any(np.maximum(np.minimum(a, b), np.minimum(c, d)) >
                          np.minimum(np.maximum(a, b), np.maximum(c, d)) + scale*1e-10):
                    continue
                cross = lambda u, v: u[0]*v[1] - u[1]*v[0]
                turns = np.array([cross(b-a, c-a), cross(b-a, d-a), cross(d-c, a-c), cross(d-c, b-c)])
                signs = np.where(np.abs(turns) <= tolerance, 0, np.sign(turns))
                if signs[0]*signs[1] <= 0 and signs[2]*signs[3] <= 0:
                    return False
        return True

    for degrees in (0, 5, 10, 15, 20, 30, 45, 60):
        angle = np.deg2rad(degrees)
        for phi in ([0.] if degrees == 0 else np.linspace(0, 2*np.pi, 32, endpoint=False)):
            normal = np.cos(angle)*axes[2] + np.sin(angle)*(np.cos(phi)*axes[0] + np.sin(phi)*axes[1])
            horizontal = axes[0] - np.dot(axes[0], normal)*normal
            horizontal /= np.linalg.norm(horizontal)
            vertical = np.cross(normal, horizontal)
            xy = points @ np.stack((horizontal, vertical), axis=-1)
            if simple(xy):
                return xy
    raise ValueError("Cannot find a simple projection of the cut boundary")


def _triangulate_cap(loop, vertices):
    """Ear-clip a cut in a simple planar projection, retaining every vertex.

    Use the opposite winding to the body's boundary. Unlike a center fan,
    this handles concave cut contours (including the left SMPL-X wrist) without
    overlapping triangles in the reference projection. All triangles refer to
    original mesh vertices, so their geometry and colors deform with the body.
    """
    ids = np.asarray(loop[::-1], dtype=np.int64)
    points = np.asarray(vertices[ids], dtype=np.float64)
    points -= points.mean(axis=0)
    xy = _cap_projection(points)
    cross = lambda a, b: a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]
    signed_area = cross(xy, np.roll(xy, -1, axis=0)).sum()
    tolerance = np.max(np.ptp(xy, axis=0))**2 * 1e-12
    if abs(signed_area) <= tolerance:
        raise ValueError("Cannot cap a zero-area boundary")
    orientation = np.sign(signed_area)
    remaining, triangles = list(range(len(ids))), []
    while len(remaining) > 3:
        ears = []
        for j, b in enumerate(remaining):
            a, c = remaining[j-1], remaining[(j+1) % len(remaining)]
            area = orientation*cross(xy[b]-xy[a], xy[c]-xy[a])
            if area <= tolerance:
                continue
            other = [k for k in remaining if k not in (a, b, c)]
            inside = np.ones(len(other), dtype=bool)
            for u, v in ((a, b), (b, c), (c, a)):
                inside &= orientation*cross(xy[v]-xy[u], xy[other]-xy[u]) >= -tolerance
            if inside.any():
                continue
            # Prefer well-shaped ears to avoid unnecessarily thin cap triangles.
            perimeter2 = sum(np.sum((xy[u]-xy[v])**2) for u, v in ((a, b), (b, c), (c, a)))
            ears.append((area/perimeter2, j, (a, b, c)))
        if not ears:
            raise ValueError("Cannot triangulate cut boundary; its projection may self-intersect")
        _, j, triangle = max(ears)
        triangles.append(ids[list(triangle)])
        remaining.pop(j)
    if orientation*cross(xy[remaining[1]]-xy[remaining[0]], xy[remaining[2]]-xy[remaining[0]]) <= tolerance:
        raise ValueError("Degenerate final cap triangle")
    triangles.append(ids[remaining])
    return np.asarray(triangles, dtype=np.int64)


def cap_body_mesh(faces, reference_vertices):
    """Close all semantic cuts and require two opposite incidences per edge."""
    faces = np.asarray(faces, dtype=np.int64)
    vertices = np.asarray(reference_vertices)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.size == 0 or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Invalid reference mesh for capping")
    loops = mesh_boundary_loops(faces)
    caps = [_triangulate_cap(loop, vertices) for loop in loops]
    closed = np.concatenate([faces, *caps]) if caps else faces.copy()
    _, _, counts = _mesh_edges(closed)
    if not np.all(counts == 2):
        raise ValueError("Capped mesh still has open edges")
    report = {"method": "reference_pose_ear_clipping", "watertight": True,
              "winding_consistent": True, "cap_count": len(loops),
              "boundary_loop_sizes": [len(loop) for loop in loops],
              "boundary_edges_before": sum(map(len, loops)), "boundary_edges_after": 0,
              "cap_triangles": len(closed)-len(faces), "rendered_faces": len(closed),
              "added_vertices": 0}
    return closed, report


def unproject_fisheye624(pixels, params):
    """Invert the dataset's full radial/tangential/thin-prism model in float64.

    Newton inversion is checked against the independent dataset projector.
    Call with supported pixels only; the polynomial need not be invertible
    outside the calibrated sensor region.
    """
    params = np.asarray(params, dtype=np.float64)
    target = (np.asarray(pixels, dtype=np.float64) - params[1:3]) / params[0]
    q = target.copy()
    p0, p1 = params[9:11]
    s0, s1, s2, s3 = params[11:15]
    for _ in range(12):
        x, y = q[..., 0], q[..., 1]
        r2 = x*x + y*y
        dot = x*p0 + y*p1
        a, b = s0 + 2*s1*r2, s2 + 2*s3*r2
        residual_x = x*(1+2*dot) + r2*p0 + s0*r2 + s1*r2*r2 - target[..., 0]
        residual_y = y*(1+2*dot) + r2*p1 + s2*r2 + s3*r2*r2 - target[..., 1]
        j00, j01 = 1+2*dot+4*x*p0+2*x*a, 2*x*p1+2*y*p0+2*y*a
        j10, j11 = 2*y*p0+2*x*p1+2*x*b, 1+2*dot+4*y*p1+2*y*b
        det = j00*j11 - j01*j10
        if np.any(np.abs(det) < 1e-12):
            raise ValueError("Singular fisheye distortion inside the valid mask")
        q -= np.stack(((j11*residual_x-j01*residual_y)/det,
                       (j00*residual_y-j10*residual_x)/det), axis=-1)
        if np.max(np.abs(residual_x)) + np.max(np.abs(residual_y)) < 1e-12:
            break
    radius = np.linalg.norm(q, axis=-1)
    theta = np.minimum(radius, 1.4)
    for _ in range(30):
        polynomial = np.ones_like(theta)
        derivative = np.ones_like(theta)
        for i, k in enumerate(params[3:9]):
            term = k * theta**(2*i+2)
            polynomial += term
            derivative += (2*i+3)*term
        if np.any(derivative <= 0):
            raise ValueError("Nonmonotonic radial distortion inside the valid mask")
        step = (theta*polynomial-radius)/derivative
        theta = np.clip(theta-step, 0, np.pi/2-1e-5)
        if np.max(np.abs(step)) < 1e-12:
            break
    scale = np.divide(np.tan(theta), radius, out=np.ones_like(radius), where=radius > 1e-12)
    rays = np.concatenate((q*scale[..., None], np.ones((*q.shape[:-1], 1))), axis=-1)
    error = np.linalg.norm(project_fisheye624(rays, params)-pixels, axis=-1)
    if not np.isfinite(rays).all() or not np.isfinite(error).all() or error.max() > 1e-4:
        raise ValueError(f"Fisheye inversion failed its reprojection check: {error.max()} px")
    return rays, float(error.max())


def fisheye_render_mapping(params, valid_mask, render_size):
    """Render a covering perspective image, then sample it along fisheye rays.

    This preserves curved silhouettes and depth ordering without approximating
    curved fisheye triangles by straight screen-space edges. The intermediate
    canvas covers every saved valid pixel, with padding for bilinear sampling.
    """
    yy, xx = np.nonzero(valid_mask)
    if not len(xx):
        raise ValueError("Camera has no valid pixels")
    rays, error = unproject_fisheye624(np.column_stack((xx, yy)), params)
    extent = np.max(np.abs(rays[:, :2]))
    focal = (render_size-4) / (2*extent)
    center = (render_size-1)/2
    K = np.array([[focal, 0., center], [0., focal, center], [0., 0., 1.]])
    uv = rays[:, :2]*focal + center
    map_x = np.full(valid_mask.shape, -1, dtype=np.float32)
    map_y = np.full(valid_mask.shape, -1, dtype=np.float32)
    map_x[yy, xx], map_y[yy, xx] = uv[:, 0], uv[:, 1]
    return K, map_x, map_y, error


def pinhole_rgb_mapping(K, image_hw, source_params):
    """Sample source fisheye RGB at the exact target pinhole pixel centers."""
    yy, xx = np.indices(image_hw, dtype=np.float64)
    rays = np.stack(((xx-K[0, 2])/K[0, 0], (yy-K[1, 2])/K[1, 1], np.ones_like(xx)), axis=-1)
    uv = project_fisheye624(rays, source_params).astype(np.float32)
    return uv[..., 0], uv[..., 1]
