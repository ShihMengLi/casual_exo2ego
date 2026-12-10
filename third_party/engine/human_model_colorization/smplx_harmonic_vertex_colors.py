"""Task-aware harmonic SMPL-X vertex colorization helpers."""
from pathlib import Path
import json
import numpy as np
from matplotlib import colors as mpl_colors
from scipy import sparse
from scipy.sparse.linalg import spsolve

BODY_MODELS = Path(__file__).resolve().parents[1] / "sam_body4d/body_models"


def compute_smplx_harmonic_vertex_colors(
    model_path=BODY_MODELS / "smplx/SMPLX_NEUTRAL.npz",
    segmentation_path=BODY_MODELS / "smplx_vert_segmentation.json",
    palm_sign=1.0,
    left_palm_sign=None,
    right_palm_sign=None,
    add_vertex_id_perturbation=True,
    forearm_side_contrast=1.0,
    hip_to_foot_gradient=1.0,
    leg_front_back_contrast=1.0,
    leg_back_dim=0.34,
    transition_smooth_iters=8,
    transition_smooth_alpha=0.42,
):

    # Task-aware harmonic SMPL-X colorization for ego-view hands and arms.

    model_path = Path(model_path)
    segmentation_path = Path(segmentation_path)
    
    # Left/right hands are mirrored, so palm/back normal orientation is side-specific.
    # If one side is swapped, override only that side and rerun.
    palm_sign = float(palm_sign)
    left_palm_sign = float(palm_sign if left_palm_sign is None else left_palm_sign)
    right_palm_sign = float(-palm_sign if right_palm_sign is None else right_palm_sign)
    add_vertex_id_perturbation = bool(add_vertex_id_perturbation)
    task_harmonic_forearm_side_contrast = float(forearm_side_contrast)
    task_harmonic_hip_to_foot_gradient = float(hip_to_foot_gradient)
    task_harmonic_leg_front_back_contrast = float(leg_front_back_contrast)
    task_harmonic_leg_back_dim = float(leg_back_dim)
    task_harmonic_transition_smooth_iters = int(transition_smooth_iters)
    task_harmonic_transition_smooth_alpha = float(transition_smooth_alpha)
    
    finger_names = ["thumb", "index", "middle", "ring", "pinky"]
    finger_joint_suffixes = {
        "thumb": ["Thumb1", "Thumb2", "Thumb3"],
        "index": ["Index1", "Index2", "Index3"],
        "middle": ["Middle1", "Middle2", "Middle3"],
        "ring": ["Ring1", "Ring2", "Ring3"],
        "pinky": ["Pinky1", "Pinky2", "Pinky3"],
    }
    # Twenty semantic anchor patches, using Sasha Trubetskoy's 20-color palette
    # without the extra black/white utility colors.
    sashamaps_20_hex = {
        "red": "#e6194b",
        "green": "#3cb44b",
        "yellow": "#ffe119",
        "blue": "#4363d8",
        "orange": "#f58231",
        "purple": "#911eb4",
        "cyan": "#46f0f0",
        "magenta": "#f032e6",
        "lime": "#bcf60c",
        "pink": "#fabebe",
        "teal": "#008080",
        "lavender": "#e6beff",
        "brown": "#9a6324",
        "beige": "#fffac8",
        "maroon": "#800000",
        "mint": "#aaffc3",
        "olive": "#808000",
        "apricot": "#ffd8b1",
        "navy": "#000075",
        "grey": "#808080",
    }
    sashamaps_20_rgb = {
        name: np.asarray(mpl_colors.to_rgb(hex_code), dtype=np.float32)
        for name, hex_code in sashamaps_20_hex.items()
    }
    anchor_color_patches = {
        "left_thumb": sashamaps_20_rgb["red"],
        "left_index": sashamaps_20_rgb["maroon"],
        "left_middle": sashamaps_20_rgb["orange"],
        "left_ring": sashamaps_20_rgb["pink"],
        "left_pinky": sashamaps_20_rgb["yellow"],
        "left_elbow_front": sashamaps_20_rgb["apricot"],
        "left_elbow_back": sashamaps_20_rgb["brown"],
        "right_thumb": sashamaps_20_rgb["green"],
        "right_index": sashamaps_20_rgb["cyan"],
        "right_middle": sashamaps_20_rgb["blue"],
        "right_ring": sashamaps_20_rgb["purple"],
        "right_pinky": sashamaps_20_rgb["magenta"],
        "right_elbow_front": sashamaps_20_rgb["teal"],
        "right_elbow_back": sashamaps_20_rgb["navy"],
        "left_hip_leg": sashamaps_20_rgb["olive"],
        "left_knee": sashamaps_20_rgb["mint"],
        "left_foot": sashamaps_20_rgb["lime"],
        "right_hip_leg": sashamaps_20_rgb["beige"] * 0.78,  # dimmed beige; original #fffac8 is too close to white
        "right_knee": sashamaps_20_rgb["lavender"],
        "right_foot": sashamaps_20_rgb["grey"],
    }
    def anchor_rgb(name):
        return anchor_color_patches[name]
    
    
    left_finger_palette = np.stack([anchor_rgb(f"left_{finger}") for finger in finger_names]).astype(np.float32)
    right_finger_palette = np.stack([anchor_rgb(f"right_{finger}") for finger in finger_names]).astype(np.float32)
    print(f"using {len(anchor_color_patches)} SashaMaps anchor color patches")
    coarse_part_colors = {
        "head": [0.48, 0.44, 0.56],
        "neck": [0.46, 0.48, 0.56],
        "spine": [0.36, 0.43, 0.50],
        "spine1": [0.38, 0.46, 0.53],
        "spine2": [0.40, 0.48, 0.55],
        "hips": [0.38, 0.43, 0.42],
        "leftShoulder": [0.42, 0.47, 0.54],
        "rightShoulder": [0.36, 0.43, 0.54],
        "leftArm": [0.50, 0.48, 0.42],
        "rightArm": [0.38, 0.46, 0.52],
        "leftUpLeg": [0.34, 0.46, 0.42],
        "rightUpLeg": [0.32, 0.42, 0.46],
        "leftLeg": [0.30, 0.42, 0.36],
        "rightLeg": [0.28, 0.38, 0.42],
        "leftFoot": [0.28, 0.34, 0.32],
        "rightFoot": [0.28, 0.32, 0.36],
        "leftToeBase": [0.26, 0.32, 0.30],
        "rightToeBase": [0.26, 0.30, 0.34],
    }
    
    def zero_based(idx, n):
        idx = np.asarray(idx, dtype=np.int64).copy()
        if idx.size and idx.min() == 1 and idx.max() == n:
            idx -= 1
        return idx
    
    def union_indices(*arrays):
        arrays = [np.asarray(a, dtype=np.int64).reshape(-1) for a in arrays if len(a)]
        if not arrays:
            return np.empty(0, dtype=np.int64)
        return np.array(sorted(set(np.concatenate(arrays).tolist())), dtype=np.int64)
    
    def unique_mesh_edges(faces):
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
        edges = np.sort(edges.astype(np.int64), axis=1)
        return np.unique(edges, axis=0)
    
    def uniform_laplacian(num_vertices, edges):
        data = np.ones(len(edges) * 2, dtype=np.float32)
        row = np.concatenate([edges[:, 0], edges[:, 1]])
        col = np.concatenate([edges[:, 1], edges[:, 0]])
        adj = sparse.coo_matrix((data, (row, col)), shape=(num_vertices, num_vertices)).tocsr()
        deg = np.asarray(adj.sum(axis=1)).ravel()
        return sparse.diags(deg, dtype=np.float32) - adj
    
    def harmonic_field(region_vertices, zero_anchors, one_anchors, fallback=None):
        region_vertices = np.array(sorted(set(np.asarray(region_vertices, dtype=np.int64).tolist())), dtype=np.int64)
        out = np.zeros(num_vertices, dtype=np.float32) if fallback is None else np.asarray(fallback, dtype=np.float32).copy()
        if len(region_vertices) == 0:
            return out
    
        local = {int(v): i for i, v in enumerate(region_vertices)}
        values = np.full(len(region_vertices), np.nan, dtype=np.float32)
        for v in np.asarray(zero_anchors, dtype=np.int64):
            if int(v) in local:
                values[local[int(v)]] = 0.0
        for v in np.asarray(one_anchors, dtype=np.int64):
            if int(v) in local:
                values[local[int(v)]] = 1.0
    
        anchored = np.isfinite(values)
        if anchored.sum() == 0:
            return out
        free = ~anchored
        out[region_vertices[anchored]] = values[anchored]
        if free.sum() == 0:
            return np.clip(out, 0.0, 1.0)
    
        L_sub = L[region_vertices][:, region_vertices].tocsr()
        L_ff = L_sub[free][:, free] + sparse.eye(int(free.sum()), dtype=np.float32) * 1e-8
        rhs = -L_sub[free][:, anchored] @ values[anchored]
        solved = np.asarray(spsolve(L_ff.tocsc(), rhs), dtype=np.float32)
        if np.any(~np.isfinite(solved)):
            solved = np.nan_to_num(solved, nan=float(np.nanmean(values[anchored])), posinf=1.0, neginf=0.0)
        out[region_vertices[free]] = solved
        return np.clip(out, 0.0, 1.0)
    
    def nearest_vertices(candidates, point, k=16):
        candidates = np.asarray(candidates, dtype=np.int64)
        if len(candidates) == 0:
            return candidates
        d = np.linalg.norm(verts[candidates] - np.asarray(point, dtype=np.float32)[None], axis=1)
        return candidates[np.argsort(d)[: min(int(k), len(candidates))]]
    
    def nearest_vertices_to_points(candidates, points, k_per_point=12):
        anchors = []
        for point in np.asarray(points, dtype=np.float32):
            anchors.append(nearest_vertices(candidates, point, k=k_per_point))
        return union_indices(*anchors)
    
    def normalize_vec(v, fallback):
        n = float(np.linalg.norm(v))
        if n < 1e-8:
            return np.asarray(fallback, dtype=np.float32)
        return np.asarray(v, dtype=np.float32) / n
    
    def point_segment_distance(points, a, b):
        points = np.asarray(points, dtype=np.float32)
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-10:
            return np.linalg.norm(points - a[None], axis=1)
        t = np.clip(((points - a[None]) @ ab) / denom, 0.0, 1.0)
        closest = a[None] + t[:, None] * ab[None]
        return np.linalg.norm(points - closest, axis=1)
    
    def distance_to_polyline(points, chain_points):
        chain_points = np.asarray(chain_points, dtype=np.float32)
        distances = [np.linalg.norm(points - p[None], axis=1) for p in chain_points]
        for a, b in zip(chain_points[:-1], chain_points[1:]):
            distances.append(point_segment_distance(points, a, b))
        return np.min(np.stack(distances, axis=1), axis=1)
    
    def vertex_normals(vertices, faces):
        tri = vertices[faces]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals = np.zeros_like(vertices, dtype=np.float32)
        for c in range(3):
            np.add.at(normals, faces[:, c], fn)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
        return normals
    
    
    def smooth_vertex_colors_on_region(rgb, edges, region_vertices, iterations=8, alpha=0.42):
        region_vertices = np.asarray(region_vertices, dtype=np.int64)
        if len(region_vertices) == 0 or iterations <= 0 or alpha <= 0:
            return rgb
        alpha = float(np.clip(alpha, 0.0, 1.0))
        update_mask = np.zeros(len(rgb), dtype=bool)
        update_mask[region_vertices] = True
        row = np.concatenate([edges[:, 0], edges[:, 1]])
        col = np.concatenate([edges[:, 1], edges[:, 0]])
        deg = np.bincount(row, minlength=len(rgb)).astype(np.float32)
        out = np.asarray(rgb, dtype=np.float32).copy()
        for _ in range(int(iterations)):
            neighbor_sum = np.zeros_like(out, dtype=np.float32)
            np.add.at(neighbor_sum, row, out[col])
            neighbor_mean = neighbor_sum / np.maximum(deg[:, None], 1.0)
            out[update_mask] = out[update_mask] * (1.0 - alpha) + neighbor_mean[update_mask] * alpha
        return np.clip(out, 0.0, 1.0)
    
    def id_hash01(indices):
        x = np.asarray(indices, dtype=np.uint32)
        x ^= x >> np.uint32(16)
        x *= np.uint32(0x7feb352d)
        x ^= x >> np.uint32(15)
        x *= np.uint32(0x846ca68b)
        x ^= x >> np.uint32(16)
        return (x.astype(np.float32) / np.float32(np.iinfo(np.uint32).max)).reshape(-1, 1)
    
    smplx_data = np.load(model_path, allow_pickle=True)
    verts = np.asarray(smplx_data["v_template"], dtype=np.float32)
    faces = zero_based(smplx_data["f"], len(verts))
    num_vertices = len(verts)
    seg_raw = json.loads(segmentation_path.read_text())
    seg = {name: zero_based(values, num_vertices) for name, values in seg_raw.items()}
    joint2num = smplx_data["joint2num"].item()
    joints = np.asarray(smplx_data["J_regressor"], dtype=np.float32) @ verts
    edges = unique_mesh_edges(faces)
    L = uniform_laplacian(num_vertices, edges)
    vnormals = vertex_normals(verts, faces)
    
    left_hand_vertices = union_indices(seg["leftHand"], seg["leftHandIndex1"])
    right_hand_vertices = union_indices(seg["rightHand"], seg["rightHandIndex1"])
    left_forearm_vertices = seg["leftForeArm"]
    right_forearm_vertices = seg["rightForeArm"]
    left_upper_arm_vertices = seg["leftArm"]
    right_upper_arm_vertices = seg["rightArm"]
    left_shoulder_vertices = seg["leftShoulder"]
    right_shoulder_vertices = seg["rightShoulder"]
    hip_vertices = seg["hips"]
    left_hip_joint = joints[joint2num["L_Hip"]]
    right_hip_joint = joints[joint2num["R_Hip"]]
    left_hip_mask = np.linalg.norm(verts[hip_vertices] - left_hip_joint[None], axis=1) <= np.linalg.norm(verts[hip_vertices] - right_hip_joint[None], axis=1)
    left_hip_vertices = hip_vertices[left_hip_mask]
    right_hip_vertices = hip_vertices[~left_hip_mask]
    left_armhand_vertices = union_indices(left_hand_vertices, left_forearm_vertices, left_upper_arm_vertices, left_shoulder_vertices)
    right_armhand_vertices = union_indices(right_hand_vertices, right_forearm_vertices, right_upper_arm_vertices, right_shoulder_vertices)
    
    vertex_rgb = np.full((num_vertices, 3), [0.42, 0.45, 0.48], dtype=np.float32)
    for part_name, color in coarse_part_colors.items():
        if part_name in seg:
            vertex_rgb[seg[part_name]] = np.asarray(color, dtype=np.float32)
    
    def colorize_hand_and_forearm(side, hand_vertices, forearm_vertices, upper_arm_vertices, shoulder_vertices, palette):
        prefix = "L" if side == "left" else "R"
        wrist = joints[joint2num[f"{prefix}_Wrist"]]
        elbow = joints[joint2num[f"{prefix}_Elbow"]]
        shoulder = joints[joint2num[f"{prefix}_Shoulder"]]
        hand_pts = verts[hand_vertices]
    
        finger_chains = {
            finger: np.stack([joints[joint2num[f"{prefix}_{suffix}"]] for suffix in finger_joint_suffixes[finger]], axis=0)
            for finger in finger_names
        }
        distances = np.stack([distance_to_polyline(hand_pts, finger_chains[finger]) for finger in finger_names], axis=1)
        nearest_finger = np.argmin(distances, axis=1)
        wrist_anchors = nearest_vertices(hand_vertices, wrist, k=36)
    
        membership_fields = []
        tip_fields = []
        for finger_idx, finger in enumerate(finger_names):
            chain = finger_chains[finger]
            positive = nearest_vertices_to_points(hand_vertices, chain, k_per_point=16)
            assigned = hand_vertices[nearest_finger == finger_idx]
            if len(assigned):
                far_from_wrist = np.linalg.norm(verts[assigned] - wrist[None], axis=1)
                positive = union_indices(positive, assigned[far_from_wrist >= np.percentile(far_from_wrist, 45)])
            negative_parts = [wrist_anchors]
            for other in finger_names:
                if other != finger:
                    negative_parts.append(nearest_vertices_to_points(hand_vertices, finger_chains[other], k_per_point=10))
            membership = harmonic_field(hand_vertices, union_indices(*negative_parts), positive)
            membership_fields.append(membership[hand_vertices])
    
            base_anchors = union_indices(wrist_anchors, nearest_vertices(hand_vertices, chain[0], k=24))
            tip_anchors = nearest_vertices(hand_vertices, chain[-1], k=24)
            tip_fields.append(harmonic_field(hand_vertices, base_anchors, tip_anchors)[hand_vertices])
    
        membership_fields = np.clip(np.stack(membership_fields, axis=1), 0.0, 1.0)
        membership_fields = membership_fields + 1e-4
        finger_weights = membership_fields / membership_fields.sum(axis=1, keepdims=True)
        tip_field = np.sum(finger_weights * np.stack(tip_fields, axis=1), axis=1)
    
        index_base = finger_chains["index"][0]
        pinky_base = finger_chains["pinky"][0]
        side_palm_sign = left_palm_sign if side == "left" else right_palm_sign
        palm_normal = normalize_vec(np.cross(index_base - wrist, pinky_base - wrist), [0.0, 0.0, 1.0]) * side_palm_sign
        normal_score = vnormals[hand_vertices] @ palm_normal
        palm_anchors = hand_vertices[normal_score >= np.percentile(normal_score, 84)]
        back_anchors = hand_vertices[normal_score <= np.percentile(normal_score, 16)]
        palmback_field = harmonic_field(hand_vertices, back_anchors, palm_anchors)[hand_vertices]
    
        identity_rgb = finger_weights @ palette
    
        # The geometry-derived side field is high on the visual back and low on the visual palm.
        # Map high values to vivid dorsal/back color and low values to dark palm color.
        side_t = palmback_field[:, None]
        tip_t = tip_field[:, None]
        cool_back_accent = np.array([0.02, 0.22, 0.95], dtype=np.float32)
        vivid_back_rgb = np.clip(
            identity_rgb * (0.72 + 0.24 * tip_t) + cool_back_accent[None] * 0.18,
            0.0,
            1.0,
        )
        palm_base_rgb = np.array([0.07, 0.12, 0.20], dtype=np.float32)
        palm_blue_gray_rgb = np.array([0.24, 0.34, 0.48], dtype=np.float32)
        palm_blend_rgb = 0.72 * palm_base_rgb + 0.28 * palm_blue_gray_rgb
        dark_palm_rgb = np.clip(
            palm_blend_rgb[None] * (0.86 - 0.08 * tip_t) + identity_rgb * (0.16 + 0.08 * tip_t),
            0.0,
            1.0,
        )
        hand_rgb = np.clip(dark_palm_rgb * (1.0 - side_t) + vivid_back_rgb * side_t, 0.0, 1.0)
        vertex_rgb[hand_vertices] = hand_rgb
    
        other_prefix = "R" if side == "left" else "L"
        other_shoulder = joints[joint2num[f"{other_prefix}_Shoulder"]]
        torso_transition_candidates = union_indices(*(seg[name] for name in ["spine1", "spine2"] if name in seg))
        if len(torso_transition_candidates):
            side_dist = np.linalg.norm(verts[torso_transition_candidates] - shoulder[None], axis=1)
            other_dist = np.linalg.norm(verts[torso_transition_candidates] - other_shoulder[None], axis=1)
            side_torso_vertices = torso_transition_candidates[side_dist <= other_dist]
            if len(side_torso_vertices):
                side_torso_dist = np.linalg.norm(verts[side_torso_vertices] - shoulder[None], axis=1)
                torso_transition_vertices = side_torso_vertices[side_torso_dist <= np.percentile(side_torso_dist, 55)]
            else:
                torso_transition_vertices = np.empty(0, dtype=np.int64)
        else:
            torso_transition_vertices = np.empty(0, dtype=np.int64)
    
        arm_vertices = union_indices(forearm_vertices, upper_arm_vertices, shoulder_vertices, torso_transition_vertices)
        base_arm_rgb = vertex_rgb[arm_vertices].copy()
        wrist_to_elbow_axis = normalize_vec(elbow - wrist, [0.0, 1.0, 0.0])
        shoulder_to_elbow_axis = normalize_vec(elbow - shoulder, [0.0, -1.0, 0.0])
        shoulder_to_wrist_axis = normalize_vec(wrist - shoulder, [0.0, -1.0, 0.0])
        arm_projection = (verts[arm_vertices] - shoulder[None]) @ shoulder_to_wrist_axis
        elbow_projection = float((elbow - shoulder) @ shoulder_to_wrist_axis)
    
        wrist_fallback = np.zeros(num_vertices, dtype=np.float32)
        wrist_projected = (verts[arm_vertices] - wrist[None]) @ wrist_to_elbow_axis
        wrist_span = float((elbow - wrist) @ wrist_to_elbow_axis)
        if abs(wrist_span) > 1e-8:
            wrist_fallback[arm_vertices] = np.clip(wrist_projected / wrist_span, 0.0, 1.0)
        shoulder_fallback = np.zeros(num_vertices, dtype=np.float32)
        shoulder_projected = (verts[arm_vertices] - shoulder[None]) @ shoulder_to_elbow_axis
        shoulder_span = float((elbow - shoulder) @ shoulder_to_elbow_axis)
        if abs(shoulder_span) > 1e-8:
            shoulder_fallback[arm_vertices] = np.clip(shoulder_projected / shoulder_span, 0.0, 1.0)
    
        wrist_arm_anchors = nearest_vertices(arm_vertices, wrist, k=40)
        elbow_arm_anchors = nearest_vertices(arm_vertices, elbow, k=56)
        torso_arm_anchors = nearest_vertices(torso_transition_vertices if len(torso_transition_vertices) else shoulder_vertices, shoulder, k=64)
        wrist_to_elbow_field = harmonic_field(arm_vertices, wrist_arm_anchors, elbow_arm_anchors, fallback=wrist_fallback)[arm_vertices]
        shoulder_to_elbow_field = harmonic_field(arm_vertices, torso_arm_anchors, elbow_arm_anchors, fallback=shoulder_fallback)[arm_vertices]
    
        wrist_hand_mask = np.isin(hand_vertices, wrist_anchors)
        wrist_hand_vertices = hand_vertices[wrist_hand_mask]
        if len(wrist_hand_vertices):
            wrist_hand_rgb = hand_rgb[wrist_hand_mask]
            wrist_hand_offsets = verts[wrist_hand_vertices] - wrist[None]
            arm_offsets = verts[arm_vertices] - wrist[None]
            wrist_hand_radial = wrist_hand_offsets - (wrist_hand_offsets @ wrist_to_elbow_axis)[:, None] * wrist_to_elbow_axis[None]
            arm_radial = arm_offsets - (arm_offsets @ wrist_to_elbow_axis)[:, None] * wrist_to_elbow_axis[None]
            radial_dist = np.linalg.norm(arm_radial[:, None, :] - wrist_hand_radial[None, :, :], axis=2)
            wrist_color_by_vertex = wrist_hand_rgb[np.argmin(radial_dist, axis=1)]
        else:
            wrist_color_by_vertex = np.repeat(hand_rgb.mean(axis=0, keepdims=True), len(arm_vertices), axis=0)
    
        arm_side_score = vnormals[arm_vertices] @ palm_normal
        if len(arm_side_score):
            side_lo, side_hi = np.percentile(arm_side_score, [12, 88])
        else:
            side_lo, side_hi = 0.0, 1.0
        if side_hi > side_lo:
            arm_side_field = np.clip((arm_side_score - side_lo) / (side_hi - side_lo), 0.0, 1.0).astype(np.float32)
        else:
            arm_side_field = np.full(len(arm_vertices), 0.5, dtype=np.float32)
        side_contrast = np.clip(task_harmonic_forearm_side_contrast, 0.0, 2.0)
        side_mix = np.clip((arm_side_field[:, None] - 0.5) * (1.0 + 0.55 * side_contrast) + 0.5, 0.0, 1.0)
    
        # Low side_mix is the front/palm-facing side; high side_mix is the back/dorsal side.
        elbow_front_rgb = anchor_rgb(f"{side}_elbow_front")
        elbow_back_rgb = anchor_rgb(f"{side}_elbow_back")
        elbow_color_by_vertex = elbow_front_rgb[None] * (1.0 - side_mix) + elbow_back_rgb[None] * side_mix
        distal_rgb = wrist_color_by_vertex * (1.0 - wrist_to_elbow_field[:, None]) + elbow_color_by_vertex * wrist_to_elbow_field[:, None]
        proximal_rgb = base_arm_rgb * (1.0 - shoulder_to_elbow_field[:, None]) + elbow_color_by_vertex * shoulder_to_elbow_field[:, None]
        distal_mask = arm_projection >= elbow_projection
        arm_rgb = np.where(distal_mask[:, None], distal_rgb, proximal_rgb)
        harmonic_lift = np.maximum(wrist_to_elbow_field, shoulder_to_elbow_field)
        arm_rgb *= 0.92 + 0.08 * np.sin(np.pi * harmonic_lift)[:, None]
        vertex_rgb[arm_vertices] = np.clip(arm_rgb, 0.0, 1.0)
    
    def colorize_hip_to_feet():
        gradient_strength = np.clip(task_harmonic_hip_to_foot_gradient, 0.0, 1.0)
        torso_vertices = union_indices(*(seg[name] for name in ["spine", "spine1", "spine2"] if name in seg))
        lower_body_vertices = union_indices(
            torso_vertices,
            hip_vertices,
            seg["leftUpLeg"],
            seg["leftLeg"],
            seg["leftFoot"],
            seg["leftToeBase"],
            seg["rightUpLeg"],
            seg["rightLeg"],
            seg["rightFoot"],
            seg["rightToeBase"],
        )
        if len(lower_body_vertices) == 0:
            return
    
        def toe_tip_anchors(prefix, toe_key, fallback_point):
            ankle = joints[joint2num[f"{prefix}_Ankle"]]
            toe_vertices = seg[toe_key] if toe_key in seg else lower_body_vertices
            toe_center = verts[toe_vertices].mean(axis=0) if len(toe_vertices) else fallback_point
            foot_forward_axis = normalize_vec(toe_center - ankle, fallback_point - ankle)
            toe_forward_score = (verts[toe_vertices] - ankle[None]) @ foot_forward_axis
            if len(toe_forward_score):
                toe_tip_cutoff = np.percentile(toe_forward_score, 82)
                anchors = toe_vertices[toe_forward_score >= toe_tip_cutoff]
                if len(anchors) < min(36, len(toe_vertices)):
                    anchors = toe_vertices[np.argsort(toe_forward_score)[-min(36, len(toe_vertices)):]]
                return anchors
            return nearest_vertices(lower_body_vertices, fallback_point, k=40)
    
        upper_torso_point = joints[joint2num["Spine3"]] if "Spine3" in joint2num else verts[torso_vertices].mean(axis=0)
        upper_torso_candidates = torso_vertices if len(torso_vertices) else lower_body_vertices
        anchor_sets = {
            "upper_torso": nearest_vertices(upper_torso_candidates, upper_torso_point, k=72),
            "left_hip_leg": nearest_vertices(left_hip_vertices if len(left_hip_vertices) else lower_body_vertices, joints[joint2num["L_Hip"]], k=48),
            "left_knee": nearest_vertices(lower_body_vertices, joints[joint2num["L_Knee"]], k=48),
            "left_foot": toe_tip_anchors("L", "leftToeBase", joints[joint2num["L_Foot"]]),
            "right_hip_leg": nearest_vertices(right_hip_vertices if len(right_hip_vertices) else lower_body_vertices, joints[joint2num["R_Hip"]], k=48),
            "right_knee": nearest_vertices(lower_body_vertices, joints[joint2num["R_Knee"]], k=48),
            "right_foot": toe_tip_anchors("R", "rightToeBase", joints[joint2num["R_Foot"]]),
        }
        upper_torso_rgb = vertex_rgb[anchor_sets["upper_torso"]].mean(axis=0).astype(np.float32)
        anchor_color_by_name = {name: anchor_rgb(name) for name in anchor_sets if name != "upper_torso"}
        anchor_color_by_name["upper_torso"] = upper_torso_rgb
        anchor_names = list(anchor_sets.keys())
        membership_fields = []
        for name in anchor_names:
            other_anchors = union_indices(*(anchor_sets[other] for other in anchor_names if other != name))
            field = harmonic_field(lower_body_vertices, other_anchors, anchor_sets[name])
            membership_fields.append(field[lower_body_vertices])
        lower_weights = np.clip(np.stack(membership_fields, axis=1), 0.0, 1.0) + 1e-6
        lower_weights /= lower_weights.sum(axis=1, keepdims=True)
        lower_anchor_rgb = np.stack([anchor_color_by_name[name] for name in anchor_names]).astype(np.float32)
        lower_rgb = lower_weights @ lower_anchor_rgb
        lower_rgb = vertex_rgb[lower_body_vertices] * (1.0 - gradient_strength) + lower_rgb * gradient_strength
    
        front_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        lower_front_score = vnormals[lower_body_vertices] @ front_axis
        if len(lower_front_score):
            front_lo, front_hi = np.percentile(lower_front_score, [12, 88])
        else:
            front_lo, front_hi = 0.0, 1.0
        if front_hi > front_lo:
            lower_front_field = np.clip((lower_front_score - front_lo) / (front_hi - front_lo), 0.0, 1.0).astype(np.float32)
        else:
            lower_front_field = np.full(len(lower_body_vertices), 0.5, dtype=np.float32)
        fb_contrast = np.clip(task_harmonic_leg_front_back_contrast, 0.0, 2.0)
        front_mix = np.clip((lower_front_field[:, None] - 0.5) * (1.0 + 0.55 * fb_contrast) + 0.5, 0.0, 1.0)
        back_dim = np.clip(task_harmonic_leg_back_dim, 0.0, 0.85) * fb_contrast
        front_lift = 0.08 * fb_contrast
        lower_side_scale = 1.0 - back_dim * (1.0 - front_mix) + front_lift * front_mix
        lower_rgb = np.clip(lower_rgb * lower_side_scale, 0.0, 1.0)
        vertex_rgb[lower_body_vertices] = lower_rgb
    
    colorize_hip_to_feet()
    colorize_hand_and_forearm("left", left_hand_vertices, left_forearm_vertices, left_upper_arm_vertices, left_shoulder_vertices, left_finger_palette)
    colorize_hand_and_forearm("right", right_hand_vertices, right_forearm_vertices, right_upper_arm_vertices, right_shoulder_vertices, right_finger_palette)
    
    transition_smooth_vertices = union_indices(
        seg["neck"],
        seg["spine"],
        seg["spine1"],
        seg["spine2"],
        hip_vertices,
        left_shoulder_vertices,
        right_shoulder_vertices,
        left_upper_arm_vertices,
        right_upper_arm_vertices,
    )
    vertex_rgb = smooth_vertex_colors_on_region(
        vertex_rgb,
        edges,
        transition_smooth_vertices,
        iterations=task_harmonic_transition_smooth_iters,
        alpha=task_harmonic_transition_smooth_alpha,
    )
    
    left_right_fallback = np.zeros(num_vertices, dtype=np.float32)
    left_right_fallback[right_armhand_vertices] = 1.0
    left_right_identity_field = harmonic_field(union_indices(left_armhand_vertices, right_armhand_vertices), left_armhand_vertices, right_armhand_vertices, fallback=left_right_fallback)
    
    if add_vertex_id_perturbation:
        high_priority = union_indices(left_armhand_vertices, right_armhand_vertices)
        perturb = (id_hash01(high_priority) - 0.5) * np.array([[0.018, 0.013, 0.016]], dtype=np.float32)
        vertex_rgb[high_priority] = np.clip(vertex_rgb[high_priority] + perturb, 0.0, 1.0)
    
    face_rgb = np.clip(vertex_rgb[faces].mean(axis=1), 0.0, 1.0)
    result = {
        "vertex_rgb": vertex_rgb.astype(np.float32),
        "face_rgb": face_rgb.astype(np.float32),
        "faces": faces.astype(np.int32),
        "vertices": verts.astype(np.float32),
        "left_hand_vertices": left_hand_vertices,
        "right_hand_vertices": right_hand_vertices,
        "left_forearm_vertices": left_forearm_vertices,
        "right_forearm_vertices": right_forearm_vertices,
        "left_upper_arm_vertices": left_upper_arm_vertices,
        "right_upper_arm_vertices": right_upper_arm_vertices,
        "left_shoulder_vertices": left_shoulder_vertices,
        "right_shoulder_vertices": right_shoulder_vertices,
        "left_hip_vertices": left_hip_vertices,
        "right_hip_vertices": right_hip_vertices,
        "left_right_identity_field": left_right_identity_field.astype(np.float32),
        "anchor_names": np.asarray(list(anchor_color_patches.keys())),
        "anchor_rgb": np.stack([anchor_color_patches[name] for name in anchor_color_patches]).astype(np.float32),
    }

    return result
