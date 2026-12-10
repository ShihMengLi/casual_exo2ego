"""CPU geometry for SMPL-X eye cameras and visible-surface correspondences."""
from pathlib import Path

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation


class HeadModel:
    """Exact SMPL-X skeletal FK, using the same neutral model as Body4D.

    Eye joints 23/24 are eyeball centers, not the extra surface landmarks.
    No eye-gaze rotation or horizon correction is applied to the camera.
    """

    def __init__(self, path):
        self.path = Path(path)
        with np.load(path, allow_pickle=False) as z:
            regressor = z["J_regressor"].astype(np.float64)
            template = z["v_template"].astype(np.float64)
            shapes = z["shapedirs"]
            self.joint_template = regressor @ template
            self.joint_shapes = np.einsum("jv,vck->jck", regressor, shapes[..., :10])
            self.joint_expressions = np.einsum("jv,vck->jck", regressor, shapes[..., 300:310])
            self.parents = z["kintree_table"][0].astype(np.int64)
            self.parents[0] = -1
            self.faces = z["f"].astype(np.int32)
            weights = z["weights"]
            head = weights[:, [15, 22, 23, 24]].sum(axis=1)
            torso = weights[:, [3, 6, 9, 12, 13, 14]].sum(axis=1)
            self.regions = np.zeros(len(self.faces), np.int8)
            self.regions[torso[self.faces].mean(axis=1) > .5] = 2
            self.regions[head[self.faces].mean(axis=1) > .5] = 1
            self.head_faces = self.faces[self.regions == 1]
            # Small independent mesh reconstruction checks parameter/mesh conventions.
            self.check_ids = np.unique(np.r_[np.linspace(0, len(template)-1, 20, dtype=int),
                                             9120, 9448, 9929])
            self.check_template = template[self.check_ids]
            self.check_shapes = shapes[self.check_ids, :, :10].copy()
            self.check_expressions = shapes[self.check_ids, :, 300:310].copy()
            self.check_pose_dirs = z["posedirs"][self.check_ids].astype(np.float64)
            self.check_weights = weights[self.check_ids].astype(np.float64)

    def evaluate(self, params):
        n = len(params["global_orient"])
        pose = np.zeros((n, 55, 3))
        for name, start, count in (("global_orient", 0, 1), ("body_pose", 1, 21),
                                   ("jaw_pose", 22, 1), ("leye_pose", 23, 1),
                                   ("reye_pose", 24, 1), ("left_hand_pose", 25, 15),
                                   ("right_hand_pose", 40, 15)):
            if name in params:
                pose[:, start:start+count] = params[name].reshape(n, count, 3)
        local = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(n, 55, 3, 3)
        rest = (self.joint_template[None] +
                np.einsum("nk,jck->njc", params["betas"], self.joint_shapes) +
                np.einsum("nk,jck->njc", params.get("expression", np.zeros((n, 10))),
                          self.joint_expressions))
        rotations = np.empty_like(local)
        joints = np.empty_like(rest)
        rotations[:, 0] = local[:, 0]
        joints[:, 0] = rest[:, 0]
        for j in range(1, 55):
            parent = self.parents[j]
            rotations[:, j] = rotations[:, parent] @ local[:, j]
            joints[:, j] = joints[:, parent] + np.einsum(
                "nij,nj->ni", rotations[:, parent], rest[:, j] - rest[:, parent])
        joints += params["transl"][:, None]
        eyes = joints[:, [23, 24]]
        # SMPL-X rest axes: +X anatomical left, +Y up, +Z face forward.
        # OpenCV eye camera: +X right, +Y down, +Z face forward (det=+1).
        camera_rotation = rotations[:, 15] @ np.diag([-1., -1., 1.])
        return eyes, camera_rotation, (rest, joints, rotations, local)

    def check_vertices(self, params, vertices, tolerance=1e-3):
        # Body4D's saved float32 meshes/parameters differ by fractions of a
        # millimeter from float64 FK. This guard checks conventions, not fit quality.
        _, _, (rest, joints, rotations, local) = self.evaluate(params)
        shaped = (self.check_template[None] +
                  np.einsum("nk,vck->nvc", params["betas"], self.check_shapes) +
                  np.einsum("nk,vck->nvc", params.get("expression", np.zeros((len(rest), 10))),
                            self.check_expressions))
        posed = shaped + np.einsum("nk,vck->nvc", (local[:, 1:] - np.eye(3)).reshape(len(rest), -1),
                                  self.check_pose_dirs)
        rotated = np.einsum("vj,njab,nvb->nva", self.check_weights, rotations, posed)
        offsets = joints - np.einsum("njab,njb->nja", rotations, rest)
        reconstructed = rotated + np.einsum("vj,nja->nva", self.check_weights, offsets)
        error = float(np.max(np.linalg.norm(reconstructed - vertices[:, self.check_ids], axis=-1)))
        if not np.isfinite(error) or error > tolerance:
            raise ValueError(f"SMPL-X parameters do not reproduce stored meshes: max error {error:g} m")
        return error


def resize_intrinsics(K, source_hw, target_hw):
    """Pixel-center convention used by OpenCV resize, with no crop."""
    out = np.array(K, dtype=np.float64, copy=True)
    for axis, scale in enumerate(np.asarray(target_hw)[::-1] / np.asarray(source_hw)[::-1]):
        out[..., axis, :] *= scale
        out[..., axis, 2] += .5 * (scale - 1)
    return out


def resize_masks(masks, hw):
    h, w = masks.shape[-2:]
    yi = np.minimum(((np.arange(hw[0]) + .5) * h / hw[0]).astype(int), h-1)
    xi = np.minimum(((np.arange(hw[1]) + .5) * w / hw[1]).astype(int), w-1)
    return masks[..., yi[:, None], xi[None, :]].astype(bool)


@njit(cache=True)
def rasterize(vertices, faces, regions, observed, K, h, w):
    """Two-sided z-buffer; all bodies occlude, only visible front surfaces match.

    Integer image coordinates denote pixel centers. Perspective-correct Z is
    interpolated as reciprocal depth. Triangles behind the camera are skipped.
    """
    depth = np.full((h, w), np.inf)
    owner = np.full((h, w), -1, np.int32)
    region = np.zeros((h, w), np.int8)
    for person in range(len(vertices)):
        if not observed[person]:
            continue
        for f in range(len(faces)):
            a, b, c = faces[f]
            v0, v1, v2 = vertices[person, a], vertices[person, b], vertices[person, c]
            z0, z1, z2 = v0[2], v1[2], v2[2]
            if min(z0, z1, z2) <= 1e-6:
                continue
            x0, y0 = K[0, 0]*v0[0]/z0+K[0, 2], K[1, 1]*v0[1]/z0+K[1, 2]
            x1, y1 = K[0, 0]*v1[0]/z1+K[0, 2], K[1, 1]*v1[1]/z1+K[1, 2]
            x2, y2 = K[0, 0]*v2[0]/z2+K[0, 2], K[1, 1]*v2[1]/z2+K[1, 2]
            det = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
            if abs(det) < 1e-10:
                continue
            xmin, xmax = max(0, int(np.ceil(min(x0,x1,x2)))), min(w-1, int(np.floor(max(x0,x1,x2))))
            ymin, ymax = max(0, int(np.ceil(min(y0,y1,y2)))), min(h-1, int(np.floor(max(y0,y1,y2))))
            for y in range(ymin, ymax+1):
                for x in range(xmin, xmax+1):
                    a0 = ((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/det
                    a1 = ((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/det
                    a2 = 1-a0-a1
                    if min(a0,a1,a2) < -1e-7:
                        continue
                    z = 1/(a0/z0+a1/z1+a2/z2)
                    if z < depth[y,x]:
                        depth[y,x], owner[y,x], region[y,x] = z, person, regions[f]
    return depth, owner, region


def depth_edges(depth, relative=.03):
    edges = ~np.isfinite(depth) | (depth <= 0)
    for axis in (0, 1):
        a, b = [slice(None)]*2, [slice(None)]*2
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        jump = np.abs(depth[a]-depth[b]) > relative*np.minimum(depth[a],depth[b])
        edges[a] |= jump
        edges[b] |= jump
    return edges
