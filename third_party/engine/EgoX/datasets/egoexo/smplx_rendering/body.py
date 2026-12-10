"""Reconstruct Ego-Exo4D-HM using the release's SMPL-H and hand conventions."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from EgoX.datasets.egohtr.smplx_rendering import geometry, render as shared
from EgoX.datasets.nymeria_dataset.smplx_rendering import colors

FILENAME = "points_triangulated_world_results_merged.npz"
VIEW_EXCLUDED_PARTS = {"ego": ("head", "neck"), "exo": ()}
PARAMETERS = {"trans": 3, "root_orient": 3, "pose_body": 63,
              "hand_pose": 90, "betas_per_frame": 16}


def load_human(path, frame_numbers):
    """Index take-relative rows; absent/invalid rows stay on the RGB timeline."""
    frames = np.asarray(frame_numbers, dtype=np.int64)
    n = len(frames)
    result = {k: np.zeros((n, width), dtype=np.float32) for k, width in PARAMETERS.items()}
    result.update(render_valid=np.zeros(n, dtype=bool), source=str(path),
                  reasons=np.full(n, "missing_take", dtype=object))
    if not path.is_file():
        return result
    with np.load(path, allow_pickle=False) as data:
        valid = data["valid"]
        if valid.ndim != 2 or valid.shape[0] != 1 or not np.isin(valid, [0, 1]).all():
            raise ValueError(f"Invalid HM validity array: {path}")
        total = valid.shape[1]
        present = (frames >= 0) & (frames < total)
        ids = frames[present]
        result["reasons"][:] = "outside_take_timeline"
        result["reasons"][present] = np.where(valid[0, ids].astype(bool), "valid", "invalid_optimization")
        result["render_valid"][present] = valid[0, ids].astype(bool)
        finite = np.ones(n, dtype=bool)
        for key, width in PARAMETERS.items():
            values = data[key]
            if values.shape != (1, total, width):
                raise ValueError(f"Unexpected HM {key} shape: {values.shape}")
            result[key][present] = values[0, ids]
            finite &= np.isfinite(result[key]).all(axis=1)
        result["reasons"][result["render_valid"] & ~finite] = "nonfinite_parameters"
        result["render_valid"] &= finite
    return result


def build_display_mesh(faces, reference, vertex_colors, segmentation, style, *, view, no_hands=False):
    """Hide head/neck in ego views and optionally remove/cap hands in all views."""
    excluded = VIEW_EXCLUDED_PARTS[view] + (geometry.HAND_PARTS if no_hands else ())
    selected, keep = geometry.select_body_faces(
        faces, segmentation, len(reference), excluded_parts=excluded)
    closed, closure = geometry.cap_body_mesh(selected, reference)
    selection = dict(excluded_parts=list(excluded), head_rendered="head" not in excluded,
                     neck_rendered="neck" not in excluded,
                     hands_rendered=not no_hands, retained_vertices=int(keep.sum()),
                     original_faces=len(faces), retained_faces=len(selected), closure=closure,
                     cut_policy="Head/neck removed and capped in ego; retained in exo; "
                                + ("hands/fingers removed and wrists capped in every view" if no_hands
                                   else "hands retained in every view"))
    edge_mask = None
    if style == "quad-wireframe":
        edge_mask, selection["wireframe"] = shared.body_wire_edges(reference, selected, closed)
    return SimpleNamespace(faces=closed, colors=vertex_colors, edge_mask=edge_mask, selection=selection)


def load_model(model_path, reference_path, device):
    """Match official BodyModel: male SMPL-H, 16 betas, 45 PCA terms/hand.

    The released hand_pose is PCA coefficients, despite the dataset card's
    axis-angle description. The official model borrows SMPL-X's PCA/mean and
    pads shapedirs so the smplx package does not silently clamp betas to ten.
    """
    import smplx
    from smplx.utils import Struct

    with np.load(model_path, allow_pickle=False) as data:
        values = {k: data[k] for k in data.files}
    if values["v_template"].shape != (6890, 3) or values["shapedirs"].shape != (6890, 3, 16):
        raise ValueError("Require the release-compatible SMPL-H male model with 16 shape coefficients")
    with np.load(reference_path, allow_pickle=False) as data:
        for key in ("hands_componentsl", "hands_componentsr", "hands_meanl", "hands_meanr"):
            values[key] = data[key]
    values["shapedirs"] = np.pad(values["shapedirs"], ((0, 0), (0, 0), (0, smplx.SMPL.SHAPE_SPACE_DIM - 16)))
    model = smplx.SMPLH(str(model_path), data_struct=Struct(**values), gender="male",
                        num_betas=16, num_pca_comps=45, use_pca=True, flat_hand_mean=False)
    return model.eval().to(device)


class BodyAssets:
    def __init__(self, args):
        self.device = args.device
        self.model = load_model(args.smplh_model, args.smplx_reference, args.device)
        self.model_sha256 = shared.sha256(args.smplh_model)
        reference = self.model.v_template.detach().cpu().numpy()
        vertex_colors, self.colorization = colors.shared_smpl_colors(
            len(reference), model_path=args.smplx_reference,
            segmentation_path=args.color_segmentation, transfer_path=args.color_transfer)
        segmentation = shared.read_json(args.segmentation)
        self.by_view = {view: build_display_mesh(self.model.faces, reference, vertex_colors,
                                               segmentation, args.style, view=view, no_hands=args.no_hands)
                        for view in VIEW_EXCLUDED_PARTS}

    def reconstruct(self, human, indices):
        import torch

        def tensor(key):
            return torch.as_tensor(human[key][indices], dtype=torch.float32, device=self.device)

        with torch.inference_mode():
            hands = tensor("hand_pose")
            output = self.model(transl=tensor("trans"), global_orient=tensor("root_orient"),
                                body_pose=tensor("pose_body"), betas=tensor("betas_per_frame"),
                                left_hand_pose=hands[:, :45], right_hand_pose=hands[:, 45:])
        vertices = output.vertices.cpu().numpy()
        if not np.isfinite(vertices).all():
            raise ValueError("SMPL-H reconstruction produced nonfinite vertices")
        return vertices
