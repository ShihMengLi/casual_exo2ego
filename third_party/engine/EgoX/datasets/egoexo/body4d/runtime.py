"""Lazy, process-local models and static assets shared by all of a worker's clips."""

import gc
from pathlib import Path
import traceback


def asset_key(path):
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


class Runtime:
    def __init__(self, device):
        self.device = str(device)
        self._initialized = False
        self._cache = {}

    def cached(self, name, key, factory):
        key = (name, key)
        if key not in self._cache:
            print(f"  Loading shared {name}", flush=True)
            self._cache[key] = factory()
        return self._cache[key]

    def initialize(self):
        if self._initialized:
            return
        import cv2
        import torch

        if not self.device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("SAM-Body4D/mesh rendering requires CUDA; --dry-run works on CPU")
        torch.cuda.set_device(torch.device(self.device))
        torch.set_num_threads(2)
        cv2.setNumThreads(2)
        self._initialized = True
        print(f"  Persistent Body4D worker initialized on {self.device}", flush=True)

    def sam3(self, cfg):
        from sam_body4d.scripts.offline_app import build_sam3_from_config

        return self.cached("SAM3", (asset_key(cfg.sam3.ckpt_path), self.device),
                           lambda: build_sam3_from_config(cfg))

    def body_estimator(self, cfg):
        import torch
        from sam_body4d.scripts.offline_app import load_sam_3d_body, SAM3DBodyEstimator

        key = (asset_key(cfg.sam_3d_body.ckpt_path),
               asset_key(Path(cfg.sam_3d_body.ckpt_path).parent / "model_config.yaml"),
               asset_key(cfg.sam_3d_body.mhr_path), self.device)

        def build():
            model, model_cfg = load_sam_3d_body(cfg.sam_3d_body.ckpt_path,
                device=torch.device(self.device), mhr_path=cfg.sam_3d_body.mhr_path)
            return SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg,
                human_detector=None, human_segmentor=None, fov_estimator=None)

        return self.cached("SAM-3D-Body/MHR", key, build)

    def smplx(self, model_root, *, device=None, num_betas=10, num_expression_coeffs=10):
        import smplx

        device = str(device or self.device)
        key = (asset_key(Path(model_root) / "smplx/SMPLX_NEUTRAL.npz"), device,
               num_betas, num_expression_coeffs)
        return self.cached("SMPL-X", key, lambda: smplx.SMPLX(
            str(Path(model_root) / "smplx"), gender="neutral", use_pca=False,
            flat_hand_mean=True, num_betas=num_betas,
            num_expression_coeffs=num_expression_coeffs).to(device).eval())

    def converter(self, model_root, faces, first_vertices, num_frames):
        import numpy as np
        from sam_body4d.scripts.offline_app import Conversion, MeshOnlyMHRModel

        model = self.smplx(model_root)
        faces = np.asarray(faces, dtype=np.int64)

        def build():
            # Own just one reference mesh, never a view into a clip's vertex array.
            mesh = MeshOnlyMHRModel(faces.copy(), np.array(first_vertices, copy=True))
            return Conversion(mhr_model=mesh, smpl_model=model, method="pytorch",
                              batch_size=min(256, max(num_frames, 1)))

        converter = self.cached("MHR-to-SMPL-X converter", (id(model), faces.tobytes()), build)
        converter._mhr_model.character.mesh.vertices = np.array(first_vertices, dtype=np.float32, copy=True)
        # convert_mhr2smpl creates a fresh fitting solver/parameters for every call.
        # Its cached mappings and mesh edges depend only on topology.
        return model, converter

    def model_sha256(self, path):
        from EgoX.datasets.egohtr.smplx_rendering.render import sha256

        return self.cached("SMPL-X checksum", asset_key(path), lambda: sha256(path))

    def display_assets(self, args):
        from EgoX.datasets.egoexo.body4d.render import build_display_assets

        key = (asset_key(args.body_model_root / "smplx/SMPLX_NEUTRAL.npz"),
               asset_key(args.segmentation), args.style)
        return self.cached("body display assets", key, lambda: build_display_assets(args))

    def release_clip(self):
        # The estimator has interactive-image fields; never retain those between jobs.
        for (name, _), value in self._cache.items():
            if name == "SAM-3D-Body/MHR":
                for field in ("batch", "image_embeddings", "output"):
                    setattr(value, field, None)
                value.prev_prompt = []
        gc.collect()

    def execute(self, args, inputs, phase, output, inference_root):
        self.initialize()
        import torch

        if str(args.device) != self.device:
            raise ValueError("A persistent worker cannot change CUDA devices")
        matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        cudnn_tf32 = torch.backends.cudnn.allow_tf32
        try:
            # OfflineApp/SAM3 enable TF32 on Ampere during import. Apply the same
            # inference policy on later jobs and restore it before rendering.
            if phase == "inference":
                enabled = torch.cuda.get_device_properties(torch.device(self.device)).major >= 8
                torch.backends.cuda.matmul.allow_tf32 = enabled
                torch.backends.cudnn.allow_tf32 = enabled
            with torch.enable_grad(), torch.autocast("cuda", enabled=False):
                if phase == "inference":
                    from EgoX.datasets.egoexo.body4d import inference
                    inference.run(args, inputs, output, resources=self)
                elif phase == "render":
                    from EgoX.datasets.egoexo.body4d import render
                    render.run(args, inputs, inference_root, output, resources=self)
                else:
                    raise ValueError(f"Unknown phase: {phase}")
        except Exception as exc:
            # A failed job's traceback otherwise keeps all its frame tensors alive
            # until after the caller's --continue-on-error handler has run.
            traceback.clear_frames(exc.__traceback__)
            raise
        finally:
            torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
            torch.backends.cudnn.allow_tf32 = cudnn_tf32
            self.release_clip()
