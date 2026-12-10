# Third-party source and assets

Existing implementations and attribution are preserved. No new blanket license
is assigned to third-party source, model weights, or DAVIS videos.

- The bundled engine code includes notices for [Pi3](../third_party/engine/pi3/LICENSE), [SAM-Body4D](../third_party/engine/sam_body4d/LICENSE), and [DiffusionLight](../third_party/engine/EgoX/exo_mannequin/DiffusionLight/LICENSE).
- SAM-Body4D includes notices for [SAM3](../third_party/engine/sam_body4d/models/sam3/LICENSE), [MHR](../third_party/engine/sam_body4d/third_party/MHR/LICENSE), [DINOv3](../third_party/engine/sam_body4d/models/sam_3d_body/dinov3/LICENSE.md), [diffusion_vas](../third_party/engine/sam_body4d/models/diffusion_vas/LICENSE), and [Depth Anything V2](../third_party/engine/sam_body4d/models/diffusion_vas/models/Depth_Anything_V2/LICENSE).
- `third_party/h3` contains the local Musubi/MiniMax H3 implementation. Its
  upstream source/license provenance must be resolved before public distribution;
  the supplied source did not contain a top-level Musubi license file.
- SMPL-X and other model assets have their own redistribution terms.
- The example inputs and generated videos are derived from DAVIS. See the [dataset licenses and video credits](DATASET_LICENSES.md).

This package does not grant additional rights to upstream assets. Preserve the
applicable notices when distributing permitted components. The source archive
includes the example clips and generated videos. Model weights are distributed separately.

## MiniMax H3

The [MiniMax H3 Community License](MiniMax-H3/NOTICE) covers the
H3 Ref2VA base model and our ego-view adapter (`weights/ego_adapter.safetensors`).
Its territorial limits, use restrictions (Section V), and Acceptable Use Policy
(Exhibit A) apply. For use in an excluded territory, [request authorization from MiniMax](https://platform.minimax.io/h3-license).

MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.

See the [source of the bundled tokenizer and processor files](../third_party/h3/src/musubi_tuner/minimax_h3/assets/text_encoder/ASSET_PROVENANCE.md).
