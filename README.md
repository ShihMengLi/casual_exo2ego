<h1 align="center">Casual Exo2Ego: From Third-Person Recordings to First-Person Videos</h1>

<p align="center">
  <a href="https://shihmengli.github.io/">Meng-Li Shih</a><sup>1</sup> 
  <a href="https://yuhsuanyeh.github.io/">Yu-Hsuan Yeh</a> 
  <a href="https://yulunalexliu.github.io/">Yu-Lun Liu</a><sup>2</sup> 
  <a href="https://homes.cs.washington.edu/~curless/">Brian Curless</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> University of Washington  
  <sup>2</sup> National Yang Ming Chiao Tung University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.16424"><img src="https://img.shields.io/badge/Paper-arXiv-d55c5c?style=flat" alt="Paper on arXiv"></a>
   
  <a href="https://casual-exo2ego.github.io/"><img src="https://img.shields.io/badge/Project%20Page-6bbf59?style=flat" alt="Project Page"></a>
</p>

<p><img src="examples/horsejump-high-captioned.gif" width="100%" alt="A horse and rider jump a hurdle. The third-person recording is on the left and the generated first-person video is on the right."></p>

## Installation

Run these commands from the repository root on x86_64 Linux.
Tested on an NVIDIA H200 with CUDA 12.8.

```bash
conda create -n casual_exo2ego python=3.12 pip
conda activate casual_exo2ego

pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Model weights

Save the weights (about **113 GB**) under `weights/` using the paths below.
Before downloading the H3 weights or the ego-view adapter, check the [MiniMax H3 license](licenses/THIRD_PARTY.md#minimax-h3).

<table>
  <thead>
    <tr>
      <th>Component</th>
      <th>Path under <code>weights/</code></th>
      <th>Access</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3">SAM-Body4D</td>
      <td><code>body/sam3/sam3.pt</code></td>
      <td><a href="https://huggingface.co/facebook/sam3">SAM 3 (request access from Meta)</a></td>
    </tr>
    <tr>
      <td><code>body/moge-2-vitl-normal/model.pt</code></td>
      <td><a href="https://huggingface.co/Ruicheng/moge-2-vitl-normal">MoGe-2 ViT-L</a></td>
    </tr>
    <tr>
      <td><code>body/sam-3d-body-dinov3/{model.ckpt,model_config.yaml,assets/mhr_model.pt}</code></td>
      <td><a href="https://huggingface.co/facebook/sam-3d-body-dinov3">SAM 3D Body (request access from Meta)</a></td>
    </tr>
    <tr>
      <td>Neutral SMPL-X model</td>
      <td><code>body-models/smplx/SMPLX_NEUTRAL.npz</code></td>
      <td><a href="https://smpl-x.is.tue.mpg.de/">SMPL-X downloads</a></td>
    </tr>
    <tr>
      <td>Pi3X</td>
      <td><code>pi3x/{config.json,model.safetensors}</code></td>
      <td><a href="https://huggingface.co/yyfz233/Pi3X">Pi3X</a></td>
    </tr>
    <tr>
      <td rowspan="5">MiniMax H3</td>
      <td>Video model · <code>h3/minimax_h3_ref2va_pruned_bf16.safetensors</code></td>
      <td><a href="https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors">Download from Comfy-Org</a></td>
    </tr>
    <tr>
      <td>DMD · <code>h3/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors</code></td>
      <td><a href="https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI/resolve/bb2bc497cbaca89dadd0bcf1856eed4f8275be20/experimental/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors">Download from drbaph</a></td>
    </tr>
    <tr>
      <td>Video VAE · <code>h3/minimax_h3_video_vae_fp16.safetensors</code></td>
      <td><a href="https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/vae/minimax_h3_video_vae_fp16.safetensors">Download from Comfy-Org</a></td>
    </tr>
    <tr>
      <td>Qwen3-VL encoder · <code>h3/qwen3vl_32b_minimax_h3_bf16.safetensors</code></td>
      <td><a href="https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors">Download from Comfy-Org</a></td>
    </tr>
    <tr>
      <td>Ego-view adapter (task-specific LoRA) · <code>ego_adapter.safetensors</code></td>
      <td><a href="https://huggingface.co/MLShih/casual_exo2ego/resolve/main/weights/ego_adapter.safetensors">Download ego-view adapter</a> · <a href="https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE">MiniMax H3 license</a></td>
    </tr>
  </tbody>
</table>

### Download weights

Run both [download scripts](scripts/) from the repository root.

- **Hugging Face weights.** Request access to [SAM 3](https://huggingface.co/facebook/sam3) and [SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3), then use a token from the approved account.

  ```bash
  python scripts/download_huggingface.py
  ```
- **Neutral SMPL-X model.** Register and accept the license on the [SMPL-X website](https://smpl-x.is.tue.mpg.de/). The script prompts for your SMPL-X email and password.

  ```bash
  python scripts/download_smplx.py
  ```
- **Weight directory layout.**

  ```text
  casual_exo2ego/
  └── weights/
      ├── body/
      │   ├── sam3/
      │   │   └── sam3.pt
      │   ├── moge-2-vitl-normal/
      │   │   └── model.pt
      │   └── sam-3d-body-dinov3/
      │       ├── model.ckpt
      │       ├── model_config.yaml
      │       └── assets/
      │           └── mhr_model.pt
      ├── body-models/
      │   ├── smplx/
      │   │   └── SMPLX_NEUTRAL.npz
      │   └── smplx_vert_segmentation.json
      ├── pi3x/
      │   ├── config.json
      │   └── model.safetensors
      ├── h3/
      │   ├── minimax_h3_ref2va_pruned_bf16.safetensors
      │   ├── minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors
      │   ├── minimax_h3_video_vae_fp16.safetensors
      │   └── qwen3vl_32b_minimax_h3_bf16.safetensors
      └── ego_adapter.safetensors
  ```

You can check your GPU setup with `./run.sh doctor`.

## Quick start

Generate a first-person video using either the [browser demo](#in-the-browser) or the [command line](#from-the-command-line).

### In the browser

```bash
bash demo/launch.sh --port 7860  # Start the local demo.
```

- Open `http://127.0.0.1:7860` to try an example or upload an MP4.
- (Optional) Add `--share` to print a public URL in the terminal.
- Click **Detect people**, then select the person’s box.
- (Optional) Enable **CPU offload** to use less GPU memory.

### From the command line

- **Try the example from the teaser.**

  ```bash
  ./run.sh run --video examples/videos/horsejump-high.mp4 --frames 39
  ```

  **Output video:** `outputs/horsejump-high/generated.mp4`

  (Optional) Add `--cpu-offload` to use less GPU memory.
- **Use your own video.**

  1. **Find the person’s ID (optional).**

     ```bash
     ./run.sh prepare --video /path/to/clip.mp4 --until body
     ```

     Open `outputs/clip/overlay.jpg` for the person’s ID.
  2. **Generate the video.**

     ```bash
     ./run.sh run --video /path/to/clip.mp4 --person-id 1 --start-frame 0 --frames 56  # Person 1 (default), first 56 frames.
     ```

     Example `--frames` values include **22, 39, 56, 73, and 90**. Omit `--frames` to use the longest length that fits.

     **Output video:** `outputs/clip/generated.mp4`

## License

The original `casual_exo2ego` inference code is released under the [MIT License](LICENSE).
The ego-view adapter is subject to the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
Third-party code, model weights, and example media retain their respective terms.
See the [third-party notices](licenses/THIRD_PARTY.md) and [dataset licenses and video credits](licenses/DATASET_LICENSES.md) for details.

## Citation

```bibtex
@misc{casualexo2ego,
      title={Casual Exo2Ego: From Third-Person Recordings to First-Person Videos}, 
      author={Meng-Li Shih and Yu-Hsuan Yeh and Yu-Lun Liu and Brian Curless},
      year={2026},
      eprint={2612.16424},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.16424}, 
}
```
