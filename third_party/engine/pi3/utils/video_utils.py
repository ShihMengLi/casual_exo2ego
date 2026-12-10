from pathlib import Path
import shutil
import subprocess


def maybe_transcode_h264(video_path: str) -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return video_path

    input_path = Path(video_path)
    out_path = input_path.with_name(f"{input_path.stem}_h264.mp4")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    if not out_path.exists() or out_path.stat().st_size <= 0:
        raise RuntimeError(f"ffmpeg did not produce a valid output file: {out_path}")
    return str(out_path)
