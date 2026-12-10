"""Project DAVIS exo RGB into saved eye cameras, with source-cone alpha splats."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
DATA = Path(__file__).resolve().parent.parent

import numpy as np
from PIL import Image,ImageDraw

from EgoX.datasets.davis.ego_camera.geometry import HeadModel,depth_edges,rasterize,resize_intrinsics
from EgoX.datasets.davis.ego_camera.preview import decode_rgb
from EgoX.datasets.davis.ego_camera.run import load_npz,verify as verify_poses,write_json
from EgoX.datasets.davis.ego_projection.projection import render_frame


def target_camera(ego,args):
    """Keep saved intrinsics unless a new FOV or the tea-demo preset is requested."""
    if args.demo_camera:
        size = args.size or 448
        center = (size-1)/2
        focal = center/np.tan(args.cone_half_angle_rad)
        K = np.array([[focal,0,center],[0,focal,center],[0,0,1.]])
        hw = (size,size)
    else:
        old_hw = tuple(map(int,ego["ego_image_hw"]))
        hw = (args.size,args.size) if args.size else old_hw
        K = resize_intrinsics(ego["ego_intrinsics"],old_hw,hw)
        if args.fov is not None:
            focal = .5*hw[1]/np.tan(np.deg2rad(args.fov)/2)
            K = np.array([[focal,0,(hw[1]-1)/2],[0,focal,(hw[0]-1)/2],[0,0,1.]])
    support_mode = args.target_support or ("cone" if args.demo_camera else "rectangle")
    support = np.ones(hw,bool)
    if support_mode=="cone":
        yy,xx = np.mgrid[:hw[0],:hw[1]]
        radius = min((hw[1]-1)/2,(hw[0]-1)/2)
        support = (xx-K[0,2])**2+(yy-K[1,2])**2 <= radius**2+1e-8
    return K,hw,support,support_mode


def selected_clips(args):
    names = sorted(p.parent.name for p in args.ego_root.glob("*/complete.json")
                   if (args.pi3x_root/p.parent.name/"complete.json").is_file())
    if args.clips:
        missing = set(args.clips)-set(names)
        if missing:
            raise ValueError(f"No completed ego-camera/Pi3X pair: {sorted(missing)}")
        names = [name for name in names if name in args.clips]
    if not names:
        raise ValueError("No completed eye-camera results")
    return names


def signature(args,name):
    files = [args.ego_root/name/f for f in ("ego_cameras.npz","complete.json")]
    files += [args.pi3x_root/name/f for f in ("points.npy","depth.npy","confidence.npy","cameras.npz","complete.json")]
    files += [args.body_root/name/f for f in ("body.npz","camera.npz")]
    files += [args.body_model]
    marker = json.loads((args.pi3x_root/name/"complete.json").read_text())
    files.append(Path(marker["source"]))
    records = [{"path":str(p.resolve()),"size":p.stat().st_size,"mtime_ns":p.stat().st_mtime_ns} for p in files]
    settings = {k:getattr(args,k) for k in ("tracks","size","fov","demo_camera","cone_half_angle_rad","target_support",
                "point_radius_source_px","dist_thresh_px","ego_exclude_radius_448_px","confidence","edge_threshold",
                "no_neighbor_filter","comparison")}
    h = hashlib.sha256()
    paths = [Path(__file__),Path(__file__).with_name("projection.py"),
             DATA/"ego_camera/geometry.py",DATA/"ego_camera/preview.py",DATA/"ego_camera/run.py"]
    for p in paths:
        h.update(p.read_bytes())
    provenance = dict(inputs=records,settings=settings,code_sha256=h.hexdigest(),
        method_reference="EgoX/datasets/egohtr/ego_projection/render_projection.py; source-cone footprints, neighbor rejection, nearest-20 alpha composition",
        backend="NumPy/Numba CPU adaptation, not PyTorch3D")
    return hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest(),provenance


@contextmanager
def video_writer(path,hw,fps):
    h,w = hw
    tmp = path.with_name(path.stem+".tmp.mp4")
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen([shutil.which("ffmpeg"),"-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
            "-s",f"{w}x{h}","-r",str(fps),"-i","pipe:0","-an","-c:v","libx264","-preset","fast",
            "-crf","18","-pix_fmt","yuv420p","-threads","2","-movflags","+faststart",str(tmp)],
            stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=errors)
        try:
            yield proc.stdin
            proc.stdin.close()
            if proc.wait()!=0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors="replace"))
            tmp.replace(path)
        except BaseException:
            try:
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise


def compare_frame(source,projection,hw,label):
    h,w = hw
    canvas = Image.new("RGB",(2*w,h+32),(0,0,0))
    src = Image.fromarray(source)
    src.thumbnail((w,h),Image.Resampling.BILINEAR)
    canvas.paste(src,((w-src.width)//2,32+(h-src.height)//2))
    canvas.paste(Image.fromarray(projection),(w,32))
    draw = ImageDraw.Draw(canvas)
    draw.text((10,9),label,fill="white")
    draw.text((w+10,9),"Exo RGB projected into saved eye camera",fill="white")
    return np.asarray(canvas)


def validate_render(folder,n,hw,expect_comparison):
    for filename,size in [("ego_prior.mp4",hw)]+([("comparison.mp4",(hw[0]+32,hw[1]*2))] if expect_comparison else []):
        result = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
            "-show_entries","stream=nb_frames,height,width","-of","json",str(folder/filename)]))
        stream = result["streams"][0]
        if int(stream["nb_frames"])!=n or (stream["height"],stream["width"])!=tuple(size):
            raise ValueError(f"Projection video lost timeline or dimensions: {folder/filename}")
    with np.load(folder/"coverage.npz",allow_pickle=False) as z:
        bits = z["mask_bits"]
        if bits.shape!=(n,hw[0],(hw[1]+7)//8) or not np.array_equal(z["image_hw"],hw):
            raise ValueError("Coverage mask dimensions disagree with rendering")


def render_clip(args,name,model,folder):
    ego = load_npz(args.ego_root/name/"ego_cameras.npz")
    verify_poses(ego)
    pc = load_npz(args.pi3x_root/name/"cameras.npz")
    body = load_npz(args.body_root/name/"body.npz")
    bc = load_npz(args.body_root/name/"camera.npz")
    marker = json.loads((args.pi3x_root/name/"complete.json").read_text())
    eye_meta = json.loads((args.ego_root/name/"complete.json").read_text())
    body_path = (args.body_root/name/"body.npz").resolve()
    if str(body_path) not in {p["path"] for p in eye_meta["provenance"]["inputs"]}:
        raise ValueError("Body root differs from the body used to estimate these eye cameras")
    n = len(pc["frame_indices"])
    if (not np.array_equal(ego["frame_indices"],pc["frame_indices"])
            or not np.allclose(ego["source_c2w"],pc["c2w"],atol=1e-6)
            or not np.allclose(ego["timestamps"],pc["timestamps"],atol=1e-8)
            or not np.array_equal(body["frame_indices"],pc["frame_indices"])
            or not np.array_equal(body["faces"],model.faces)
            or marker["source"]!=eye_meta["source"]):
        raise ValueError("Source, body, and eye cameras are not in the same scene/timeline")
    points,depth,confidence = (np.load(args.pi3x_root/name/f"{key}.npy",mmap_mode="r",allow_pickle=False)
                               for key in ("points","depth","confidence"))
    _,sh,sw = depth.shape
    if points.shape!=(*depth.shape,3) or confidence.shape!=depth.shape or len(depth)!=n:
        raise ValueError("Invalid source geometry grid")
    rgb = decode_rgb(marker["source"],n,sh,sw)
    K,hw,support,support_mode = target_camera(ego,args)
    if min(hw)<2 or any(s%2 for s in hw):
        raise ValueError("Video dimensions must be positive and even")
    chosen = [i for i,tid in enumerate(ego["track_ids"])
              if ego["valid"][i].any() and (not args.tracks or int(tid) in args.tracks)]
    if not chosen:
        raise ValueError("No selected person has usable eye-camera poses")
    # The Body4D source projection locates the wearer's visible head in exo RGB.
    # All observed people participate in the z-buffer for correct occlusion.
    body_K = resize_intrinsics(bc["intrinsics"],bc["image_hw"],(sh,sw))
    head_owners = np.empty((n,sh,sw),np.int8)
    source_valid = np.empty((n,sh,sw),bool)
    for frame in range(n):
        _,owner,region = rasterize(body["vertices"][:,frame],model.faces,model.regions,
                                  body["observed"][:,frame],body_K[frame],sh,sw)
        head_owners[frame] = np.where(region==1,owner,-1)
        source_valid[frame] = (np.isfinite(points[frame]).all(-1)&np.isfinite(confidence[frame])
            &(confidence[frame]>=args.confidence)&~depth_edges(depth[frame],args.edge_threshold))
    records = []
    for index in chosen:
        tid = int(ego["track_ids"][index])
        person = list(body["track_ids"]).index(tid)
        track = folder/f"track_{tid}"
        track.mkdir(exist_ok=True)
        masks = np.zeros((n,hw[0],(hw[1]+7)//8),np.uint8)
        coverage_fraction = np.zeros(n)
        kept_counts = np.zeros(n,np.int32)
        first = None
        fps = float(ego["fps"])
        from contextlib import ExitStack
        with ExitStack() as stack:
            output = stack.enter_context(video_writer(track/"ego_prior.mp4",hw,fps))
            comparison = stack.enter_context(video_writer(track/"comparison.mp4",(hw[0]+32,2*hw[1]),fps)) if args.comparison else None
            for frame in range(n):
                status = "measured" if ego["reliable"][index,frame] else (
                    "interpolated" if ego["valid"][index,frame] else "unavailable")
                image = np.zeros((*hw,3),np.uint8)
                mask = np.zeros(hw,bool)
                if ego["valid"][index,frame]:
                    image,mask,_,kept_counts[frame] = render_frame(points[frame],rgb[frame],depth[frame],pc["intrinsics"][frame],
                        pc["c2w"][frame],ego["ego_c2w"][index,frame],K,hw,source_valid[frame],head_owners[frame]==person,
                        float(ego["scale"][index]),radius_source_px=args.point_radius_source_px,
                        dist_thresh_px=args.dist_thresh_px,exclusion_radius=args.ego_exclude_radius_448_px,
                        target_support=support,neighbor_filter=not args.no_neighbor_filter)
                masks[frame] = np.packbits(mask,axis=-1,bitorder="little")
                coverage_fraction[frame] = mask.sum()/support.sum()
                output.write(image.tobytes())
                if comparison is not None or first is None:
                    panel = compare_frame(rgb[frame],image,hw,f"{name} | ID {tid} | frame {frame} | {status}")
                if comparison is not None:
                    comparison.write(panel.tobytes())
                if first is None and ego["valid"][index,frame]:
                    Image.fromarray(panel).save(track/"preview.jpg",quality=94)
                    first = frame
        np.savez_compressed(track/"coverage.npz",mask_bits=masks,image_hw=hw,bitorder="little",
                            frame_indices=ego["frame_indices"],coverage_fraction=coverage_fraction,kept_source_points=kept_counts)
        np.savez_compressed(track/"cameras.npz",ego_c2w=ego["ego_c2w"][index],ego_intrinsics=K,ego_image_hw=hw,
            valid=ego["valid"][index],reliable=ego["reliable"][index],interpolated=ego["interpolated"][index],
            frame_indices=ego["frame_indices"],timestamps=ego["timestamps"],fps=ego["fps"],target_support=support,
            source_c2w=pc["c2w"],source_intrinsics=pc["intrinsics"],source_image_hw=[sh,sw],
            camera_axes="OpenCV: x right, y down, z forward; camera-to-world in Pi3X world")
        validate_render(track,n,hw,args.comparison)
        record = dict(track_id=tid,num_frames=n,usable_pose_frames=int(ego["valid"][index].sum()),
                      mean_coverage_on_usable_frames=float(coverage_fraction[ego["valid"][index]].mean()),
                      max_coverage=float(coverage_fraction.max()),output=str(track))
        records.append(record)
        print(f"  Track {tid}: {record['mean_coverage_on_usable_frames']:.1%} average coverage; {n} frames",flush=True)
    return dict(source=marker["source"],num_frames=n,fps=fps,output_hw=list(hw),target_support=support_mode,
                source_hw=[sh,sw],tracks=records,poses="Unchanged from saved ego_cameras.npz",
                geometry="Exact saved Pi3X world points; source RGB resized to the Pi3X grid; no second metric scaling",
                renderer="Source-depth-scaled circular splats, nearest 20, alpha=1-d^2/r^2, black background")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ego-root",type=Path,default=DATA/"ego_camera/results")
    p.add_argument("--pi3x-root",type=Path,default=DATA/"pi3x/results")
    p.add_argument("--body-root",type=Path,default=DATA/"body4d/results")
    p.add_argument("--output-root",type=Path,default=DATA/"ego_projection/results")
    p.add_argument("--body-model",type=Path,default=ROOT/"sam_body4d/body_models/smplx/SMPLX_NEUTRAL.npz")
    p.add_argument("--clips",nargs="+")
    p.add_argument("--tracks",type=int,nargs="+")
    p.add_argument("--size",type=int,help="Square output size; otherwise keep saved camera size (demo: 448)")
    p.add_argument("--fov",type=float,help="Override horizontal ego FOV in degrees (also vertical for square output); default: saved intrinsics")
    p.add_argument("--demo-camera",action="store_true",help="Tea-demo 1-radian half-angle pinhole camera; changes intrinsics, not pose")
    p.add_argument("--cone-half-angle-rad",type=float,default=1.)
    p.add_argument("--target-support",choices=["rectangle","cone"])
    p.add_argument("--point-radius-source-px",type=float,default=1.5)
    p.add_argument("--dist-thresh-px",type=float,default=5.)
    p.add_argument("--ego-exclude-radius-448-px",type=float,default=10.)
    p.add_argument("--confidence",type=float,default=.1)
    p.add_argument("--edge-threshold",type=float,default=.03)
    p.add_argument("--no-neighbor-filter",action="store_true")
    p.add_argument("--comparison",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--overwrite",action="store_true")
    args = p.parse_args(argv)
    numeric = (args.cone_half_angle_rad,args.point_radius_source_px,args.dist_thresh_px,
               args.ego_exclude_radius_448_px,args.confidence,args.edge_threshold)
    if (not all(np.isfinite(v) for v in numeric)
            or args.fov is not None and (not np.isfinite(args.fov) or not 10<args.fov<170)
            or args.size is not None and (args.size<64 or args.size%2)
            or not 0<args.cone_half_angle_rad<np.pi/2 or args.point_radius_source_px<=0
            or args.dist_thresh_px<0 or args.ego_exclude_radius_448_px<0
            or not 0<=args.confidence<1 or not 0<args.edge_threshold<1):
        p.error("Invalid projection settings; output size must be even and >=64")
    if args.fov is not None and args.demo_camera:
        p.error("Use either --fov or --demo-camera; the demo preset specifies its own FOV")
    if args.output_root.resolve() in {args.ego_root.resolve(),args.pi3x_root.resolve(),args.body_root.resolve()}:
        p.error("Projection outputs must be separate from input results")
    return args


def main(argv=None):
    args = parse_args(argv)
    names = selected_clips(args)
    print(f"Selected {len(names)} clips",flush=True)
    if args.dry_run:
        print("\n".join(names))
        return 0
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FFmpeg and ffprobe are required")
    model = HeadModel(args.body_model)
    args.output_root.mkdir(parents=True,exist_ok=True)
    summary = {"selected":names,"results":[]}
    # Distinct summaries allow independent clip groups to render concurrently.
    summary_path = args.output_root/f"summary.{os.getpid()}.json"
    for name in names:
        folder = args.output_root/name
        folder.mkdir(exist_ok=True)
        record = dict(clip=name)
        start = time.monotonic()
        print(name,flush=True)
        with (folder/".lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                digest,provenance = signature(args,name)
                marker = folder/"complete.json"
                if marker.is_file() and not args.overwrite:
                    previous = json.loads(marker.read_text())
                    if previous["signature"]!=digest:
                        raise ValueError("Input/settings/code changed; use --overwrite or a separate --output-root")
                    for track in previous["tracks"]:
                        validate_render(folder/f"track_{track['track_id']}",previous["num_frames"],previous["output_hw"],args.comparison)
                    record.update(status="complete",resumed=True)
                    continue
                marker.unlink(missing_ok=True)
                result = render_clip(args,name,model,folder)
                write_json(marker,dict(signature=digest,provenance=provenance,**result))
                (folder/"error.json").unlink(missing_ok=True)
                record.update(status="complete",tracks=result["tracks"])
            except BlockingIOError:
                record.update(status="locked")
            except KeyboardInterrupt:
                record.update(status="interrupted")
                raise
            except Exception as exc:
                traceback.print_exc()
                record.update(status="failed",error=str(exc))
                write_json(folder/"error.json",dict(error=str(exc),traceback=traceback.format_exc()))
            finally:
                record["seconds"] = round(time.monotonic()-start,2)
                summary["results"].append(record)
                write_json(summary_path,summary)
                print(json.dumps(record),flush=True)
    return int(any(r["status"]!="complete" for r in summary["results"]))


if __name__=="__main__":
    raise SystemExit(main())
