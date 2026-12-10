"""Align completed DAVIS bodies to Pi3X and export head-following eye cameras."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
DATA = Path(__file__).resolve().parent.parent

import numpy as np
from scipy.ndimage import binary_erosion

from EgoX.datasets.davis.ego_camera.geometry import (
    HeadModel, depth_edges, rasterize, resize_intrinsics, resize_masks)
from EgoX.datasets.davis.ego_camera.robust import (
    finish_trajectory, ransac_scale_translation, robust_center, sequence_scale)


def write_json(path, data):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def discover(body_root, pi3x_root, requested=None):
    required = ("body.npz", "camera.npz", "masks.npz")
    clips = []
    for marker in sorted(pi3x_root.glob("*/complete.json")):
        name = marker.parent.name
        body = body_root/name
        if ((body/"complete.json").is_file() and all((body/f).is_file() for f in required)
                and all((marker.parent/f).is_file() for f in
                        ("points.npy", "depth.npy", "confidence.npy", "cameras.npz"))):
            clips.append(name)
    if requested:
        unknown = set(requested)-set(clips)
        if unknown:
            raise ValueError(f"Missing completed Body4D/Pi3X pair: {sorted(unknown)}")
        clips = [name for name in clips if name in requested]
    if not clips:
        raise ValueError("No completed Body4D/Pi3X pairs")
    return clips


def fingerprint(args, name):
    inputs = [args.body_model]
    inputs += [args.body_root/name/f for f in ("complete.json", "body.npz", "camera.npz", "masks.npz")]
    inputs += [args.pi3x_root/name/f for f in ("complete.json", "cameras.npz", "points.npy", "depth.npy", "confidence.npy")]
    settings = {k: getattr(args,k) for k in ("tracks", "confidence", "edge_threshold", "tolerance",
                "min_head_points", "min_inlier_fraction", "min_scale_frames", "samples", "ransac_iterations", "max_gap",
                "translation_smoothing", "preview", "fov", "preview_size")}
    files = [{"path": str(p.resolve()), "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
             for p in inputs]
    code = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if not path.name.startswith("test_"):
            code.update(path.read_bytes())
    provenance = dict(settings=settings, inputs=files, code_sha256=code.hexdigest())
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    return signature, provenance


def load_inputs(args, name, model):
    bf, pf = args.body_root/name, args.pi3x_root/name
    bmarker, pmarker = (json.loads((p/"complete.json").read_text()) for p in (bf,pf))
    if Path(bmarker["source"]).resolve() != Path(pmarker["source"]).resolve():
        raise ValueError("Body4D and Pi3X were generated from different videos")
    body, bc, pc = load_npz(bf/"body.npz"), load_npz(bf/"camera.npz"), load_npz(pf/"cameras.npz")
    points = np.load(pf/"points.npy", mmap_mode="r", allow_pickle=False)
    depth = np.load(pf/"depth.npy", mmap_mode="r", allow_pickle=False)
    confidence = np.load(pf/"confidence.npy", mmap_mode="r", allow_pickle=False)
    n,h,w = depth.shape
    vertices, observed = body["vertices"], body["observed"]
    p = len(body["track_ids"])
    if (vertices.shape != (p,n,10475,3) or observed.shape != (p,n)
            or points.shape != (n,h,w,3) or confidence.shape != (n,h,w)
            or pc["c2w"].shape != (n,4,4) or bc["intrinsics"].shape != (n,3,3)
            or not np.array_equal(model.faces,body["faces"])):
        raise ValueError("Unexpected body/camera/point topology or timeline")
    for archive in (body,bc,pc):
        if not np.array_equal(archive["frame_indices"], np.arange(n)):
            raise ValueError("Input frame indices differ")
    if (not np.allclose(bc["timestamps"],pc["timestamps"],atol=1e-8)
            or not np.isclose(bc["fps"],pc["fps"])
            or not np.array_equal(bc["native_image_hw"],pc["native_hw"])):
        raise ValueError("Input timestamps, FPS or native image dimensions differ")
    if not np.isfinite(vertices).all() or not np.isfinite(pc["c2w"]).all():
        raise ValueError("Non-finite input body geometry or camera poses")
    with np.load(bf/"masks.npz",allow_pickle=False) as z:
        if (not np.array_equal(z["track_ids"],body["track_ids"])
                or not np.array_equal(z["frame_indices"],body["frame_indices"])):
            raise ValueError("Mask identities/timeline differ from body")
        masks = resize_masks(z["masks"],(h,w))
    chosen = [i for i,tid in enumerate(body["track_ids"]) if not args.tracks or int(tid) in args.tracks]
    if not chosen:
        raise ValueError(f"None of the requested track IDs exists in {name}")
    eyes, rotations = [], []
    validation_errors = []
    for person in chosen:
        params = {k[6:]:v[person] for k,v in body.items() if k.startswith("param_")}
        eye, rotation, _ = model.evaluate(params)
        check = np.flatnonzero(observed[person])
        check = check[np.linspace(0,len(check)-1,min(3,len(check)),dtype=int)]
        validation_errors.append(model.check_vertices({k:v[check] for k,v in params.items()},vertices[person,check]))
        eyes.append(eye)
        rotations.append(rotation)
    return dict(body=body,bc=bc,pc=pc,points=points,depth=depth,confidence=confidence,
                masks=masks,chosen=chosen,eyes=np.array(eyes),rotations=np.array(rotations),
                source=pmarker["source"],validation_errors=validation_errors)


def collect_samples(args, data, model):
    body, pc = data["body"],data["pc"]
    n,h,w = data["depth"].shape
    K = resize_intrinsics(data["bc"]["intrinsics"],data["bc"]["image_hw"],(h,w))
    samples = [[None]*n for _ in data["chosen"]]
    eyes = data["eyes"].mean(axis=2)
    for frame in range(n):
        rendered, owner, region = rasterize(body["vertices"][:,frame],model.faces,model.regions,
                                            body["observed"][:,frame],K[frame],h,w)
        valid = ((data["confidence"][frame] >= args.confidence)
                 & np.isfinite(data["points"][frame]).all(axis=-1)
                 & ~depth_edges(data["depth"][frame],args.edge_threshold))
        for index, person in enumerate(data["chosen"]):
            if not body["observed"][person,frame]:
                continue
            mask = binary_erosion(data["masks"][person,frame],iterations=1)
            chunks = []
            rng = np.random.default_rng(frame*37+int(body["track_ids"][person]))
            for label, mass in ((1,.8),(2,.2)):
                selected = valid & mask & binary_erosion((owner==person)&(region==label),iterations=1)
                ids = np.flatnonzero(selected)
                if len(ids) > args.samples:
                    ids = rng.choice(ids,args.samples,replace=False)
                if not len(ids):
                    continue
                yy,xx = np.unravel_index(ids,(h,w))
                z = rendered[yy,xx]
                x = np.column_stack(((xx-K[frame,0,2])*z/K[frame,0,0],
                                     (yy-K[frame,1,2])*z/K[frame,1,1],z))-eyes[index,frame]
                pose = pc["c2w"][frame]
                y = (data["points"][frame,yy,xx]-pose[:3,3])@pose[:3,:3]
                weights = data["confidence"][frame,yy,xx].astype(float)
                weights *= mass/weights.sum()
                chunks.append((x,y,weights,np.full(len(ids),label,np.int8),np.column_stack((xx,yy))))
            if chunks:
                samples[index][frame] = tuple(np.concatenate([c[k] for c in chunks]) for k in range(5))
        if frame%25==0 or frame==n-1:
            print(f"  Visible surface samples: {frame+1}/{n}",flush=True)
    return samples


def fit_tracks(args, data, samples):
    pc,body = data["pc"],data["body"]
    p,n = len(data["chosen"]),len(pc["c2w"])
    shape = (p,n)
    metrics = {k:np.zeros(shape,dtype=np.int32) for k in ("head_samples","head_inliers")}
    metrics.update({k:np.full(shape,np.nan) for k in
                    ("frame_scale","head_inlier_fraction","head_residual_median","head_reprojection_median_px")})
    scales = np.full(p,np.nan)
    reliable = np.zeros(shape,bool)
    valid,interpolated = reliable.copy(),reliable.copy()
    raw = np.full((p,n,3),np.nan)
    cameras = np.full((p,n,4,4),np.nan)
    transforms = cameras.copy()
    world_eyes = np.full((p,n,2,3),np.nan)
    head_rotations = pc["c2w"][None,:,:3,:3]@data["rotations"]
    for person,sequence in enumerate(samples):
        qualities = np.zeros(n)
        for frame,sample in enumerate(sequence):
            if sample is None:
                continue
            x,y,weights,labels,pixels = sample
            head = labels==1
            metrics["head_samples"][person,frame] = head.sum()
            if head.sum() < args.min_head_points:
                continue
            fit = ransac_scale_translation(x,y,weights,seed=frame+person*10000,
                      iterations=args.ransac_iterations,tolerance=args.tolerance)
            if fit is None:
                continue
            scale,center,inliers = fit
            head_inliers = np.count_nonzero(head&inliers)
            if head_inliers < args.min_head_points or head_inliers/head.sum() < args.min_inlier_fraction:
                continue
            metrics["frame_scale"][person,frame] = scale
            qualities[frame] = head_inliers/head.sum()
        scale,scale_frames = sequence_scale(metrics["frame_scale"][person],qualities)
        if not np.isfinite(scale) or scale_frames.sum() < args.min_scale_frames:
            continue
        scales[person] = scale
        for frame,sample in enumerate(sequence):
            if sample is None or not scale_frames[frame]:
                continue
            x,y,weights,labels,pixels = sample
            head = labels==1
            center,inliers,distances = robust_center(x[head],y[head],weights[head],scale,args.tolerance)
            count = int(inliers.sum())
            metrics["head_inliers"][person,frame] = count
            metrics["head_inlier_fraction"][person,frame] = count/head.sum()
            if count < args.min_head_points or count/head.sum() < args.min_inlier_fraction or center[2] <= 0:
                continue
            pose = pc["c2w"][frame]
            reliable[person,frame] = True
            raw[person,frame] = pose[:3,:3]@center+pose[:3,3]
            metrics["head_residual_median"][person,frame] = np.median(distances[inliers])
            aligned = x[head][inliers]*scale+center
            projected = aligned@pc["intrinsics"][frame].T
            projected = projected[:,:2]/projected[:,2:]
            metrics["head_reprojection_median_px"][person,frame] = np.median(
                np.linalg.norm(projected-pixels[head][inliers],axis=1))
        centers,rotations,valid[person],interpolated[person] = finish_trajectory(
            raw[person],head_rotations[person],reliable[person],pc["timestamps"],scale,
            max_gap=args.max_gap,smoothing=args.translation_smoothing)
        ids = np.flatnonzero(valid[person])
        cameras[person,ids] = np.eye(4)
        cameras[person,ids,:3,:3] = rotations[ids]
        cameras[person,ids,:3,3] = centers[ids]
        # Interpolated cameras are useful viewpoints, but have no measured mesh
        # alignment. Only measured frames receive body transforms and eye pairs.
        ids = np.flatnonzero(reliable[person])
        R = pc["c2w"][ids,:3,:3]
        eye_center = data["eyes"][person,ids].mean(axis=1)
        transforms[person,ids] = np.eye(4)
        transforms[person,ids,:3,:3] = scale*R
        transforms[person,ids,:3,3] = centers[ids]-scale*np.einsum("nij,nj->ni",R,eye_center)
        world_eyes[person,ids] = centers[ids,None]+scale*np.einsum(
            "nij,nkj->nki",R,data["eyes"][person,ids]-eye_center[:,None])
        tid = int(body["track_ids"][data["chosen"][person]])
        print(f"  Track {tid}: scale {scale:.4f}, reliable {reliable[person].sum()}/{n}, "
              f"interpolated {interpolated[person].sum()}",flush=True)
    focal = .5*args.preview_size/np.tan(np.deg2rad(args.fov)/2)
    ego_intrinsics = np.array([[focal,0,(args.preview_size-1)*.5],
                               [0,focal,(args.preview_size-1)*.5],[0,0,1.]])
    return dict(schema_version=np.array(1),track_ids=body["track_ids"][data["chosen"]],
                frame_indices=pc["frame_indices"],timestamps=pc["timestamps"],fps=pc["fps"],
                ego_c2w=cameras,ego_intrinsics=ego_intrinsics,ego_image_hw=np.array([args.preview_size]*2),
                body_to_world=transforms,eye_centers_world=world_eyes,
                raw_eye_midpoint_world=raw,scale=scales,valid=valid,reliable=reliable,
                interpolated=interpolated,observed=body["observed"][data["chosen"]],
                source_c2w=pc["c2w"],source_intrinsics=pc["intrinsics"],
                coordinate_system=np.array("Pi3X world; ego OpenCV x right, y down, z forward; c2w"),
                rotation_policy=np.array("SMPL-X head FK; no horizon stabilization, no rotation smoothing, no gaze estimation"),
                **metrics)


def verify(arrays):
    valid,reliable = arrays["valid"],arrays["reliable"]
    if not valid.any():
        raise ValueError("No usable head alignment in this clip; inspect masks, head size and depth quality")
    if np.any(reliable&~valid) or np.any(reliable&arrays["interpolated"]):
        raise ValueError("Inconsistent reliability masks")
    poses = arrays["ego_c2w"][valid]
    R = poses[:,:3,:3]
    if (not np.isfinite(poses).all() or not np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=2e-5)
            or not np.allclose(np.linalg.det(R),1,atol=2e-5)
            or not np.allclose(poses[:,3],[0,0,0,1])):
        raise ValueError("Invalid ego camera transform")
    if not np.isnan(arrays["ego_c2w"][~valid]).all():
        raise ValueError("Unavailable camera poses must be NaN")
    if not np.allclose(arrays["eye_centers_world"][reliable].mean(axis=1),
                       arrays["ego_c2w"][reliable,:3,3],atol=2e-5):
        raise ValueError("Camera is not at the midpoint between the eyes")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--body-root",type=Path,default=DATA/"body4d/results")
    p.add_argument("--pi3x-root",type=Path,default=DATA/"pi3x/results")
    p.add_argument("--output-root",type=Path,default=DATA/"ego_camera/results")
    p.add_argument("--body-model",type=Path,default=ROOT/"sam_body4d/body_models/smplx/SMPLX_NEUTRAL.npz")
    p.add_argument("--clips",nargs="+")
    p.add_argument("--tracks",type=int,nargs="+",help="Track IDs; default all available people in each clip")
    p.add_argument("--confidence",type=float,default=.1)
    p.add_argument("--edge-threshold",type=float,default=.03)
    p.add_argument("--tolerance",type=float,default=.04,help="Inlier distance in body-model meters, scaled into Pi3X")
    p.add_argument("--min-head-points",type=int,default=20)
    p.add_argument("--min-inlier-fraction",type=float,default=.5)
    p.add_argument("--min-scale-frames",type=int,default=5,help="Minimum consistent frame fits supporting a track's scale")
    p.add_argument("--samples",type=int,default=400,help="Maximum samples per head/torso per frame")
    p.add_argument("--ransac-iterations",type=int,default=160)
    p.add_argument("--max-gap",type=int,default=3,help="Maximum bounded gap to interpolate, in frames; 0 disables")
    p.add_argument("--translation-smoothing",type=float,default=.2,help="Position-only acceleration penalty; 0 disables")
    p.add_argument("--preview",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--fov",type=float,default=90,help="Ego preview horizontal field of view in degrees")
    p.add_argument("--preview-size",type=int,default=480)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--overwrite",action="store_true")
    args = p.parse_args(argv)
    if (not 0<=args.confidence<1 or not 0<args.min_inlier_fraction<=1 or not 0<args.edge_threshold<1
            or args.tolerance<=0 or args.min_head_points<6 or args.samples<args.min_head_points
            or args.ransac_iterations<1 or args.min_scale_frames<1 or args.max_gap<0 or args.translation_smoothing<0
            or not 10<args.fov<170 or args.preview_size<64 or args.preview_size%2):
        p.error("Invalid fitting/preview settings; preview size must be even")
    if args.output_root.resolve() in (args.body_root.resolve(),args.pi3x_root.resolve()):
        p.error("Output root must be separate from source results")
    return args


def main(argv=None):
    args = parse_args(argv)
    clips = discover(args.body_root,args.pi3x_root,args.clips)
    print(f"Selected {len(clips)} completed pairs: {', '.join(clips)}",flush=True)
    if args.dry_run:
        return 0
    model = HeadModel(args.body_model)
    args.output_root.mkdir(parents=True,exist_ok=True)
    summary = {"clips":[],"settings":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}}
    for name in clips:
        folder = args.output_root/name
        folder.mkdir(exist_ok=True)
        start = time.monotonic()
        record = {"clip":name}
        print(name,flush=True)
        with (folder/".lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                signature,provenance = fingerprint(args,name)
                marker = folder/"complete.json"
                if marker.exists() and not args.overwrite:
                    previous = json.loads(marker.read_text())
                    if previous["signature"] != signature:
                        raise ValueError("Inputs/settings/code changed; use --overwrite or a different --output-root")
                    verify(load_npz(folder/"ego_cameras.npz"))
                    if args.preview and any(not (folder/f"track_{track['track_id']}.mp4").is_file()
                                            for track in previous["tracks"]
                                            if track["reliable_frames"]+track["interpolated_frames"]):
                        raise ValueError("Missing preview; use --overwrite to regenerate")
                    record.update(status="complete",resumed=True)
                    continue
                marker.unlink(missing_ok=True)
                data = load_inputs(args,name,model)
                samples = collect_samples(args,data,model)
                arrays = fit_tracks(args,data,samples)
                # Preserve rejected-track diagnostics even if the whole clip fails.
                with (folder/"ego_cameras.npz.tmp").open("wb") as stream:
                    np.savez_compressed(stream,**arrays)
                (folder/"ego_cameras.npz.tmp").replace(folder/"ego_cameras.npz")
                verify(arrays)
                tracks = [{"track_id":int(tid),"scale":float(arrays["scale"][i]) if np.isfinite(arrays["scale"][i]) else None,
                           "reliable_frames":int(arrays["reliable"][i].sum()),
                           "interpolated_frames":int(arrays["interpolated"][i].sum()),
                           "unavailable_frames":int((~arrays["valid"][i]).sum())}
                          for i,tid in enumerate(arrays["track_ids"])]
                details = dict(signature=signature,source=data["source"],tracks=tracks,
                    num_frames=len(arrays["frame_indices"]),fps=float(arrays["fps"]),
                    parameter_mesh_check_max_error_m=data["validation_errors"],provenance=provenance)
                write_json(folder/"alignment.json",details)
                if args.preview:
                    from EgoX.datasets.davis.ego_camera.preview import render_previews
                    render_previews(args,data,arrays,model,folder)
                write_json(marker,details)
                (folder/"error.json").unlink(missing_ok=True)
                record.update(status="complete",tracks=tracks)
                del data,samples,arrays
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
                summary["clips"].append(record)
                write_json(args.output_root/"summary.json",summary)
                print(json.dumps(record),flush=True)
    return int(any(r["status"]!="complete" for r in summary["clips"]))


if __name__ == "__main__":
    raise SystemExit(main())
