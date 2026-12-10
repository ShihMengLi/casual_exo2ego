"""Render selected DAVIS tracks with the approved light camera smoothing."""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "EgoX/datasets/davis"
INPUT = DATA / "diagnostics/selected_body_fallback_10cm_20261109"
OUTPUT = DATA / "stabilized/results_light_40ms_fov100_640"
SIGMA = .04
MAGENTA = (255., 0., 255.)

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from EgoX.datasets.davis.diagnostics.camera_stabilization_20261109.stabilize import smooth_poses
from EgoX.datasets.davis.lattice.render import interpolate_poses, check_poses
from EgoX.datasets.davis.ego_body.render import load_track, eye_transforms, write_json
from EgoX.datasets.davis.ego_camera.geometry import HeadModel, depth_edges, rasterize, resize_intrinsics
from EgoX.datasets.davis.ego_camera.preview import decode_rgb
from EgoX.datasets.davis.ego_camera.run import load_npz
from EgoX.datasets.davis.ego_projection.projection import render_frame
from EgoX.datasets.davis.ego_projection.render_projection import video_writer
from EgoX.datasets.egoexo.render_views.renderers import BODY_STYLE, LATTICE_STYLE, Resources, smooth_render
from EgoX.datasets.egoexo.smplx_rendering.cameras import CameraRenderer
from EgoX.lattice_representation.render_lattice import Renderer, verify_video


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024*1024), b""): h.update(part)
    return h.hexdigest()


def scene_camera(source, sigma=SIGMA):
    filled, valid, new, gaps = interpolate_poses(source["ego_c2w"], source["valid"], source["timestamps"])
    np.testing.assert_array_equal(filled[source["valid"]], source["ego_c2w"][source["valid"]])
    result = smooth_poses(filled, valid, source["timestamps"], sigma)
    return result, valid, new, gaps


def body_camera(body, source_c2w, sigma=SIGMA):
    """Exactly the accepted preview policy: orientation only, fixed eye center."""
    observed = body["observed"]
    n = len(observed)
    R = Rotation.from_matrix(source_c2w[:, :3, :3]).as_matrix()
    world = np.full((n, 4, 4), np.nan)
    world[observed] = np.eye(4)
    world[observed, :3, :3] = R[observed] @ body["ego_to_body"][observed, :3, :3]
    smoothed = smooth_poses(world, observed, body["timestamps"], sigma)
    rotation = R[observed].transpose(0, 2, 1) @ smoothed[observed, :3, :3]
    c2b, b2c = np.full_like(world, np.nan), np.full_like(world, np.nan)
    c2b[observed], b2c[observed] = eye_transforms(body["eyes"][observed], rotation)
    np.testing.assert_array_equal(c2b[observed, :3, 3], body["eyes"][observed].mean(axis=1))
    if not np.allclose(c2b[observed] @ b2c[observed], np.eye(4), atol=1e-6):
        raise ValueError("Body camera inversion failed")
    return c2b, b2c


def implementation():
    paths = [Path(__file__), DATA / "diagnostics/camera_stabilization_20261109/stabilize.py",
        DATA / "lattice/render.py", DATA / "ego_body/render.py", DATA / "ego_camera/geometry.py",
        DATA / "ego_projection/projection.py", DATA / "ego_projection/render_projection.py",
        ROOT / "EgoX/lattice_representation/render_lattice.py", ROOT / "EgoX/lattice_representation/lattice.frag",
        ROOT / "EgoX/datasets/egoexo/render_views/renderers.py", ROOT / "EgoX/datasets/egoexo/smplx_rendering/cameras.py"]
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def input_stats(paths):
    return {str(p.resolve()):dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in paths}


def panel(source, body, lattice, projection, clip, track, frame, n, valid, new, observed, font):
    size, top, bottom = 320, 48, 26
    canvas = Image.new("RGB", (size*4, top+size+bottom), (20, 25, 34))
    draw = ImageDraw.Draw(canvas)
    titles = [f"{clip} / person {track}", "Body | orientation only", "Lattice | light 40 ms", "Projection | magenta"]
    subtitles = [f"Source frame {frame+1}/{n}", "Eye midpoint retained" if observed else "Body unobserved",
                 "Gap-filled camera" if new else "Camera available" if valid else "Camera unavailable",
                 "100-degree FOV | 640 px"]
    for i, (image, title, subtitle) in enumerate(zip((source, body, lattice, projection), titles, subtitles)):
        pic = Image.fromarray(image)
        pic.thumbnail((size,size),Image.Resampling.LANCZOS)
        canvas.paste(pic,(i*size+(size-pic.width)//2,top+(size-pic.height)//2))
        draw.text((i*size+9,8),title,font=font,fill="white")
        draw.text((i*size+9,top+size+4),subtitle,font=font,fill="#bfcddd")
    return np.asarray(canvas)


class Worker:
    def __init__(self, gpu, size):
        import torch
        torch.set_num_threads(2)
        self.gpu, self.size = gpu, size
        self.resources = Resources(f"cuda:{gpu}")
        self.model = HeadModel(ROOT / "sam_body4d/body_models/smplx/SMPLX_NEUTRAL.npz")
        self.assets = self.resources.body4d_assets()
        font_path = Path("/usr/share/fonts/dejavu/DejaVuSans.ttf")
        if not font_path.exists():
            from matplotlib.font_manager import findfont
            font_path = Path(findfont("DejaVu Sans"))
        self.font = ImageFont.truetype(str(font_path), 15)
        self.code = implementation()

    def render(self, row, output):
        import torch
        clip, tid = row["clip"], row["track_id"]
        folder = output / clip / f"track_{tid}"
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            return self._render(row,folder)

    def _render(self, row, folder):
        import torch
        start = time.monotonic()
        clip, tid = row["clip"], row["track_id"]
        cp, ap = Path(row["render_cameras"]), Path(row["camera_archive"])
        bf, pf = DATA/f"body4d/results/{clip}", DATA/f"pi3x/results/{clip}"
        source, archive, pc, body, bc = (load_npz(p) for p in (cp, ap, pf/"cameras.npz", bf/"body.npz", bf/"camera.npz"))
        marker = json.loads((pf/"complete.json").read_text())
        source_paths = [cp, ap, bf/"body.npz", bf/"camera.npz", pf/"cameras.npz", pf/"points.npy",
                        pf/"depth.npy", pf/"confidence.npy", Path(marker["source"])]
        before = input_stats(source_paths)
        hashes = {str(p):digest(p) for p in (cp,ap)}
        render_settings = json.loads((cp.parent.parent/"complete.json").read_text())["provenance"]["settings"]
        recipe = dict(clip=clip, track_id=tid, inputs=before, camera_sha256=hashes, code_sha256=self.code,
            sigma_seconds=SIGMA, max_gap=None, size=self.size, source_render_settings=render_settings,
            position_policy="Fill all bounded gaps; Gaussian xyz smoothing; no extrapolation",
            orientation_policy="Gaussian sign-continuous quaternion smoothing; no horizon lock",
            body_policy="Only orientation smoothed; exact current eye midpoint; unobserved bodies remain white",
            body_style=BODY_STYLE, lattice_style=LATTICE_STYLE, projection_background_rgb=list(MAGENTA))
        signature = hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
        complete = folder/"complete.json"
        if complete.exists():
            old=json.loads(complete.read_text())
            if old["signature"]!=signature: raise ValueError("Completed output has different inputs/settings")
            for name, expected in old["output_sha256"].items():
                if digest(folder/name)!=expected: raise ValueError(f"Output changed: {folder/name}")
            return dict(old,reused=True)
        n, fps = len(source["frame_indices"]), float(source["fps"])
        for other in (pc,body,bc): np.testing.assert_array_equal(source["frame_indices"],other["frame_indices"])
        np.testing.assert_allclose(source["timestamps"],pc["timestamps"],atol=1e-8,rtol=0)
        np.testing.assert_array_equal(body["faces"],self.model.faces)
        person=list(body["track_ids"]).index(tid)
        scale=float(archive["scale"][list(archive["track_ids"]).index(tid)])
        if not np.isfinite(scale) or scale<=0: raise ValueError("Invalid scene alignment scale")
        poses, valid, new, gaps = scene_camera(source)
        bd=load_track(bf,tid,self.model)
        np.testing.assert_allclose(source["timestamps"],bd["timestamps"],atol=1e-8,rtol=0)
        c2b,b2c=body_camera(bd,pc["c2w"])
        size=self.size; hw=(size,size); support=np.ones(hw,bool)
        K=resize_intrinsics(source["ego_intrinsics"],source["ego_image_hw"],hw)
        body_renderer=CameraRenderer(dict(model="pinhole",image_hw=hw,Ks=K[None],mask=support,distortion=None),self.resources.body_args())
        lattice=Renderer((size,size),SimpleNamespace(**LATTICE_STYLE,egl_device_index=self.gpu))
        yy,xx=np.mgrid[:size,:size]
        rays=np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(K).T
        rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
        lattice.set_rays(np.concatenate([rays,support[...,None]],-1).astype("f4"))
        reference=int(np.flatnonzero(source["valid"])[0])
        world_to_lattice=np.linalg.inv(source["ego_c2w"][reference])
        points,depth,confidence=(np.load(pf/f"{key}.npy",mmap_mode="r") for key in ("points","depth","confidence"))
        _,sh,sw=depth.shape
        rgb=decode_rgb(marker["source"],n,sh,sw)
        body_K=resize_intrinsics(bc["intrinsics"],bc["image_hw"],(sh,sw))
        bits_shape=(n,size,(size+7)//8)
        projection_bits, body_bits = np.zeros(bits_shape,np.uint8),np.zeros(bits_shape,np.uint8)
        coverage, body_counts, retained = np.zeros(n),np.zeros(n,int),np.zeros(n,int)
        best_score, preview_i = -1.,0
        try:
            with torch.inference_mode(),ExitStack() as stack:
                writers={name:stack.enter_context(video_writer(folder/name,hw,fps)) for name in ("body4d.mp4","lattice.mp4","ego_prior.mp4")}
                comparison=stack.enter_context(video_writer(folder/"comparison.mp4",(394,1280),fps))
                for i in range(n):
                    body_image=np.full((*hw,3),255,np.uint8)
                    if bd["observed"][i]:
                        body_rgb,alpha=body_renderer.render(bd["vertices"][i],b2c[i],self.assets)
                        a=alpha[...,None].clip(0,1)
                        body_image=np.clip(body_image*(1-a)+body_rgb*a,0,255).astype(np.uint8)
                        body_image=smooth_render(body_image,support,(255,255,255),BODY_STYLE["smooth_sigma_px"])
                        mask=alpha>0
                        body_counts[i]=mask.sum();body_bits[i]=np.packbits(mask,axis=-1,bitorder="little")
                    grid=np.zeros((*hw,3),np.uint8)
                    projection=np.full((*hw,3),MAGENTA,np.uint8)
                    if valid[i]:
                        grid=smooth_render(lattice.render(world_to_lattice@poses[i]),support,(0,0,0),LATTICE_STYLE["smooth_sigma_px"])
                        _,owner,region=rasterize(body["vertices"][:,i],self.model.faces,self.model.regions,
                            body["observed"][:,i],body_K[i],sh,sw)
                        base=np.isfinite(points[i]).all(-1)&np.isfinite(confidence[i])&(confidence[i]>=render_settings["confidence"])
                        base &= ~depth_edges(depth[i],render_settings["edge_threshold"])
                        projection,mask,_,retained[i]=render_frame(points[i],rgb[i],depth[i],pc["intrinsics"][i],pc["c2w"][i],
                            poses[i],K,hw,base,(owner==person)&(region==1),scale,target_support=support,
                            radius_source_px=render_settings["point_radius_source_px"],dist_thresh_px=render_settings["dist_thresh_px"],
                            exclusion_radius=render_settings["ego_exclude_radius_448_px"],neighbor_filter=not render_settings["no_neighbor_filter"],
                            background=MAGENTA)
                        if not np.all(projection[~mask]==MAGENTA): raise ValueError("Uncovered projection pixels are not magenta")
                        coverage[i]=mask.mean();projection_bits[i]=np.packbits(mask,axis=-1,bitorder="little")
                    writers["body4d.mp4"].write(body_image.tobytes())
                    writers["lattice.mp4"].write(grid.tobytes())
                    writers["ego_prior.mp4"].write(projection.tobytes())
                    view=panel(rgb[i],body_image,grid,projection,clip,tid,i,n,valid[i],new[i],bd["observed"][i],self.font)
                    comparison.write(view.tobytes())
                    score=coverage[i]+body_counts[i]/(size*size)
                    if score>best_score:
                        best_score,preview_i=score,i
                        Image.fromarray(view).save(folder/"preview.jpg",quality=93)
        finally:
            lattice.release()
        flags={f"source_{k}":source[k] for k in ("valid","reliable","interpolated","body_supported","position_source","orientation_source") if k in source}
        common=dict(frame_indices=source["frame_indices"],timestamps=source["timestamps"],fps=fps)
        np.savez_compressed(folder/"cameras.npz",ego_c2w=poses,valid=valid,new_interpolated=new,
            gap_filled_ego_c2w=interpolate_poses(source["ego_c2w"],source["valid"],source["timestamps"])[0],
            ego_intrinsics=K,ego_image_hw=hw,target_support=support,sigma_seconds=SIGMA,**flags,**common,
            camera_to_lattice=world_to_lattice@poses,reference_frame_index=source["frame_indices"][reference],
            coordinate_system="Pi3X world, OpenCV camera-to-world; shared by lattice and projection")
        np.savez_compressed(folder/"body_cameras.npz",ego_to_body=c2b,body_to_ego=b2c,observed=bd["observed"],
            eye_centers_body=bd["eyes"],intrinsics=K,image_hw=hw,sigma_seconds=SIGMA,**common,
            coordinate_system="Body4D source-camera coordinates; exact eye midpoint; world-space orientation smoothed")
        np.savez_compressed(folder/"coverage.npz",projection_mask_bits=projection_bits,body_mask_bits=body_bits,
            projection_coverage=coverage,body_visible_pixels=body_counts,retained_source_points=retained,
            image_hw=hw,frame_indices=source["frame_indices"],bitorder="little",projection_background_rgb=MAGENTA)
        # Validate persisted cameras/masks separately from video encoding.
        saved=load_npz(folder/"cameras.npz")
        check_poses(saved["ego_c2w"][valid])
        np.testing.assert_array_equal(saved["ego_c2w"],poses)
        if not np.isnan(saved["ego_c2w"][~valid]).all(): raise ValueError("Invalid cameras must remain NaN")
        if np.any(body_counts[~bd["observed"]]): raise ValueError("Unobserved body was rendered")
        if not np.array_equal(np.unpackbits(body_bits,axis=-1,count=size,bitorder="little").sum((1,2)),body_counts):
            raise ValueError("Saved body coverage mismatch")
        videos={name:verify_video(folder/name,(size,size),n,fps) for name in ("body4d.mp4","lattice.mp4","ego_prior.mp4")}
        videos["comparison.mp4"]=verify_video(folder/"comparison.mp4",(1280,394),n,fps)
        if input_stats(source_paths)!=before: raise ValueError("Source inputs changed during rendering")
        for p, expected in hashes.items():
            if digest(p)!=expected: raise ValueError("Source camera content changed")
        output_names=[*videos,"cameras.npz","body_cameras.npz","coverage.npz","preview.jpg"]
        report=dict(signature=signature,recipe=recipe,clip=clip,track_id=tid,num_frames=n,fps=fps,image_hw=hw,
            original_valid_frames=int(source["valid"].sum()),new_interpolated_frames=int(new.sum()),
            valid_camera_frames=int(valid.sum()),unavailable_camera_frames=int((~valid).sum()),gaps=gaps,
            body_observed_frames=int(bd["observed"].sum()),body_visible_frames=int(np.count_nonzero(body_counts)),
            projection_nonempty_frames=int(np.count_nonzero(coverage)),mean_projection_coverage=float(coverage[valid].mean()),
            preview_frame_index=int(source["frame_indices"][preview_i]),videos=videos,input_cameras_unchanged=True,
            body_eye_midpoint_preserved=True,magenta_background_verified=True,seconds=round(time.monotonic()-start,2),
            output_sha256={name:digest(folder/name) for name in output_names})
        write_json(complete,report)
        return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root",type=Path,default=OUTPUT)
    p.add_argument("--clips",nargs="+")
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--size",type=int,default=640)
    p.add_argument("--shard-index",type=int,default=0)
    p.add_argument("--shard-count",type=int,default=1)
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    if not 0<=args.shard_index<args.shard_count or args.size<2 or args.size%2: p.error("Invalid shard or image size")
    manifest=json.loads((INPUT/"outputs.json").read_text())
    rows=manifest["selected_tracks"]
    selected={(r["clip"],r["track_id"]) for r in rows}
    live=json.loads((DATA/"track_selection/selections/results_fov100_640/selections.json").read_text())
    if selected!={(k,v["track_id"]) for k,v in live["selections"].items() if v["status"]=="selected"}:
        raise ValueError("Selection changed since the 10 cm batch; reconcile before rendering")
    if args.clips:
        if set(args.clips)-{r["clip"] for r in rows}: p.error("Unknown selected clip")
        rows=[r for r in rows if r["clip"] in args.clips]
    rows=rows[args.shard_index::args.shard_count]
    planned=[]
    for row in rows:
        s=load_npz(row["render_cameras"])
        _,valid,new,gaps=scene_camera(s)
        planned.append(dict(clip=row["clip"],track_id=row["track_id"],frames=len(valid),source_valid=int(s["valid"].sum()),
                            filled=int(new.sum()),available=int(valid.sum()),unavailable=int((~valid).sum())))
    print(json.dumps(dict(tracks=len(planned),frames=sum(x["frames"] for x in planned),
                         newly_filled=sum(x["filled"] for x in planned),unavailable=sum(x["unavailable"] for x in planned))),flush=True)
    if args.dry_run: return 0
    args.output_root.mkdir(parents=True,exist_ok=True)
    # Use identical content-addressed snapshots across independent workers.
    snapshot=json.dumps(live,sort_keys=True).encode()
    snapshot_path=args.output_root/f"selection_snapshot.{hashlib.sha256(snapshot).hexdigest()[:12]}.json"
    if not snapshot_path.exists(): write_json(snapshot_path,live)
    worker=Worker(args.gpu,args.size)
    results=[]
    for i,row in enumerate(rows):
        print(f"[{i+1}/{len(rows)}] {row['clip']} / person {row['track_id']}",flush=True)
        try:
            report=worker.render(row,args.output_root)
            result={k:v for k,v in report.items() if k not in ("recipe","output_sha256","videos","gaps")}
            result["status"]="complete"
            print(f"  complete ({report['seconds']} s)",flush=True)
        except Exception as exc:
            traceback.print_exc()
            result=dict(clip=row["clip"],track_id=row["track_id"],status="failed",error=str(exc))
        results.append(result)
        write_json(args.output_root/f"summary.shard{args.shard_index}.json",dict(settings=vars(args),results=results))
    return 0 if all(r["status"]=="complete" for r in results) else 1


if __name__=="__main__": raise SystemExit(main())
