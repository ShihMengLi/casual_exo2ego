"""Source-head overlays and honest, hole-preserving ego point-cloud previews."""
import shutil
import subprocess

import numpy as np
from numba import njit
from PIL import Image, ImageDraw

from EgoX.datasets.davis.ego_camera.geometry import depth_edges, rasterize, resize_intrinsics


@njit(cache=True)
def splat(points, colors, rotation, center, size, focal, near):
    image = np.full((size,size,3),20,np.uint8)
    depth = np.full((size,size),np.inf)
    for i in range(len(points)):
        q = (points[i]-center)@rotation
        if q[2] <= near or not np.isfinite(q).all():
            continue
        x = int(np.round(focal*q[0]/q[2]+(size-1)*.5))
        y = int(np.round(focal*q[1]/q[2]+(size-1)*.5))
        if x<0 or x>=size or y<0 or y>=size:
            continue
        for yy in range(max(0,y-1),min(size,y+2)):
            for xx in range(max(0,x-1),min(size,x+2)):
                if q[2] < depth[yy,xx]:
                    depth[yy,xx] = q[2]
                    image[yy,xx] = colors[i]
    return image


def decode_rgb(video,n,h,w):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for previews; use --no-preview for numeric export")
    result = subprocess.run([ffmpeg,"-v","error","-threads","1","-i",str(video),
        "-filter_threads","1","-vf",f"scale={w}:{h}:flags=bilinear","-vsync","0",
        "-f","rawvideo","-pix_fmt","rgb24","pipe:1"],capture_output=True,check=True,timeout=180)
    if len(result.stdout)!=n*h*w*3:
        raise ValueError("Preview source video and saved geometry have different frame counts")
    return np.frombuffer(result.stdout,np.uint8).reshape(n,h,w,3)


def render_previews(args,data,arrays,model,folder):
    n,h,w = data["depth"].shape
    rgb = decode_rgb(data["source"],n,h,w)
    size = args.preview_size
    focal = .5*size/np.tan(np.deg2rad(args.fov)/2)
    source_K = resize_intrinsics(data["bc"]["intrinsics"],data["bc"]["image_hw"],(h,w))
    # Cache only tiny region/owner images for removing the wearer's observed head.
    head_masks = []
    for frame in range(n):
        _,owner,region = rasterize(data["body"]["vertices"][:,frame],model.faces,model.regions,
                                    data["body"]["observed"][:,frame],source_K[frame],h,w)
        head_masks.append(np.where(region==1,owner,-1).astype(np.int8))
    for index,tid in enumerate(arrays["track_ids"]):
        if not arrays["valid"][index].any():
            continue
        person = data["chosen"][index]
        temp = folder/f"track_{tid}.tmp.mp4"
        proc = subprocess.Popen([shutil.which("ffmpeg"),"-v","error","-y","-f","rawvideo",
            "-pix_fmt","rgb24","-s",f"{2*size}x{size}","-r",str(float(arrays["fps"])),
            "-i","pipe:0","-an","-c:v","libx264","-crf","20","-pix_fmt","yuv420p",
            "-threads","2",str(temp)],stdin=subprocess.PIPE)
        saved = False
        try:
            for frame in range(n):
                source = rgb[frame].copy()
                status = "measured" if arrays["reliable"][index,frame] else (
                    "interpolated" if arrays["valid"][index,frame] else "unavailable")
                scale = arrays["scale"][index]
                if arrays["reliable"][index,frame]:
                    T = arrays["body_to_world"][index,frame]
                    pose = data["pc"]["c2w"][frame]
                    world = data["body"]["vertices"][person,frame]@T[:3,:3].T+T[:3,3]
                    vertices = (world-pose[:3,3])@pose[:3,:3]
                    _,_,region = rasterize(vertices[None],model.head_faces,
                        np.ones(len(model.head_faces),np.int8),np.ones(1,bool),data["pc"]["intrinsics"][frame],h,w)
                    mask = region==1
                    source[mask] = (.55*source[mask]+.45*np.array([40,200,240])).astype(np.uint8)
                source = Image.fromarray(source)
                draw = ImageDraw.Draw(source)
                if arrays["valid"][index,frame]:
                    ego = arrays["ego_c2w"][index,frame]
                    pose = data["pc"]["c2w"][frame]
                    arrow = np.stack((ego[:3,3],ego[:3,3]+.25*scale*ego[:3,2]))
                    local = (arrow-pose[:3,3])@pose[:3,:3]
                    if (local[:,2]>0).all():
                        uv = local@data["pc"]["intrinsics"][frame].T
                        uv = uv[:,:2]/uv[:,2:]
                        if np.max(abs(uv))<10000:
                            draw.line([tuple(v) for v in uv],fill=(255,220,50),width=3)
                            u,v = uv[0]
                            draw.ellipse((u-4,v-4,u+4,v+4),fill=(255,220,50))
                    keep = ((data["confidence"][frame]>=args.confidence)
                            & ~depth_edges(data["depth"][frame],args.edge_threshold)
                            & np.isfinite(data["points"][frame]).all(axis=-1)
                            & (head_masks[frame]!=person))
                    # Also suppress near-head surface fragments from imperfect masks.
                    keep &= np.linalg.norm(data["points"][frame]-ego[:3,3],axis=-1)>.12*scale
                    image = splat(data["points"][frame][keep].astype(np.float64),rgb[frame][keep],
                                  ego[:3,:3],ego[:3,3],size,focal,.01*scale)
                else:
                    image = np.full((size,size,3),20,np.uint8)
                canvas = Image.new("RGB",(2*size,size),(20,20,20))
                rh = round(size*h/w)
                canvas.paste(source.resize((size,rh),Image.Resampling.BILINEAR),(0,35))
                canvas.paste(Image.fromarray(image),(size,0))
                draw = ImageDraw.Draw(canvas)
                draw.rectangle((0,0,2*size,30),fill=(20,20,20))
                draw.text((10,9),f"{folder.name} | track {tid} | frame {frame} | {status}",fill="white")
                draw.text((size+10,9),f"Eye camera | {args.fov:g} deg | head turns + tilt",fill="white")
                draw.text((10,min(size-35,45+rh)),"Cyan: aligned head   Yellow: eye center + forward",fill="white")
                draw.rectangle((size,size-24,2*size,size),fill=(20,20,20))
                draw.text((size+8,size-18),"Observed points only; dark areas have no source coverage",fill="white")
                proc.stdin.write(np.asarray(canvas).tobytes())
                if arrays["reliable"][index,frame] and not saved:
                    canvas.save(folder/f"track_{tid}.jpg",quality=92)
                    saved = True
            proc.stdin.close()
            if proc.wait()!=0:
                raise RuntimeError("ffmpeg failed writing eye-camera preview")
            temp.replace(folder/f"track_{tid}.mp4")
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
