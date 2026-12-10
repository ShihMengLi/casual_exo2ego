"""CPU adaptation of the repository's source-cone exo-to-ego renderer.

Reference: EgoX/datasets/egohtr/ego_projection/render_projection.py:
source_pixel_radius_m, world_radius_pixels, neighbor_mask, rasterize_projection.
The same circular footprints and nearest-20 front-to-back alpha composition are
implemented in NumPy/Numba, without requiring Torch/PyTorch3D. DAVIS supplies
exact saved Pi3X world points instead of unprojecting an approximate pinhole K.
"""
import numpy as np
from numba import njit


def project_points(world, c2w, K, hw):
    camera = (world-c2w[:3,3])@c2w[:3,:3]
    z = camera[...,2]
    homogeneous = camera@K.T
    uv = homogeneous[...,:2]/np.maximum(z,1e-8)[...,None]
    h,w = hw
    valid = np.isfinite(camera).all(-1)&np.isfinite(uv).all(-1)&(z>1e-8)
    valid &= (uv[...,0]>=0)&(uv[...,0]<w)&(uv[...,1]>=0)&(uv[...,1]<h)
    return uv,z,valid


def cone_radii(source_depth, source_K, ego_z, ego_K, radius_source_px=1.5):
    world_radius = radius_source_px*source_depth/np.sqrt(source_K[0,0]*source_K[1,1])
    return np.sqrt(ego_K[0,0]*ego_K[1,1])*world_radius/np.maximum(ego_z,1e-8)


def neighbor_mask(uv,valid,radii,dist_thresh_px=5.,min_large_neighbors=3):
    """Reject samples disconnected from >=3 of their four source neighbors."""
    large = np.zeros(valid.shape,np.uint8)
    count = np.zeros_like(large)
    for a,b in (((slice(1,None),slice(None)),(slice(None,-1),slice(None))),
                ((slice(None),slice(1,None)),(slice(None),slice(None,-1)))):
        far = np.linalg.norm(uv[a]-uv[b],axis=-1)>radii[a]+radii[b]+dist_thresh_px
        large[a] += valid[a]&(~valid[b]|far)
        large[b] += valid[b]&(~valid[a]|far)
        count[a] += valid[a]
        count[b] += valid[b]
    return valid&~((large>=min_large_neighbors)&(count>=min_large_neighbors))


def source_exclusion(hw,source_K,source_c2w,ego_center,radius_at_448=10.):
    """Disk around the eye center on a source image whose long side is 448 px."""
    mask = np.zeros(hw,bool)
    if radius_at_448<=0:
        return mask
    center = (ego_center-source_c2w[:3,3])@source_c2w[:3,:3]
    if not np.isfinite(center).all() or center[2]<=0:
        return mask
    uv = source_K@center
    uv = uv[:2]/uv[2]
    yy,xx = np.ogrid[:hw[0],:hw[1]]
    radius = radius_at_448*max(hw)/448
    return (xx-uv[0])**2+(yy-uv[1])**2<=radius**2


@njit(cache=True)
def alpha_splat(uv,z,colors,radii,h,w,points_per_pixel=20,background=(0.,0.,0.)):
    """Depth-sorted circular splats; alpha=1-d^2/r^2 over an RGB background.

    Global depth sorting gives the same per-pixel nearest-fragment order as
    sorting each rasterizer buffer (except for unspecified equal-depth ties).
    Integer pixel coordinates are centers. Coverage is geometric, not RGB-based.
    """
    output = np.zeros((h,w,3),np.float32)
    transmission = np.ones((h,w),np.float32)
    count = np.zeros((h,w),np.uint8)
    nearest = np.zeros((h,w),np.float32)
    order = np.argsort(z)
    for i in order:
        x,y = uv[i]
        radius = radii[i]
        r2 = radius*radius
        xmin,xmax = max(0,int(np.ceil(x-radius))),min(w-1,int(np.floor(x+radius)))
        ymin,ymax = max(0,int(np.ceil(y-radius))),min(h-1,int(np.floor(y+radius)))
        for v in range(ymin,ymax+1):
            for u in range(xmin,xmax+1):
                distance2 = (x-u)**2+(y-v)**2
                if distance2>=r2 or count[v,u]>=points_per_pixel:
                    continue
                if count[v,u]==0:
                    nearest[v,u] = z[i]
                count[v,u] += 1
                alpha = 1-distance2/r2
                weight = transmission[v,u]*alpha
                for channel in range(3):
                    output[v,u,channel] += weight*colors[i,channel]
                transmission[v,u] *= 1-alpha
    for channel in range(3):
        output[:,:,channel] += transmission*background[channel]
    return np.rint(np.minimum(output,255)).astype(np.uint8),count>0,nearest


def render_frame(world,colors,source_depth,source_K,source_c2w,ego_c2w,ego_K,hw,
                 base_valid,excluded,scale,*,radius_source_px=1.5,dist_thresh_px=5.,
                 exclusion_radius=10.,target_support=None,neighbor_filter=True,background=(0.,0.,0.)):
    background = np.asarray(background,dtype=np.float64)
    if background.shape!=(3,) or not np.isfinite(background).all() or np.any((background<0)|(background>255)):
        raise ValueError("Background must contain three finite RGB values in 0..255")
    uv,z,valid = project_points(world,ego_c2w,ego_K,hw)
    radii = cone_radii(source_depth,source_K,z,ego_K,radius_source_px)
    valid &= base_valid&np.isfinite(source_depth)&(source_depth>0)&np.isfinite(radii)&(radii>0)
    # Prevent fragments very close to the optical center, including the wearer.
    valid &= np.linalg.norm(world-ego_c2w[:3,3],axis=-1)>.12*scale
    if target_support is not None:
        safe_uv = np.where(valid[...,None],uv,0)
        idx = np.floor(safe_uv+.5).astype(np.int64)
        idx[...,0] = np.clip(idx[...,0],0,hw[1]-1)
        idx[...,1] = np.clip(idx[...,1],0,hw[0]-1)
        valid &= target_support[idx[...,1],idx[...,0]]
    keep = neighbor_mask(uv,valid,radii,dist_thresh_px) if neighbor_filter else valid
    keep &= ~excluded
    keep &= ~source_exclusion(source_depth.shape,source_K,source_c2w,ego_c2w[:3,3],exclusion_radius)
    image,coverage,depth = alpha_splat(np.ascontiguousarray(uv[keep]),np.ascontiguousarray(z[keep]),
                                      colors[keep],np.ascontiguousarray(radii[keep]),*hw,
                                      background=tuple(float(c) for c in background))
    if target_support is not None:
        image[~target_support],coverage[~target_support],depth[~target_support] = background,False,0
    return image,coverage,depth,int(keep.sum())
