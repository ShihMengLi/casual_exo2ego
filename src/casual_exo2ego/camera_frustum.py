"""Draw the estimated first-person camera in the original third-person video."""
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np

from .common import source_playback_timing
from .inference import write_generated_video
from EgoX.datasets.davis.ego_camera.geometry import resize_intrinsics
from EgoX.datasets.davis.video import display_frames


# RGB colors, proportions and depth ordering used in the supplementary videos.
CYAN, GOLD, MAGENTA, OUTLINE = (0, 229, 255), (255, 219, 67), (255, 57, 188), (16, 35, 45)
EDGES = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1))


def project_frustums(ego_poses, valid, ego_k, ego_hw, exo_poses, exo_k, image_height):
    """Project a rigid glyph with a single display depth for the selected clip."""
    height, width = ego_hw
    corners = [[-.5, -.5, 1], [width-.5, -.5, 1],
               [width-.5, height-.5, 1], [-.5, height-.5, 1]]
    rays = np.linalg.solve(ego_k, np.array(corners).T).T
    glyph = np.vstack(([0, 0, 0], rays, [0, 0, 4]))
    projected = [None] * len(ego_poses)
    finite = (np.isfinite(ego_poses).all(axis=(1, 2)) & np.isfinite(exo_poses).all(axis=(1, 2))
              & np.isfinite(exo_k).all(axis=(1, 2)))
    indices = np.flatnonzero(valid & finite)
    if not len(indices):
        return projected
    indices = indices[np.abs(np.linalg.det(exo_poses[indices])) > 1e-10]
    transforms = np.linalg.solve(exo_poses[indices], ego_poses[indices])
    visible = transforms[:, 2, 3] > 0
    indices, transforms = indices[visible], transforms[visible]
    if not len(indices):
        return projected
    origins = transforms[:, None, :3, 3]
    directions = glyph @ transforms[:, :3, :3].transpose(0, 2, 1)
    intrinsics = exo_k[indices].transpose(0, 2, 1)

    def project(depth):
        local = origins + directions * depth
        homogeneous = local @ intrinsics
        with np.errstate(divide='ignore', invalid='ignore'):
            uv = homogeneous[:, :, :2] / homogeneous[:, :, 2:]
        return uv, local[:, :, 2]

    # The website fits each glyph within 36% of the image height, then uses
    # the median of those depths so the frustum keeps its size in world space.
    high = origins[:, 0, 2].copy()
    low = np.zeros_like(high)
    for _ in range(48):
        mid = (low + high) / 2
        uv, z = project(mid[:, None, None])
        fits = (z > 0).all(axis=1)
        fits[fits] = np.ptp(uv[fits], axis=1).max(axis=1) <= .36 * image_height
        low, high = np.where(fits, mid, low), np.where(fits, high, mid)
    dz = directions[:, :, 2]
    limits = np.full(dz.shape, np.inf)
    np.divide(-origins[:, :, 2], dz, where=dz < 0, out=limits)
    depth = min(np.median(low), .9 * limits.min())
    uv, z = project(depth)
    for index, pixels, depths in zip(indices, uv, z):
        projected[index] = (pixels, depths)
    return projected


def _edge_layers(uv, z):
    """Split cyan edges at depth crossings with the gold viewing arrow."""
    axis = uv[5] - uv[0]
    length2 = axis @ axis
    back, front = [], []
    if length2 < 1e-16:
        return [(uv[a], uv[b]) for a, b in EDGES], front
    along = (uv - uv[0]) @ axis / length2
    inverse = 1 / z
    for a, b in EDGES:
        ds = along[b] - along[a]
        cuts = [0., 1.]
        if abs(ds) > 1e-14:
            for end in (0., 1.):
                crossing = (end - along[a]) / ds
                if 0 < crossing < 1:
                    cuts.append(crossing)
        cuts.sort()

        def difference(t):
            s = np.clip(along[a] + t * ds, 0, 1)
            return inverse[a] + t * (inverse[b] - inverse[a]) - (inverse[0] + s * (inverse[5] - inverse[0]))

        for left, right in zip(cuts, cuts[1:]):
            dl, dr = difference(left), difference(right)
            splits = [left, right]
            if dl * dr < 0:
                splits.insert(1, left + (right-left) * dl / (dl-dr))
            for start, end in zip(splits, splits[1:]):
                layer = front if difference((start+end)/2) > inverse.max()*1e-10 else back
                layer.append((uv[a] + start*(uv[b]-uv[a]), uv[a] + end*(uv[b]-uv[a])))
    return back, front


def draw_camera(rgb, projection):
    if projection is None:
        return rgb
    uv, z = projection
    h = rgb.shape[0]
    unit = h / 518.4

    # OpenCV uses fixed-point coordinates for subpixel antialiasing.
    def pixels(xy):
        return np.rint(np.clip(xy, -8e6, 8e6) * 16).astype(np.int32)

    def lines(segments, color, width):
        if segments:
            cv2.polylines(rgb, [pixels(edge) for edge in segments], False, color,
                          max(1, round(width * unit)), cv2.LINE_AA, shift=4)

    def edges(segments):
        lines(segments, OUTLINE, 7)
        lines(segments, CYAN, 5)

    pane = rgb.copy()
    cv2.fillConvexPoly(pane, pixels(uv[1:5]), CYAN, cv2.LINE_AA, shift=4)
    cv2.addWeighted(pane, .08, rgb, .92, 0, dst=rgb)
    back, front = _edge_layers(uv, z)
    edges(back)
    delta = uv[5] - uv[0]
    length = np.linalg.norm(delta)
    if length > h * .015:
        direction = delta / length
        head = min(h * .065, length * .4)
        base = uv[5] - head * direction
        side = np.array([-direction[1], direction[0]]) * (.48 * head)
        shaft = [(uv[0], base)]
        lines(shaft, OUTLINE, 11.5)
        lines(shaft, GOLD, 9)
        triangle = pixels([base + side, uv[5], base - side])
        cv2.fillConvexPoly(rgb, triangle, GOLD, cv2.LINE_AA, shift=4)
        cv2.polylines(rgb, [triangle], True, OUTLINE, max(1, round(h * .0025)), cv2.LINE_AA, shift=4)
    edges(front)
    for radius, color in ((.00915, (255, 255, 255)), (.008, MAGENTA)):
        cv2.circle(rgb, tuple(pixels(uv[0])), max(1, round(h * radius * 16)), color, -1, cv2.LINE_AA, shift=4)
    return rgb


def write_camera_frustum(source, destination, ego_file, exo_file):
    """Overlay the selected person's stabilized pose at each original source frame."""
    with np.load(ego_file, allow_pickle=False) as ego, np.load(exo_file, allow_pickle=False) as exo:
        indices = ego['frame_indices']
        start = int(indices[0])
        if start < 0 or not np.array_equal(indices, np.arange(start, start + len(indices))):
            raise ValueError('Expected a contiguous source-frame window for the frustum')
        exo_indices = exo['frame_indices']
        rows = np.searchsorted(exo_indices, indices)
        if np.any(rows >= len(exo_indices)) or not np.array_equal(exo_indices[rows], indices):
            raise ValueError('The exocentric camera poses do not cover the selected frames')
        timing = source_playback_timing(source, start, len(indices))
        with av.open(str(source)) as container:
            stream = container.streams.video[0]
            decoded = islice(container.decode(stream), start, start + len(indices))
            raw_first = next(decoded)
            aspect = stream.sample_aspect_ratio
            if aspect and abs(raw_first.rotation) == 90:
                aspect = 1 / aspect
            frames = display_frames(chain([raw_first], decoded))
            first = next(frames)
            hw = (first.height, first.width)
            k = resize_intrinsics(exo['intrinsics_native'][rows], exo['native_hw'], hw)
            projections = project_frustums(ego['ego_c2w'], ego['valid'], ego['ego_intrinsics'],
                                           ego['ego_image_hw'], exo['c2w'][rows], k, first.height)
            annotated = (draw_camera(frame.to_ndarray(format='rgb24'), projection)
                         for frame, projection in zip(chain([first], frames), projections, strict=True))
            with TemporaryDirectory(dir=destination.parent) as tmp:
                staged = Path(tmp) / destination.name
                write_generated_video(staged, annotated, timing, sample_aspect_ratio=aspect)
                staged.replace(destination)
