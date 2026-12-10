"""Photometric boundary fitting and calibrated pinhole remapping (CPU only)."""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from ..fisheye_camera import fisheye_intrinsics, project_fisheye624


@dataclass
class Boundary:
    model: str
    center: list[float]
    radii: list[float]
    angle_deg: float
    accepted: bool
    reason: str
    candidate_count: int = 0
    inlier_count: int = 0
    angular_bins: int = 0
    median_error_px: float | None = None

    def to_dict(self):
        return asdict(self)


def ellipse_distance(points, center, radii, angle_deg):
    """Approximate signed distance; negative inside, in source pixel units."""
    angle = np.deg2rad(angle_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    local = (np.asarray(points) - center) @ rotation
    return (np.linalg.norm(local / radii, axis=-1) - 1) * min(radii)


def angular_support(points, center):
    angles = np.arctan2(*(points - center).T[::-1])
    return len(np.unique(np.floor((angles + np.pi) * 24 / (2 * np.pi)).astype(int) % 24))


def largest_angular_gap(points, center):
    angles = np.sort(np.arctan2(*(points - center).T[::-1]))
    return float(np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi])))


def _circle(points):
    # Center before solving to avoid loss of precision at large pixel coordinates.
    origin = points.mean(axis=0)
    p = points - origin
    a = np.column_stack((2 * p, np.ones(len(p))))
    solution, _, rank, _ = np.linalg.lstsq(a, np.sum(p * p, axis=1), rcond=None)
    radius2 = solution[2] + np.sum(solution[:2] ** 2)
    if rank != 3 or radius2 <= 0:
        raise ValueError("Degenerate circle")
    return solution[:2] + origin, np.repeat(np.sqrt(radius2), 2), 0.


def _ellipse(points):
    center, diameters, angle = cv2.fitEllipse(points.astype(np.float32).reshape(-1, 1, 2))
    return np.array(center), np.array(diameters) / 2, float(angle)


def fit_boundary(points, expected_center, expected_radius, tolerance, model="auto", seed=0):
    """RANSAC rejects scene edges; broad angular support is required to accept a fit."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    fallback = Boundary("calibration", list(expected_center), [expected_radius] * 2, 0.,
                        False, "Too few reliable dark-border transitions", len(points))
    if len(points) < 40:
        return fallback, np.zeros(len(points), bool)
    rng = np.random.default_rng(seed)
    results = []
    for name, fitter, count in [("circle", _circle, 3), ("ellipse", _ellipse, 5)]:
        if name == "ellipse" and model == "circle":
            continue
        best = None
        best_count = 0
        for _ in range(500):
            try:
                center, radii, angle = fitter(points[rng.choice(len(points), count, replace=False)])
            except (ValueError, np.linalg.LinAlgError, cv2.error):
                continue
            if (not np.isfinite([*center, *radii, angle]).all()
                    or np.linalg.norm(center - expected_center) > .15 * expected_radius
                    or min(radii) < .7 * expected_radius or max(radii) > 1.3 * expected_radius
                    or max(radii) / min(radii) > 1.2):
                continue
            residual = np.abs(ellipse_distance(points, center, radii, angle))
            inliers = residual < tolerance
            if inliers.sum() > best_count:
                best, best_count = (center, radii, angle, inliers), inliers.sum()
        if best is None:
            continue
        center, radii, angle, inliers = best
        for _ in range(3):
            if inliers.sum() < max(10, count):
                break
            center, radii, angle = fitter(points[inliers])
            residual = np.abs(ellipse_distance(points, center, radii, angle))
            inliers = residual < tolerance
        if (inliers.sum() < 40 or inliers.mean() < .6
                or np.linalg.norm(center - expected_center) > .15 * expected_radius
                or min(radii) < .7 * expected_radius or max(radii) > 1.3 * expected_radius
                or max(radii) / min(radii) > 1.2):
            continue
        bins = angular_support(points[inliers], center)
        # A large lens circle is only visible in the four sensor corners. Its
        # arcs need not occupy half of all directions, but must surround center.
        if bins < 8 or largest_angular_gap(points[inliers], center) > np.deg2rad(135):
            continue
        result = Boundary(name, center.tolist(), radii.tolist(), angle, True,
                          "Persistent dark boundary with broad angular support", len(points),
                          int(inliers.sum()), bins, float(np.median(residual[inliers])))
        results.append((result, inliers))
    if not results:
        fallback.reason = "Boundary fit lacked sufficient inliers or angular support"
        return fallback, np.zeros(len(points), bool)
    chosen = results[0]
    if len(results) == 2:
        circle, ellipse = results[0][0], results[1][0]
        if (max(ellipse.radii) / min(ellipse.radii) > 1.025
                and (ellipse.inlier_count > 1.1 * circle.inlier_count
                     or (ellipse.inlier_count >= .95 * circle.inlier_count
                         and ellipse.median_error_px < .7 * circle.median_error_px))):
            chosen = results[1]
    return chosen


def detect_boundary(gray_frames, params, max_angle, source_size, *, percentile=90.,
                    dark_threshold=12., model="auto"):
    """Find a stable outer boundary on a temporal percentile image.

    gray_frames may be downscaled, but all returned geometry is in original pixels.
    Intensity is only a candidate filter: calibration, spatial fit, dark exterior,
    bright interior, and angular coverage must also agree.
    """
    aggregate = np.percentile(np.stack(gray_frames), percentile, axis=0).astype(np.float32)
    height, width = aggregate.shape
    source_width, source_height = source_size
    scale_xy = np.array([width / source_width, height / source_height])
    if abs(scale_xy[0] - scale_xy[1]) > .002:
        raise ValueError("Boundary analysis must preserve the image aspect ratio")
    scale = float(scale_xy.mean())
    center = (np.asarray(params[1:3]) + .5) * scale_xy - .5
    phi = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    directions = np.column_stack((np.cos(phi), np.sin(phi)))
    angle = min(max_angle, np.deg2rad(85.))
    cone = np.column_stack((directions * np.tan(angle), np.ones(len(phi))))
    ring = project_fisheye624(cone, params)
    expected_radius = float(np.median(np.linalg.norm(ring - params[1:3], axis=1)))
    if not np.isfinite(expected_radius) or expected_radius <= 0:
        raise ValueError("Invalid calibrated boundary radius")
    radius = expected_radius * scale
    rs = np.arange(.65 * radius, 1.3 * radius, 1.)
    xy = center + directions[:, None, :] * rs[None, :, None]
    valid = ((xy[..., 0] >= 0) & (xy[..., 0] <= width - 1)
             & (xy[..., 1] >= 0) & (xy[..., 1] <= height - 1))
    profiles = cv2.remap(aggregate, xy[..., 0].astype(np.float32),
                         xy[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    profiles = cv2.GaussianBlur(profiles, (9, 1), 1.5)
    points = []
    # 10 analysis pixels of dark exterior and a clear brighter interior are needed.
    for ray, inside, coords in zip(profiles, valid, xy):
        valid_indices = np.flatnonzero(inside)
        if len(valid_indices) < 30:
            continue
        stop = int(valid_indices[-1]) + 1
        crossings = np.flatnonzero((ray[:-1] > dark_threshold) & (ray[1:] <= dark_threshold)) + 1
        for index in crossings[::-1]:
            if index < 24 or stop - index < 12:
                continue
            exterior = ray[index + 2:stop - 2]
            interior = ray[index - 24:index - 6]
            if (np.mean(exterior <= dark_threshold + 3) >= .9
                    and np.median(interior) >= dark_threshold + 6):
                points.append((coords[index] + .5) / scale_xy - .5)
                break
    points = np.asarray(points).reshape(-1, 2)
    result, inliers = fit_boundary(points, np.asarray(params[1:3]), expected_radius,
                                   tolerance=max(2. / scale, .012 * expected_radius), model=model)
    return result, points, inliers, aggregate


def source_support(params, size, valid_radius, max_angle, boundary, margin_px):
    """Source mask intersects image bounds, detected support and calibrated support.

    A projected angular cone gives a smooth sensor-plane boundary. The exact
    angular constraint is additionally checked for every output ray in make_map.
    """
    width, height = size
    yy, xx = np.indices((height, width), dtype=np.float64)
    points = np.stack((xx, yy), axis=-1)
    radius = np.linalg.norm(points - params[1:3], axis=-1)
    valid = np.ones((height, width), bool)
    if valid_radius is not None:
        valid &= radius <= valid_radius
    if max_angle < np.pi / 2:
        phi = np.linspace(0, 2 * np.pi, 2048, endpoint=False)
        rays = np.column_stack((np.cos(phi) * np.tan(max_angle),
                                np.sin(phi) * np.tan(max_angle), np.ones(len(phi))))
        contour = project_fisheye624(rays, params)
        if not np.isfinite(contour).all():
            raise ValueError("Nonfinite calibrated visibility contour")
        cone_mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(cone_mask, [np.rint(contour * 16).astype(np.int32)], 1, shift=4)
        valid &= cone_mask.astype(bool)
    if boundary.accepted:
        valid &= ellipse_distance(points, boundary.center, boundary.radii, boundary.angle_deg) <= 0
    # Pad first: the image edges are invalid outside the image, even for a full mask.
    padded = np.pad(valid.astype(np.uint8), 1)
    distances = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    return (valid & (distances > margin_px)).astype(np.uint8)


def sdk_angular_contour(params, max_angle):
    """Project the exact calibrated half-angle, without an extra radius limit."""
    if not np.isfinite(max_angle) or not 0 < max_angle < np.pi / 2:
        raise ValueError("SDK-angle pinhole requires a calibrated half-angle below 90 degrees")
    phi = np.linspace(0, 2 * np.pi, 2048, endpoint=False)
    rays = np.column_stack((np.cos(phi) * np.tan(max_angle),
                            np.sin(phi) * np.tan(max_angle), np.ones(len(phi))))
    return project_fisheye624(rays, params)


def sdk_angular_support(params, size, max_angle):
    """Classify source pixel centers by SDK-unprojected ray angle only."""
    from projectaria_tools.core import calibration, sophus

    sdk_angular_contour(params, max_angle)
    width, height = size
    camera = calibration.CameraCalibration(
        "camera-rgb", calibration.CameraModelType.FISHEYE624, np.asarray(params),
        sophus.SE3(), width, height, None, max_angle, "angular-support")
    yy, xx = np.indices((height, width), dtype=float)
    rays = np.asarray([camera.unproject_no_checks(pixel)
                       for pixel in np.column_stack((xx.ravel(), yy.ravel()))])
    angles = np.arctan2(np.linalg.norm(rays[:, :2], axis=1), rays[:, 2])
    valid = np.isfinite(rays).all(axis=1) & (angles <= max_angle)
    return valid.reshape(height, width).astype(np.uint8)


def make_map(params, support, max_angle, size, focal, *, sample_size=None, outer_edges=False):
    """Evaluate pinhole rays; returned K always uses the requested output pixels.

    A smaller sample_size evaluates the same ray footprint on a coarse grid.
    outer_edges includes pixel edges, making the searched FOV independent of
    target sampling density and covering high-resolution corner pixel centers.
    """
    width, height = size
    cx, cy = (width - 1) / 2, (height - 1) / 2
    sample_width, sample_height = size if sample_size is None else sample_size
    start, end_x, end_y = (-.5, width - .5, height - .5) if outer_edges else (0., width - 1., height - 1.)
    xx, yy = np.meshgrid(np.linspace(start, end_x, sample_width),
                         np.linspace(start, end_y, sample_height))
    rays = np.stack(((xx - cx) / focal, (yy - cy) / focal, np.ones_like(xx)), axis=-1)
    pixels = project_fisheye624(rays, params)
    map_x, map_y = pixels[..., 0].astype(np.float32), pixels[..., 1].astype(np.float32)
    h, w = support.shape
    # All four bilinear source neighbours must be usable, even at a curved boundary.
    finite = np.isfinite(pixels).all(axis=-1)
    x = np.floor(np.where(finite, map_x, 0)).astype(int)
    y = np.floor(np.where(finite, map_y, 0)).astype(int)
    bounds = finite & (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
    x, y = np.clip(x, 0, w - 2), np.clip(y, 0, h - 2)
    valid = bounds & support[y, x].astype(bool) & support[y + 1, x].astype(bool)
    valid &= support[y, x + 1].astype(bool) & support[y + 1, x + 1].astype(bool)
    valid &= np.arctan(np.linalg.norm(rays[..., :2], axis=-1)) <= max_angle
    K = np.array([[focal, 0., cx], [0., focal, cy], [0., 0., 1.]])
    return map_x, map_y, valid, K


def choose_angular_pinhole(params, source_size, max_angle, size, *, search_edge=448, diagnostics=None):
    """Fit outer crop corners to the cone; narrow only for source sensor bounds."""
    sdk_angular_contour(params, max_angle)
    sensor = np.ones((source_size[1], source_size[0]), dtype=np.uint8)
    scale = min(1., search_edge / max(size))
    small = tuple(max(2, round(value * scale)) for value in size)
    minimum_focal = float(np.hypot(size[0] / 2, size[1] / 2) / np.tan(max_angle))

    def fits(focal):
        return (make_map(params, sensor, max_angle, size, focal, sample_size=small, outer_edges=True)[2].all()
                and make_map(params, sensor, max_angle, size, focal)[2].all())

    focal = minimum_focal
    if not fits(focal):
        lo, hi = focal, focal * 2
        for _ in range(16):
            if fits(hi):
                break
            hi *= 2
        else:
            raise ValueError("No SDK-angle pinhole crop fits the source sensor")
        for _ in range(28):
            mid = (lo + hi) / 2
            if fits(mid):
                hi = mid
            else:
                lo = mid
        focal = hi
    if diagnostics is not None:
        diagnostics.update(search_image_size_wh=list(small), search_covers_outer_pixel_edges=True,
                           cone_half_angle_rad=max_angle, angular_only_crop_focal_px=minimum_focal,
                           crop_focal_px=focal, sensor_bounds_required_narrowing=bool(focal > minimum_focal),
                           additional_focal_safety_multiplier=1.0)
    return make_map(params, sensor, max_angle, size, focal)


def choose_pinhole(params, support, max_angle, size, *, search_edge=448, diagnostics=None):
    """Search on a coarse grid, then validate the actual requested output grid.

    Search covers the rectangle's outer pixel edges. In target pixel units this
    is equivalent to scaling focal lengths and (principal_point + .5), then
    subtracting .5 from the latter. No low-resolution RGB or warp is upsampled.
    """
    if search_edge < 16:
        raise ValueError("FOV search edge must be at least 16 pixels")
    scale = min(1., search_edge / max(size))
    search_size = tuple(max(2, round(value * scale)) for value in size)

    def coarse_valid(focal):
        return make_map(params, support, max_angle, size, focal,
                        sample_size=search_size, outer_edges=True)[2].all()

    lo, hi = max(size) * .01, float(max(size))
    for _ in range(16):
        if coarse_valid(hi):
            break
        hi *= 2
    else:
        raise ValueError("No clean centered pinhole view: the optical center is outside usable support")
    for _ in range(32):
        mid = (lo + hi) / 2
        if coarse_valid(mid):
            hi = mid
        else:
            lo = mid
    focal = hi * 1.0001
    # Usually one full-resolution check suffices. Rasterized support boundaries
    # can hide gaps between coarse samples; narrow the FOV if any actual pixel
    # is invalid. This avoids repeating the 32-step search at full resolution.
    for attempt in range(16):
        result = make_map(params, support, max_angle, size, focal)
        if result[2].all():
            if diagnostics is not None:
                diagnostics.update(search_image_size_wh=list(search_size),
                                   search_covers_outer_pixel_edges=True,
                                   output_validation_passes=attempt + 1,
                                   validation_focal_multiplier=float(focal / (hi * 1.0001)))
            return result
        del result
        focal *= 1 + 2 ** attempt / search_edge
    raise ValueError("Pinhole validity check failed after coarse FOV selection")


def covering_pinhole(params, support, max_angle, size):
    """Enclose the entire calibrated forward cone, retaining the green region.

    The cone projects to a disk of radius f*tan(max_angle). Fit that disk
    between the outermost pixel centers along the shorter output dimension.
    The image may have invalid corners; make_map supplies its validity mask.
    Unlike choose_pinhole, this does not discard support to obtain a full rectangle.
    """
    if not np.isfinite(max_angle) or not 0 < max_angle < np.pi / 2:
        raise ValueError("A covering pinhole requires a calibrated half-angle below 90 degrees")
    if min(size) < 2:
        raise ValueError("A covering pinhole requires at least two pixels per dimension")
    focal = (min(size) - 1) / (2 * np.tan(max_angle))
    result = make_map(params, support, max_angle, size, focal)
    if not result[2].any():
        raise ValueError("The covering pinhole has no valid output pixels")
    return result


def reconstruct_mapping(report):
    """Rebuild the fixed mapping and masks in memory from a saved report.

    Supports original fisheye, covering pinhole and cropped pinhole reports.
    This uses the saved K directly; it does not repeat boundary detection or FOV
    selection. Legacy pinhole reports retain their all-valid requirement.
    """
    params = np.asarray(report["source_projection_params"], dtype=np.float64)
    K = np.asarray(report["intrinsics"], dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0:
        raise ValueError("Invalid saved camera intrinsics")
    size = report["output_image_size_wh"]
    max_angle = report["source_max_solid_angle_rad"]
    angular = report.get("support_policy") == "sdk-angle"
    if angular:
        support = sdk_angular_support(params, report["source_image_size_wh"], max_angle)
    else:
        support = source_support(params, report["source_image_size_wh"],
                                 report.get("source_valid_radius_px"), max_angle,
                                 Boundary(**report["boundary"]), report["safety_margin_source_px"])
    if report.get("camera_model") == "FISHEYE624":
        if list(size) != list(report["source_image_size_wh"]):
            raise ValueError("The original fisheye setting must preserve source dimensions")
        if not np.allclose(K, fisheye_intrinsics(params), atol=1e-9, rtol=0):
            raise ValueError("Fisheye intrinsics disagree with the projection parameters")
        map_y, map_x = np.indices((size[1], size[0]), dtype=np.float32)
        return {"map_x": map_x, "map_y": map_y, "intrinsics": K,
                "valid_mask": support.astype(bool), "source_valid_mask": support.astype(bool)}
    if report.get("camera_model", "pinhole") != "pinhole":
        raise ValueError("Unsupported saved camera model")
    # SDK-angle pinholes test the output ray's angle directly. Their bilinear
    # neighbours need to fit the sensor, without eroding the angular cone.
    sampling = np.ones_like(support) if angular else support
    map_x, map_y, valid, rebuilt_K = make_map(params, sampling, max_angle, size, K[0, 0])
    if not np.allclose(K, rebuilt_K, atol=1e-9, rtol=0):
        raise ValueError("Expected centered pinhole intrinsics with equal X/Y focal lengths")
    if report.get("camera_setting") == "pinhole_full":
        if not valid.any():
            raise ValueError("Saved covering pinhole view has no valid source support")
    elif not valid.all():
        raise ValueError("Saved pinhole view is inconsistent with its valid source support")
    return {"map_x": map_x, "map_y": map_y, "intrinsics": K,
            "valid_mask": valid, "source_valid_mask": support.astype(bool)}
