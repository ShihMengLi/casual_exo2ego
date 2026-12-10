"""Robust scale/translation fitting; head rotation is never fitted to depth."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return values[order[np.searchsorted(cumulative, cumulative[-1]*.5)]]


def solve_scale_translation(x, y, weights):
    w = weights / weights.sum()
    mx, my = w @ x, w @ y
    dx, dy = x-mx, y-my
    denominator = np.sum(w[:,None]*dx*dx)
    if denominator < 1e-10:
        return np.nan, np.full(3, np.nan)
    scale = np.sum(w[:,None]*dx*dy) / denominator
    return scale, my-scale*mx


def ransac_scale_translation(x, y, weights, *, seed=0, iterations=160, tolerance=.04):
    """Fit y=s*x+t in common source-camera axes. Tolerance is in body meters.

    Consensus is scored by confidence and semantic weights, using a truncated
    quadratic cost. Hypotheses with insufficient body-space baseline are skipped.
    """
    rng = np.random.default_rng(seed)
    probabilities = weights / weights.sum()
    best_score, best = -np.inf, None
    if len(x) < 6 or np.count_nonzero(weights) < 6:
        return None
    for _ in range(iterations):
        ids = rng.choice(len(x), 3, replace=False, p=probabilities)
        if np.max(np.linalg.norm(x[ids]-x[ids[0]], axis=1)) < .04:
            continue
        scale, center = solve_scale_translation(x[ids], y[ids], weights[ids])
        if not .1 < scale < 10:
            continue
        distances = np.linalg.norm(y-(scale*x+center), axis=1)
        score = np.sum(weights*np.maximum(0, 1-(distances/(tolerance*scale))**2))
        if score > best_score:
            best_score, best = score, (scale, center)
    if best is None:
        return None
    scale, center = best
    for _ in range(12):
        residual = np.linalg.norm(y-(scale*x+center), axis=1)/(tolerance*scale)
        w = weights*np.maximum(0, 1-residual**2)**2
        if np.count_nonzero(w) < 6:
            return None
        new_scale, new_center = solve_scale_translation(x, y, w)
        if not .1 < new_scale < 10:
            return None
        scale, center = new_scale, new_center
    inliers = np.linalg.norm(y-(scale*x+center), axis=1) < tolerance*scale
    return scale, center, inliers


def robust_center(x, y, weights, scale, tolerance=.04):
    offsets = y-scale*x
    center = np.array([weighted_median(offsets[:, k], weights) for k in range(3)])
    for _ in range(15):
        residual = np.linalg.norm(offsets-center, axis=1)/(tolerance*scale)
        w = weights*np.maximum(0, 1-residual**2)**2
        if w.sum() <= 0:
            break
        updated = (w @ offsets)/w.sum()
        if np.linalg.norm(updated-center) < 1e-7:
            center = updated
            break
        center = updated
    distances = np.linalg.norm(offsets-center, axis=1)
    return center, distances < tolerance*scale, distances


def sequence_scale(scales, qualities):
    """Median/MAD gate across reliable frames, then a weighted median scale."""
    good = np.isfinite(scales) & (scales > .1) & (scales < 10) & (qualities > 0)
    if not good.any():
        return np.nan, good
    log_scales = np.log(scales[good])
    median = weighted_median(log_scales, qualities[good])
    mad = weighted_median(abs(log_scales-median), qualities[good])
    accepted = good.copy()
    accepted[good] = abs(log_scales-median) <= max(.15, 3*1.4826*mad)
    return float(np.exp(weighted_median(np.log(scales[accepted]), qualities[accepted]))), accepted


def finish_trajectory(centers, rotations, reliable, times, scale, *, max_gap=3, smoothing=.2):
    """Regularize translation only; preserve every measured head rotation.

    Only bounded short gaps are filled. Rotations in those gaps are SLERP of
    surrounding reliable poses. Long gaps and ends remain explicitly invalid.
    """
    centers, rotations = centers.copy(), rotations.copy()
    valid, interpolated = reliable.copy(), np.zeros(len(reliable), bool)
    indices = np.flatnonzero(reliable)
    for left, right in zip(indices[:-1], indices[1:]):
        gap = right-left-1
        if 0 < gap <= max_gap:
            ids = np.arange(left+1, right)
            a = (times[ids]-times[left])/(times[right]-times[left])
            centers[ids] = (1-a[:,None])*centers[left]+a[:,None]*centers[right]
            rotations[ids] = Slerp(times[[left,right]], Rotation.from_matrix(rotations[[left,right]]))(times[ids]).as_matrix()
            valid[ids], interpolated[ids] = True, True
    # Robust data term plus acceleration penalty on each contiguous valid run.
    # This is a frame-domain penalty; no world-up or rotational smoothing occurs.
    starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]])
    ends = np.flatnonzero(valid & ~np.r_[valid[1:], False])+1
    if smoothing > 0:
        for start, end in zip(starts, ends):
            n = end-start
            if n < 3:
                continue
            raw = centers[start:end].copy()
            d = np.diff(np.eye(n), n=2, axis=0)
            base = np.where(interpolated[start:end], .25, 1.)
            estimate = raw.copy()
            for _ in range(4):
                residual = np.linalg.norm(estimate-raw, axis=1)
                w = base*np.minimum(1, .06*scale/np.maximum(residual, 1e-12))
                estimate = np.linalg.solve(np.diag(w)+smoothing*d.T@d, w[:,None]*raw)
            centers[start:end] = estimate
    centers[~valid], rotations[~valid] = np.nan, np.nan
    return centers, rotations, valid, interpolated
