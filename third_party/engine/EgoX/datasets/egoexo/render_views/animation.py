"""Seeded, independently sampled FOV and fisheye strength with shared directions."""

from dataclasses import replace
import hashlib
import math

import numpy as np

from .camera import CameraSequence, TRANSITION_MODEL


DEFAULTS = dict(seed=42, min_segment_frames=10, max_segment_frames=24,
                fov_fraction_range=[.655, 1.], distortion_range=[0., 1.])


def motion_options(options):
    if not isinstance(options, dict) or set(options)-set(DEFAULTS):
        raise ValueError('Unknown random_motion options')
    values = dict(DEFAULTS, **options)
    for key in ('seed', 'min_segment_frames', 'max_segment_frames'):
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f'{key} must be an integer')
    if values['seed'] < 0 or values['min_segment_frames'] < 10:
        raise ValueError('Require a nonnegative seed and min_segment_frames >= 10')
    if values['max_segment_frames'] < values['min_segment_frames']:
        raise ValueError('max_segment_frames must be >= min_segment_frames')
    for key in ('fov_fraction_range', 'distortion_range'):
        bounds = np.asarray(values[key], dtype=float)
        if (bounds.shape != (2,) or not np.isfinite(bounds).all()
                or not 0 <= bounds[0] < bounds[1] <= 1
                or key == 'fov_fraction_range' and bounds[0] == 0):
            raise ValueError(f'{key} requires two increasing fractions within [0,1]')
        values[key] = bounds.tolist()
    return values


def random_schedule(n, options, clip_key, max_hfov_deg):
    """Partition all frame intervals, then sample monotone, eased movements.

    Ten intervals means endpoint frame indices differ by at least ten. For a
    56-frame clip the defaults yield 3--5 movements, with arbitrary internal
    boundaries. Each control has its own easing exponent and displacement.
    """
    options = motion_options(options)
    low, high = options['min_segment_frames'], options['max_segment_frames']
    intervals = n-1
    if intervals < low or not np.isfinite(max_hfov_deg) or not 0 < max_hfov_deg < 180:
        raise ValueError('Clip is too short for a movement or has invalid source FOV')
    least, most = math.ceil(intervals/high), intervals//low
    if least > most:
        raise ValueError('Segment duration bounds cannot cover this clip exactly')
    seed = int.from_bytes(hashlib.sha256(f"{options['seed']}:{clip_key}".encode()).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    count = int(rng.integers(least, most+1))
    durations, remaining = [], intervals
    for k in range(count):
        left = count-k-1
        duration = int(rng.integers(max(low, remaining-left*high), min(high, remaining-left*low)+1))
        durations.append(duration)
        remaining -= duration
    rng.shuffle(durations)
    kinds = ['widen', 'narrow', 'distortion_only'][:count]
    kinds += rng.choice(['widen', 'narrow', 'distortion_only'], max(0, count-3)).tolist()
    rng.shuffle(kinds)
    fmin, fmax = np.asarray(options['fov_fraction_range'])*max_hfov_deg
    dmin, dmax = options['distortion_range']
    fov = float(rng.uniform(fmin+.15*(fmax-fmin), fmax-.15*(fmax-fmin)))
    strength = float(rng.uniform(dmin+.15*(dmax-dmin), dmax-.15*(dmax-dmin)))
    fovs, strengths = np.empty(n), np.empty(n)
    fovs[0], strengths[0] = fov, strength
    segments, start = [], 0

    def move(value, bound):
        fraction = 1. if rng.random() < .2 else float(rng.uniform(.35, .9))
        return float(value+(bound-value)*fraction)

    for kind, duration in zip(kinds, durations):
        if kind == 'widen' and fov >= fmax-1e-8:
            kind = 'narrow'
        elif kind == 'narrow' and fov <= fmin+1e-8:
            kind = 'widen'
        next_fov, next_strength = fov, strength
        if kind == 'distortion_only':
            bound = dmax if rng.random() < .5 else dmin
            if abs(bound-strength) < 1e-8:
                bound = dmin if bound == dmax else dmax
            next_strength = move(strength, bound)
        else:
            next_fov = move(fov, fmax if kind == 'widen' else fmin)
            # Holding distortion is allowed when FOV changes, with no fixed
            # relationship between their displacement or instantaneous speed.
            if rng.random() >= .25:
                next_strength = move(strength, dmax if kind == 'widen' else dmin)
        end = start+duration
        powers = rng.uniform(2., 4., 2)
        t = np.linspace(0., 1., duration+1)
        for values, a, b, power in zip((fovs, strengths), (fov, strength),
                                      (next_fov, next_strength), powers):
            u = t**power/(t**power+(1-t)**power)
            values[start:end+1] = a+(b-a)*u
        segments.append(dict(start_frame=start, end_frame=end, duration_frames=duration,
            movement=kind, hfov_deg=[fov, next_fov], fisheye_strength=[strength, next_strength],
            easing_powers=powers.tolist()))
        start, fov, strength = end, next_fov, next_strength
    return dict(schema='random_fov_fisheye_v2', target_lens='pinhole_equidistant',
                clip=clip_key, options=options, effective_seed=seed,
                source_max_hfov_deg=float(max_hfov_deg), hfov_bounds_deg=[float(fmin), float(fmax)],
                segments=segments, hfov_deg=fovs.tolist(), fisheye_strength=strengths.tolist())


def random_camera(fish, wh, options, clip_key):
    """Choose the zoom for each lens blend to realize its requested angular FOV.

    Strength zero is a true pinhole, one is an ideal equidistant fisheye. The
    horizontal rays +/-hfov/2 map to the left/right pixel edges; angular support
    never exceeds the source limit. Original source availability is additionally
    applied by every renderer, using its native calibration and mask.
    """
    if fish.model != 'FISHEYE624':
        raise ValueError('Random motion requires a calibrated FISHEYE624 source')
    wh = tuple(wh)
    animation = random_schedule(fish.n, options, clip_key, np.rad2deg(2*fish.max_angle.min()))
    strength = np.asarray(animation['fisheye_strength'])
    K = np.repeat(np.eye(3)[None], fish.n, 0)
    # The transition model blends tan(theta) with theta*P(theta). Zero target
    # coefficients make P=1 and remove tangential/prism terms, giving
    # r=(1-s)*tan(theta)+s*theta. Its radial derivative is positive and its
    # magnification relative to pinhole is nonincreasing toward the edges.
    # Keep the recorded calibration on `fish` for RGB sampling/source support.
    unit = CameraSequence(TRANSITION_MODEL, wh, K, np.zeros_like(fish.distortion), fish.E.copy(),
        fish.frames.copy(), fish.fps, fish.max_angle.copy(), pinhole_weight=1-strength)
    for i, hfov in enumerate(animation['hfov_deg']):
        tangent = np.tan(np.deg2rad(hfov/2))
        uv = unit.project(np.array([[-tangent, 0., 1.], [tangent, 0., 1.]]), i)
        span = uv[1, 0]-uv[0, 0]
        if not np.isfinite(uv).all() or span <= 0:
            raise ValueError('Lens has an invalid horizontal FOV span')
        focal = wh[0]/span
        K[i, 0, 0] = K[i, 1, 1] = focal
        K[i, 0, 2] = (wh[0]-1)/2-focal*uv[:, 0].mean()
        K[i, 1, 2] = (wh[1]-1)/2
    # Endpoint masks describe saved cameras at their original zoom. They do not
    # apply here: use the remapped source support even at strength 0 or 1.
    return replace(unit, K=K, animation=animation).validate()
