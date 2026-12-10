#!/usr/bin/env python3
"""Render every prepared Nymeria ego clip with its recorded poses and calibration."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2

from render_lattice import DEFAULT_INPUT, HERE, digest, read_json, rgb_color, verify_video


def atomic_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix='.summary-',
                                     suffix='.json',delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(value,handle,indent=2,allow_nan=False)
        handle.write('\n')
    temporary.replace(path)


def validate_result(source, output, settings, code_hashes, decode):
    """Reject stale/incomplete results instead of silently skipping or replacing them."""
    if {p.name for p in output.iterdir()} != {'lattice.mp4','metadata.json'}:
        raise ValueError('Expected exactly lattice.mp4 and metadata.json')
    original = read_json(source/'metadata.json')
    record = read_json(output/'metadata.json')
    if (not record.get('complete') or record.get('schema') != 'wonder_inspired_lattice_v1'
            or record.get('source_directory') != str(source)
            or record.get('code_sha256') != code_hashes):
        raise ValueError('Result has different provenance or renderer code')
    for key in ('num_frames','fps','image_size_wh','camera_model','length_unit','timestamps_ns'):
        if record.get(key) != original.get(key):
            raise ValueError(f'Result source mismatch: {key}')
    for key,value in settings.items():
        if record.get('geometry',{}).get(key) != value:
            raise ValueError(f'Result rendering setting mismatch: {key}')
    source_names = ['metadata.json','extrinsics.txt','intrinsics.txt','distortion.json',
                    'valid_mask.png',original['ego_video']]
    hashes = {name:digest(source/name) for name in source_names}
    if record.get('source_sha256') != hashes:
        raise ValueError('Source files have changed since this result was rendered')
    expected = dict(frames=original['num_frames'],fps=original['fps'],size_wh=original['image_size_wh'])
    if record.get('checks',{}).get('videos',{}).get('lattice.mp4') != expected:
        raise ValueError('Missing or mismatched encoded-video validation')
    if decode:
        verify_video(output/'lattice.mp4',original['image_size_wh'],original['num_frames'],original['fps'])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root',type=Path,default=DEFAULT_INPUT.parents[2])
    parser.add_argument('--output-root',type=Path,default=HERE.parent/'datasets/nymeria_dataset/lattice_representation/ranked_selected_50_exo_faces_pad3_640_magenta')
    parser.add_argument('--report-dir',type=Path,default=HERE/'results/batch_ranked_selected_50')
    parser.add_argument('--workers',type=int,default=4,help='Concurrent renderer processes')
    parser.add_argument('--limit',type=int,help='Render only the first N clips for a smoke check')
    parser.add_argument('--spacing',type=float,default=1.0)
    parser.add_argument('--rod-radius',type=float,default=.012)
    parser.add_argument('--node-radius',type=float,default=.06)
    parser.add_argument('--edge-color',type=rgb_color,default='107,111,123')
    parser.add_argument('--joint-color',type=rgb_color,default='203,76,57')
    parser.add_argument('--sphere-warps',type=int,default=72)
    parser.add_argument('--sphere-weft-deg',type=float,default=5.0)
    parser.add_argument('--sphere-major-width',type=float,default=6.0)
    parser.add_argument('--far',type=float,default=3.0)
    parser.add_argument('--supersample',type=int,default=2)
    parser.add_argument('--ffmpeg',default='/sw/contrib/forsyth-src/ffmpeg/bin/ffmpeg')
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Workers and optional limit must be positive')
    root, output_root, reports = args.input_root.resolve(),args.output_root.resolve(),args.report_dir.resolve()
    if not root.is_dir():
        parser.error(f'Input root not found: {root}')
    # Discover clip directories first, so missing fisheye metadata becomes a failure.
    clips = sorted(path for path in root.glob('*/*') if path.is_dir())
    if not clips:
        parser.error('No sequence/clip directories found')
    discovered = len(clips)
    if args.limit is not None:
        clips = clips[:args.limit]
    sources = [(clip/'fisheye') for clip in clips]
    settings = dict(spacing_m=args.spacing,rod_radius_m=args.rod_radius,node_radius_m=args.node_radius,
        edge_base_color_rgb=list(args.edge_color),joint_base_color_rgb=list(args.joint_color),
        draw_distance_m=args.far,sphere_warps=args.sphere_warps,
        sphere_latitude_step_deg=args.sphere_weft_deg,sphere_major_width_multiplier=args.sphere_major_width,
        supersample=args.supersample)
    common_args = []
    for name in ('spacing','rod_radius','node_radius','edge_color','joint_color','sphere_warps',
                 'sphere_weft_deg','sphere_major_width','far','supersample','ffmpeg'):
        value = getattr(args,name)
        if name.endswith('_color'):
            value = ','.join(map(str,value))
        common_args.extend(['--'+name.replace('_','-'),str(value)])
    code_hashes = {name:digest(HERE/name) for name in ('render_lattice.py','lattice.frag')}
    reports.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    environment = {**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1',
                   'OPENCV_FOR_THREADS_NUM':'1','PYTHONUNBUFFERED':'1'}
    started = time.monotonic()
    results = {}
    report = dict(complete=False,started_utc=datetime.now(timezone.utc).isoformat(),
        input_root=str(root),output_root=str(output_root),discovered_clips=discovered,
        selected_clips=len(sources),workers=args.workers,settings=settings,code_sha256=code_hashes,
        batch_script_sha256=digest(Path(__file__)),results=results)
    summary_path = reports/'summary.json'

    def save_report():
        report['counts'] = {status:sum(item['status']==status for item in results.values())
                            for status in ('rendered','skipped','failed')}
        report['elapsed_seconds'] = time.monotonic()-started
        atomic_json(summary_path,report)

    def run_clip(source):
        relative = source.relative_to(root)
        output = output_root/relative
        result = dict(source=str(source),output=str(output))
        try:
            if output.exists():
                validate_result(source,output,settings,code_hashes,decode=True)
                result['status'] = 'skipped'
            else:
                log_path = reports/'logs'/relative/'render.log'
                log_path.parent.mkdir(parents=True,exist_ok=True)
                command = [sys.executable,str(HERE/'render_lattice.py'),
                           '--input',str(source),'--output',str(output),*common_args]
                with log_path.open('w') as log:
                    process = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=environment)
                if process.returncode:
                    result['log'] = str(log_path)
                    raise RuntimeError(f'Renderer exited {process.returncode}: {log_path.read_text()[-1800:]}')
                validate_result(source,output,settings,code_hashes,decode=False)
                result['status'] = 'rendered'
        except Exception as exc:
            result.update(status='failed',error=str(exc))
        return str(relative),result

    save_report()
    print(f'Rendering {len(sources)} clips with {args.workers} workers into {output_root}',flush=True)
    print(f'Batch report: {summary_path}',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_clip,source) for source in sources]
        for future in as_completed(futures):
            relative,result = future.result()
            results[relative] = result
            save_report()
            counts = report['counts']
            print(f"[{len(results)}/{len(sources)}] {result['status']}: {relative} | "
                  f"rendered={counts['rendered']} skipped={counts['skipped']} failed={counts['failed']}",flush=True)
            if result['status']=='failed':
                print(result['error'],flush=True)
    report['complete'] = report['counts']['failed']==0 and len(results)==len(sources)
    report['finished_utc'] = datetime.now(timezone.utc).isoformat()
    save_report()
    print(f"Finished: {report['counts']}; elapsed {report['elapsed_seconds']/60:.1f} minutes",flush=True)
    if not report['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
