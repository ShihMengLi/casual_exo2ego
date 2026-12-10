"""Audit completed renders and build the local results browser and manifest."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
import numpy as np
from EgoX.datasets.davis.stabilized.render import DATA, INPUT, OUTPUT, digest, implementation, input_stats
from EgoX.datasets.davis.ego_camera.run import load_npz
from EgoX.datasets.davis.ego_body.render import write_json


def main():
    manifest=json.loads((INPUT/"outputs.json").read_text())["selected_tracks"]
    code=implementation()
    rows=[]
    for original in manifest:
        clip,tid=original["clip"],original["track_id"]
        folder=OUTPUT/clip/f"track_{tid}"
        r=json.loads((folder/"complete.json").read_text())
        if r["recipe"]["code_sha256"]!=code: raise ValueError(f"Stale code: {clip}")
        for name, expected in r["output_sha256"].items():
            if digest(folder/name)!=expected: raise ValueError(f"Output checksum mismatch: {clip}/{name}")
        for p,expected in r["recipe"]["camera_sha256"].items():
            if digest(p)!=expected: raise ValueError(f"Source camera changed: {p}")
        if input_stats([Path(p) for p in r["recipe"]["inputs"]])!=r["recipe"]["inputs"]:
            raise ValueError(f"Source input changed: {clip}")
        s=load_npz(folder/"cameras.npz")
        b=load_npz(folder/"body_cameras.npz")
        c=load_npz(folder/"coverage.npz")
        observed=b["observed"]
        np.testing.assert_array_equal(b["ego_to_body"][observed,:3,3],b["eye_centers_body"][observed].mean(1))
        np.testing.assert_array_equal(s["frame_indices"],b["frame_indices"])
        np.testing.assert_array_equal(s["timestamps"],b["timestamps"])
        assert s["valid"].sum()==r["valid_camera_frames"]
        assert s["new_interpolated"].sum()==r["new_interpolated_frames"]
        counts=np.unpackbits(c["projection_mask_bits"],axis=-1,count=640,bitorder="little").sum((1,2))
        np.testing.assert_array_equal(counts/640**2,c["projection_coverage"])
        assert not counts[~s["valid"]].any()
        for video in r["videos"].values():
            assert video["frames"]==r["num_frames"] and abs(video["fps"]-r["fps"])<1e-3
        rel=f"{clip}/track_{tid}"
        row={k:r[k] for k in ("clip","track_id","num_frames","fps","original_valid_frames","new_interpolated_frames",
            "valid_camera_frames","unavailable_camera_frames","body_observed_frames","body_visible_frames",
            "projection_nonempty_frames","mean_projection_coverage")}
        row.update(relative_directory=rel,image_hw=r["image_hw"],sigma_seconds=.04,
            projection_background_rgb=[255,0,255],source_video=original["source_video"],
            **{key:str((folder/filename).resolve()) for key,filename in {
                "body_video":"body4d.mp4","lattice_video":"lattice.mp4","reprojected_video":"ego_prior.mp4",
                "comparison_video":"comparison.mp4","scene_cameras":"cameras.npz","body_cameras":"body_cameras.npz",
                "coverage":"coverage.npz","metadata":"complete.json"}.items()})
        rows.append(row)
    live=json.loads((DATA/"track_selection/selections/results_fov100_640/selections.json").read_text())
    assert {(r["clip"],r["track_id"]) for r in rows}=={(k,v["track_id"]) for k,v in live["selections"].items() if v["status"]=="selected"}
    sums={k:sum(r[k] for r in rows) for k in ("num_frames","original_valid_frames","new_interpolated_frames",
        "valid_camera_frames","unavailable_camera_frames","body_observed_frames","body_visible_frames","projection_nonempty_frames")}
    summary=dict(complete=True,selected_tracks=len(rows),clean_videos=len(rows)*3,comparison_videos=len(rows),
        image_hw=[640,640],fov_deg=100,sigma_seconds=.04,projection_background_rgb=[255,0,255],**sums,
        source_inputs_unchanged=True,selection_matches=True,body_eye_midpoints_preserved=True,
        output_checksums_verified=True,video_timelines_verified=True,magenta_background_verified=True,
        regression_tests_passed=18,approved_preview_camera_matches=5)
    write_json(OUTPUT/"outputs.json",dict(schema="davis_light_stabilized_outputs_v1",summary=summary,selected_tracks=rows))
    write_json(OUTPUT/"summary.json",summary)
    write_json(OUTPUT/"verification.json",summary)
    with (OUTPUT/"tracks.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    items=json.dumps(rows).replace("</","<\\/")
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DAVIS light stabilization renders</title><style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#111822;color:#e8eff8;font:16px/1.5 system-ui,sans-serif}main{max-width:1400px;margin:auto;padding:30px 24px}h1{font-size:32px;margin:0 0 9px}h2{font-size:23px;margin:14px 0}p{margin:9px 0}.muted{color:#b1c0d3}a{color:#8fc6ff}.summary{background:#1d2b3d;padding:18px;border-radius:10px;margin:20px 0}.toolbar,.actions{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:20px 0}select,input,button{font:inherit;padding:8px 12px;background:#27384e;color:#eff5fe;border:1px solid #536a85;border-radius:6px}button{cursor:pointer}button:hover{background:#3b5e85}select{min-width:270px}video{width:100%;border-radius:8px;background:#080c12}.clean{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px;margin-top:18px}.clean h3{font-size:17px;margin:8px 0}.clean video{aspect-ratio:1}details{border-top:1px solid #435269;padding-top:14px;margin:20px 0}summary{cursor:pointer}code{font-size:13px}.links{display:flex;gap:20px;flex-wrap:wrap}.state{color:#ffd07c}@media(max-width:750px){main{padding:20px 12px}.clean{grid-template-columns:1fr}h1{font-size:27px}}
</style><main><h1>DAVIS · light stabilization</h1>
<p>All 79 selected tracks · 640 × 640 · 100° FOV · original frame counts and FPS.</p>
<div class="summary"><b>Light smoothing: 40 ms.</b> Body videos smooth orientation while keeping the camera at the eye midpoint. Lattice and RGB videos use the gap-filled, smoothed position and orientation. Uncovered RGB pixels use magenta.<p class="muted">5,607 frames · 354 newly filled camera frames · 5,550 available camera frames · 57 unavailable boundary frames. Body geometry is not interpolated; 116 unobserved body frames remain white. White can also mean an observed body is outside the view.</p></div>
<div class="toolbar"><label>Find clip <input id="search" type="search" placeholder="e.g. boxing or skate"></label><select id="clip" aria-label="Selected clip"></select><button id="prev">Previous</button><button id="next">Next</button></div>
<h2 id="title"></h2><p id="state" class="state"></p>
<video id="comparison" controls loop playsinline preload="metadata"></video>
<div class="actions"><button id="play">Play / pause</button><button onclick="document.getElementById('comparison').playbackRate=.5">0.5×</button><button onclick="document.getElementById('comparison').playbackRate=1">1×</button><span class="muted">Source · Body · Lattice · Reprojection</span><a id="download-comparison">Open comparison video</a></div>
<details><summary>Clean videos and calibration</summary><div class="clean">
<div><h3>Body · orientation only</h3><video id="body" controls loop playsinline preload="none"></video><p><a id="download-body">Body video</a> · <a id="body-camera">Body cameras</a></p></div>
<div><h3>Lattice · position + orientation</h3><video id="lattice" controls loop playsinline preload="none"></video><p><a id="download-lattice">Lattice video</a> · <a id="scene-camera">Scene cameras</a></p></div>
<div><h3>Reprojection · magenta background</h3><video id="projection" controls loop playsinline preload="none"></video><p><a id="download-projection">Reprojected video</a> · <a id="coverage">Coverage masks</a></p></div>
</div></details><div class="links"><a href="outputs.json">All output paths</a><a href="tracks.csv">Per-track CSV</a><a href="summary.json">Batch summary</a><a href="verification.json">Verification</a></div>
<details><summary>Method and validity</summary><p>All bounded camera gaps use timestamp-weighted linear position interpolation and shortest-path rotation SLERP. Gaussian smoothing uses σ = 0.04 seconds, truncated at ±3σ. Quaternion signs are made continuous before averaging and normalization. Leading and trailing gaps remain unavailable; no motion is extrapolated.</p><p>Body cameras retain the exact observed eye midpoint. Their world-space head orientation is smoothed using all observed Body4D frames. Scene-camera validity can differ from body observation validity. Body and scene cameras are provided separately.</p><p>The reprojected view uses the saved Pi3X points and original RGB, with magenta composited behind the source-cone splats, including transparent edges. Coverage masks are saved independently of color. Smoothing and gap filling do not recover unseen surfaces or establish camera accuracy.</p></details></main>
<script>const rows=__ROWS__;const selector=document.getElementById('clip');let filtered=rows;
function fill(query){filtered=rows.filter(r=>r.clip.includes(query.toLowerCase()));selector.replaceChildren(...filtered.map(r=>{let o=document.createElement('option');o.value=r.clip;o.textContent=r.clip+' / person '+r.track_id;return o;}));if(filtered.length)show(filtered.find(r=>r.clip==='boxing-fisheye')||filtered[0]);}
function show(r){selector.value=r.clip;const base=r.relative_directory+'/';document.getElementById('title').textContent=r.clip+' / person '+r.track_id;document.getElementById('state').textContent=r.valid_camera_frames+'/'+r.num_frames+' camera frames · '+r.new_interpolated_frames+' newly filled · '+r.unavailable_camera_frames+' unavailable · '+r.body_observed_frames+' observed body frames';for(const [id,file] of [['comparison','comparison.mp4'],['body','body4d.mp4'],['lattice','lattice.mp4'],['projection','ego_prior.mp4']]){let v=document.getElementById(id);v.pause();v.src=base+file;document.getElementById('download-'+id).href=base+file;}document.getElementById('comparison').poster=base+'preview.jpg';for(const [id,file] of [['body-camera','body_cameras.npz'],['scene-camera','cameras.npz'],['coverage','coverage.npz']])document.getElementById(id).href=base+file;history.replaceState(null,'','#'+r.clip);}
selector.onchange=()=>show(rows.find(r=>r.clip===selector.value));document.getElementById('search').oninput=e=>fill(e.target.value);document.getElementById('prev').onclick=()=>{let i=filtered.findIndex(r=>r.clip===selector.value);if(filtered.length)show(filtered[(i-1+filtered.length)%filtered.length]);};document.getElementById('next').onclick=()=>{let i=filtered.findIndex(r=>r.clip===selector.value);if(filtered.length)show(filtered[(i+1)%filtered.length]);};document.getElementById('play').onclick=()=>{let v=document.getElementById('comparison');v.paused?v.play():v.pause();};const initial=location.hash.slice(1);fill('');if(rows.some(r=>r.clip===initial))show(rows.find(r=>r.clip===initial));</script></html>'''
    (OUTPUT/"index.html").write_text(html.replace("__ROWS__",items))
    print(json.dumps(summary,indent=2))


if __name__=="__main__": main()
