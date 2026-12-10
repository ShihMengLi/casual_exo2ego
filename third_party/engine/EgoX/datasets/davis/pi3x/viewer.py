"""Browser viewer for saved DAVIS Pi3X point clouds and camera trajectories."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import signal
import socket
import sys
import threading
import time
import traceback

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from PIL import Image
import viser
import viser.transforms as vtf

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from EgoX.datasets.davis.pi3x.viewer_data import ClipData, discover_clips, load_ego_cameras

HERE = Path(__file__).resolve().parent
MODES = ("Current frame", "Accumulated so far", "Whole sequence")


class ViewerSession:
    """Each browser connection owns its controls, scene, and a single loaded clip."""
    def __init__(self, client, clips, args):
        self.client, self.clips, self.args = client, clips, args
        self.stop = threading.Event()
        self.actions = queue.SimpleQueue()
        self.data = None
        self.nodes = []
        self.frustums = []
        self.cloud = None
        self.last_cloud = None
        self.last_frame = None
        self.failed_clip = None
        self.following = False
        self.ego = None
        self.last_ego = None
        self.ego_pov = False
        self.last_tick = time.monotonic()
        gui = client.gui
        gui.configure_theme(dark_mode=True, brand_color=(73, 180, 180), show_share_button=False)
        gui.main_panel.dock_right()
        gui.add_markdown("# DAVIS · Pi3X\nExplore the scene through time and space.")
        self.clip = gui.add_dropdown("Video", tuple(clips), initial_value=args.clip)
        self.status = gui.add_markdown(f"Loading **{args.clip}**…")
        with gui.add_folder("Playback"):
            self.frame = gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
            self.playing = gui.add_checkbox("Play", False)
            self.step = gui.add_button_group("Step", ("Previous", "Next"))
            self.rate = gui.add_slider("Playback FPS", min=1, max=30, step=1, initial_value=10)
            self.loop = gui.add_checkbox("Loop", True)
            self.time_label = gui.add_markdown("Frame —")
        with gui.add_folder("Point cloud"):
            self.mode = gui.add_dropdown("Display", MODES, initial_value=MODES[0])
            self.confidence = gui.add_slider("Confidence", min=0, max=1, step=.01, initial_value=.1)
            self.far = gui.add_slider("Keep depth percentile", min=50, max=100, step=1, initial_value=98)
            self.edges = gui.add_checkbox("Hide depth edges", True)
            self.frame_budget = gui.add_slider("Frame point limit", min=2000, max=100000, step=1000, initial_value=20000)
            self.scene_budget = gui.add_slider("Sequence point limit", min=50000, max=1000000, step=50000, initial_value=300000)
            self.point_size = gui.add_slider("Point size", min=.5, max=5, step=.25, initial_value=3.)
        with gui.add_folder("Viewpoint & cameras"):
            self.view_buttons = gui.add_button_group("View", ("Overview", "Frame camera"))
            self.follow = gui.add_checkbox("Follow frame camera", False)
            self.show_cameras = gui.add_checkbox("Show camera poses", True)
            self.show_path = gui.add_checkbox("Show camera path", True)
            self.camera_image = gui.add_checkbox("Image on current camera", False)
            self.camera_size = gui.add_slider("Camera size", min=.25, max=4, step=.25, initial_value=1)
        with gui.add_folder("Source frame"):
            self.preview = gui.add_image(np.zeros((180, 320, 3), np.uint8), label="RGB", format="jpeg")
        with gui.add_folder("Eye camera"):
            self.ego_track = gui.add_dropdown("Person", ("None",), initial_value="None")
            self.ego_show = gui.add_checkbox("Show eye camera and path", True)
            self.ego_follow = gui.add_checkbox("Follow eye camera", False)
            self.ego_jump = gui.add_button("Go to eye camera")
            self.ego_fov = gui.add_slider("Eye camera horizontal FOV", min=40, max=140, step=5, initial_value=90)
            self.ego_status = gui.add_markdown("No eye-camera result loaded.")
        with gui.add_folder("Help", expand_by_default=False):
            gui.add_markdown(
                "**Orbit:** drag · **Pan:** right-drag · **Zoom:** scroll.\n\n"
                "Click a camera to select its frame and viewpoint. Turn on **Follow frame camera** to ride along during playback. "
                "Turn it off to explore freely.\n\n"
                "Accumulated clouds include earlier positions of moving people. "
                "Point limits and filters affect the display only.\n\n"
                "Pi3X estimates scale; each video has its own world frame. "
                "Each browser tab has independent controls.")

        @self.step.on_click
        def _(event):
            self.actions.put(("step", -1 if self.step.value == "Previous" else 1))

        @self.view_buttons.on_click
        def _(event):
            self.actions.put(("view", self.view_buttons.value))

        @self.ego_jump.on_click
        def _(event):
            self.actions.put(("eye", None))

        @self.ego_follow.on_update
        def _(event):
            if self.ego_follow.value:
                self.follow.value = False

        @self.follow.on_update
        def _(event):
            if self.follow.value:
                self.ego_follow.value = False

        self.thread = threading.Thread(target=self.run, name=f"viewer-{client.client_id}", daemon=True)
        self.thread.start()

    def camera_view(self, frame):
        self.ego_pov = False
        self.last_ego = None
        data, camera = self.data, self.client.camera
        pose = data.c2w[frame]
        rotation = pose[:3, :3]
        with self.client.atomic():
            camera.up_direction = -rotation[:, 1]
            camera.position = pose[:3, 3]
            camera.wxyz = vtf.SO3.from_matrix(rotation).wxyz
            camera.look_at = pose[:3, 3] + rotation[:, 2] * data.scale
            camera.fov = float(2 * np.arctan2(data.h / 2, data.K[frame, 1, 1]))
            camera.near = max(data.scale * .0001, .00001)
            camera.far = max(float(data.depth_percentiles[99]) * 5, data.scale * 20)

    def overview_view(self):
        self.ego_pov = False
        self.last_ego = None
        data, camera = self.data, self.client.camera
        pose = data.c2w[0]
        right, down, forward = pose[:3, 0], pose[:3, 1], pose[:3, 2]
        origin = pose[:3, 3]
        with self.client.atomic():
            camera.up_direction = -down
            camera.position = origin + (right * .35 - down * .2 - forward * .45) * data.scale
            camera.look_at = origin + forward * data.scale
            camera.fov = np.deg2rad(65)
            camera.near = max(data.scale * .0001, .00001)
            camera.far = max(float(data.depth_percentiles[99]) * 5, data.scale * 20)

    def ego_index(self):
        if self.ego is None or self.ego_track.value == "None":
            return None
        return list(self.ego["track_ids"]).index(int(self.ego_track.value.split()[-1]))

    def ego_view(self, frame):
        index = self.ego_index()
        if index is None or not self.ego["valid"][index,frame]:
            return
        self.ego_pov = True
        # Hide the observer's own camera gizmos when looking through it.
        self.ego_frustum.visible = self.ego_path.visible = self.ego_eyes.visible = False
        pose, camera = self.ego["ego_c2w"][index,frame], self.client.camera
        R = pose[:3,:3]
        with self.client.atomic():
            camera.up_direction = -R[:,1]
            camera.position = pose[:3,3]
            camera.wxyz = vtf.SO3.from_matrix(R).wxyz
            camera.look_at = pose[:3,3]+R[:,2]*self.data.scale
            # Viser FOV is vertical; preserve the selected horizontal FOV.
            camera.fov = float(2*np.arctan(np.tan(np.deg2rad(self.ego_fov.value)/2)/camera.aspect))
            camera.near = .12*float(self.ego["scale"][index])
            camera.far = max(float(self.data.depth_percentiles[99])*5,self.data.scale*20)

    def update_ego(self, frame):
        index = self.ego_index()
        if (self.ego_pov and not self.ego_follow.value and index is not None
                and self.ego["valid"][index,frame]
                and np.linalg.norm(self.client.camera.position-self.ego["ego_c2w"][index,frame,:3,3])
                    > .3*self.ego["scale"][index]):
            self.ego_pov = False
        key = (frame,index,self.ego_show.value,self.ego_follow.value,self.ego_fov.value,self.ego_pov)
        if key == self.last_ego:
            return
        self.last_ego = key
        valid = index is not None and self.ego["valid"][index,frame]
        show = self.ego_show.value and not self.ego_pov
        self.ego_frustum.visible = bool(valid and show)
        self.ego_path.visible = bool(index is not None and show)
        self.ego_eyes.visible = bool(valid and show and self.ego["reliable"][index,frame])
        if index is None:
            self.ego_status.content = "No eye-camera result for this video."
            return
        poses = self.ego["ego_c2w"][index]
        pairs = self.ego["valid"][index,:-1]&self.ego["valid"][index,1:]
        self.ego_path.points = np.stack((poses[:-1,:3,3],poses[1:,:3,3]),axis=1)[pairs]
        if not valid:
            self.ego_status.content = "Eye camera unavailable: insufficient reliable head geometry."
            return
        pose = poses[frame]
        self.ego_frustum.position = pose[:3,3]
        self.ego_frustum.wxyz = vtf.SO3.from_matrix(pose[:3,:3]).wxyz
        self.ego_frustum.fov = float(np.deg2rad(self.ego_fov.value))
        self.ego_frustum.scale = .12*float(self.ego["scale"][index])
        if self.ego["reliable"][index,frame]:
            self.ego_eyes.points = self.ego["eye_centers_world"][index,frame].astype(np.float32)
            status = "Measured alignment"
        else:
            status = "Interpolated across a short gap"
        self.ego_status.content = f"{status}. Camera follows the head, including tilt."
        if self.ego_follow.value:
            self.ego_view(frame)

    def load(self, name):
        self.playing.value = False
        self.status.content = f"Loading **{name}**…"
        new = ClipData(self.clips[name], self.args.input_root)
        if self.stop.is_set() or self.clip.value != name:
            new.close()
            return
        for node in reversed(self.nodes):
            node.remove()
        self.nodes.clear()
        self.frustums.clear()
        if self.data:
            self.data.close()
        self.data = new
        self.ego = load_ego_cameras(self.args.ego_root,name,new.c2w,new.frame_indices)
        options = tuple(f"Track {tid}" for i,tid in enumerate(self.ego["track_ids"])
                        if self.ego["valid"][i].any()) if self.ego is not None else ()
        self.ego_track.options = options or ("None",)
        self.ego_track.value = self.ego_track.options[0]
        self.ego_follow.value = False
        self.last_ego = None
        self.failed_clip = None
        self.follow.value = False
        self.frame.max = max(new.n - 1, 1)
        self.frame.value = 0
        scene = self.client.scene
        scene.set_up_direction(-new.c2w[0, :3, 1])
        self.cloud = scene.add_point_cloud("/cloud", points=np.zeros((1, 3), np.float32),
                                           colors=np.zeros((1, 3), np.uint8), point_size=new.scale * .0015,
                                           point_shape="circle", precision="float32")
        self.nodes.append(self.cloud)
        centers = new.c2w[:, :3, 3]
        segments = np.stack((centers[:-1], centers[1:]), axis=1)
        self.path = scene.add_line_segments("/camera_path", points=segments, colors=(70, 190, 205),
                                             thickness=2, thickness_units="screen")
        self.nodes.append(self.path)
        for index, pose in enumerate(new.c2w):
            camera = scene.add_camera_frustum(
                f"/cameras/{index}", fov=float(2 * np.arctan2(new.h / 2, new.K[index, 1, 1])),
                aspect=new.w / new.h, scale=new.scale * .025,
                color=(70, 150, 170), wxyz=vtf.SO3.from_matrix(pose[:3, :3]).wxyz,
                position=pose[:3, 3], thickness=.7, thickness_units="screen")

            @camera.on_click
            def _(event, selected=index, clip_name=name):
                self.actions.put(("camera", (clip_name, selected)))

            self.frustums.append(camera)
            self.nodes.append(camera)
        self.current_camera = scene.add_camera_frustum(
            "/current_camera", fov=float(2 * np.arctan2(new.h / 2, new.K[0, 1, 1])),
            aspect=new.w / new.h, scale=new.scale * .045, color=(255, 196, 85),
            thickness=2, thickness_units="screen")
        self.nodes.append(self.current_camera)
        self.ego_frustum = scene.add_camera_frustum("/eye_camera",fov=np.pi/2,aspect=1.,
            scale=.1,color=(240,100,220),visible=False)
        self.ego_path = scene.add_line_segments("/eye_path",points=np.zeros((0,2,3),np.float32),
            colors=(240,100,220),thickness=2,thickness_units="screen",visible=False)
        self.ego_eyes = scene.add_point_cloud("/eye_centers",points=np.zeros((2,3),np.float32),
            colors=np.array([[255,100,80],[80,230,255]],np.uint8),point_size=new.scale*.002,visible=False)
        self.nodes.extend((self.ego_frustum,self.ego_path,self.ego_eyes))

        @self.current_camera.on_click
        def _(event):
            self.actions.put(("camera", (name, int(self.frame.value))))

        self.last_cloud, self.last_frame = None, None
        self.last_camera_settings = None
        self.overview_view()
        self.status.content = f"**{name}** · {new.n} frames · {new.w} × {new.h} · {new.fps:g} fps"
        print(f"Client {self.client.client_id}: loaded {name} ({new.n} frames)", flush=True)

    def update(self):
        data = self.data
        frame = min(int(self.frame.value), data.n - 1)
        self.frame_budget.disabled = self.mode.value != MODES[0]
        self.scene_budget.disabled = self.mode.value == MODES[0]
        filters = (float(self.confidence.value), int(self.far.value), self.edges.value)
        budget = int(self.frame_budget.value if self.mode.value == MODES[0] else self.scene_budget.value)
        key = (self.mode.value, frame if self.mode.value != MODES[2] else None, budget, *filters)
        if key != self.last_cloud:
            if self.mode.value == MODES[0]:
                points, colors = data.frame_cloud(frame, budget, *filters)
            else:
                points, colors = data.overview_cloud(budget, *filters,
                    through=frame if self.mode.value == MODES[1] else None)
            with self.client.atomic():
                self.cloud.points = points
                self.cloud.colors = colors
            self.point_count = len(points)
            self.last_cloud = key
        self.cloud.point_size = data.scale * .001 * self.point_size.value
        camera_settings = (frame, self.camera_image.value, self.camera_size.value,
                           self.show_cameras.value, self.show_path.value)
        if camera_settings != self.last_camera_settings:
            pose = data.c2w[frame]
            small_rgb = np.asarray(Image.fromarray(data.rgb[frame]).resize(
                (320, max(1, round(data.h * 320 / data.w))), Image.Resampling.BILINEAR))
            with self.client.atomic():
                self.path.visible = self.show_path.value
                for index, camera in enumerate(self.frustums):
                    camera.visible = self.show_cameras.value and index != frame
                    camera.scale = data.scale * .025 * self.camera_size.value
                self.current_camera.visible = self.show_cameras.value
                self.current_camera.position = pose[:3, 3]
                self.current_camera.wxyz = vtf.SO3.from_matrix(pose[:3, :3]).wxyz
                self.current_camera.fov = float(2 * np.arctan2(data.h / 2, data.K[frame, 1, 1]))
                self.current_camera.scale = data.scale * .045 * self.camera_size.value
                self.current_camera.image = small_rgb if self.camera_image.value else None
                if frame != self.last_frame:
                    self.preview.image = small_rgb
            self.last_camera_settings = camera_settings
        if self.follow.value and (frame != self.last_frame or not self.following):
            self.camera_view(frame)
        self.following = self.follow.value
        self.update_ego(frame)
        self.last_frame = frame
        self.time_label.content = (f"**Frame {frame} / {data.n - 1}** · {data.timestamps[frame]:.2f} s\n\n"
                                   f"{self.point_count:,} displayed points · {self.mode.value}")

    def run(self):
        try:
            while not self.stop.wait(.015):
                try:
                    wanted = self.clip.value
                    if (self.data is None or self.data.name != wanted) and wanted != self.failed_clip:
                        self.load(wanted)
                    if self.data is None or self.data.name != self.clip.value or wanted == self.failed_clip:
                        continue
                    while not self.actions.empty():
                        action, value = self.actions.get_nowait()
                        if action == "step":
                            self.playing.value = False
                            self.frame.value = (int(self.frame.value) + value) % self.data.n
                        elif action == "camera":
                            name, index = value
                            if name == self.data.name:
                                self.playing.value = False
                                self.ego_follow.value = False
                                self.frame.value = index
                                self.camera_view(index)
                        elif action == "view":
                            self.follow.value = False
                            self.ego_follow.value = False
                            self.overview_view() if value == "Overview" else self.camera_view(int(self.frame.value))
                        elif action == "eye":
                            self.follow.value = False
                            self.ego_view(int(self.frame.value))
                    tick = time.monotonic()
                    if self.playing.value and tick - self.last_tick >= 1 / self.rate.value:
                        frame = int(self.frame.value) + 1
                        if frame >= self.data.n and not self.loop.value:
                            self.playing.value = False
                        else:
                            self.frame.value = frame % self.data.n
                        self.last_tick = tick
                    if not self.playing.value:
                        self.last_tick = tick
                    self.update()
                except Exception as exc:
                    traceback.print_exc()
                    self.playing.value = False
                    self.failed_clip = self.clip.value
                    self.status.content = f"Could not display **{self.clip.value}**: {exc}\n\nSelect another video to continue."
                    self.stop.wait(.5)
        finally:
            if self.data:
                self.data.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=HERE / "results")
    parser.add_argument("--input-root", type=Path, help="Override source video directory if the dataset moved")
    parser.add_argument("--ego-root", type=Path, default=HERE.parent / "ego_camera/results")
    parser.add_argument("--clip", default="boxing")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    clips = discover_clips(args.results_root)
    if args.clip not in clips:
        parser.error(f"Unknown clip {args.clip!r}; available: {', '.join(clips)}")
    # Viser otherwise silently selects another port when the requested port is busy.
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind((args.host, args.port))
    server = viser.ViserServer(host=args.host, port=args.port, label="DAVIS · Pi3X", verbose=False)
    sessions = {}

    @server.on_client_connect
    def _(client):
        sessions[client.client_id] = ViewerSession(client, clips, args)

    @server.on_client_disconnect
    def _(client):
        session = sessions.pop(client.client_id, None)
        if session:
            session.stop.set()

    finished = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: finished.set())
    print(json.dumps(dict(url=f"http://{args.host}:{args.port}", clips=len(clips), default_clip=args.clip,
                          pid=os.getpid(), results_root=str(args.results_root))), flush=True)
    try:
        while not finished.wait(1):
            pass
    finally:
        remaining = list(sessions.values())
        for session in remaining:
            session.stop.set()
        for session in remaining:
            session.thread.join(timeout=10)
        server.stop()


if __name__ == "__main__":
    main()
