"""Exercise process lifetime, UI cancellation, and the tracking handoff."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sam_session import Worker, Workers
import test_backend as fixtures


FAKE_SESSION = '''
import json, os, sys, time
from pathlib import Path
import person_worker
from sam_session import guard_parent
guard_parent()
folder = Path(sys.argv[1])
resource = object()
def detect(folder):
    (folder / 'detected.json').write_text(json.dumps(dict(pid=os.getpid())))
    time.sleep(float(sys.argv[3]))
    return resource
def track(folder, resources):
    assert resources is resource
    (folder / 'tracking.json').write_text(json.dumps(dict(pid=os.getpid())))
person_worker.detect = detect
person_worker.track_upload = track
person_worker.session(folder, float(sys.argv[2]))
'''


class LifetimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)

    def worker(self, name='clip', idle=5, delay=0):
        folder = self.folder / name
        folder.mkdir()
        worker = Worker([sys.executable, '-B', '-c', FAKE_SESSION, str(folder), str(idle), str(delay)],
                        folder, cwd=folder, env=os.environ)
        self.addCleanup(worker.close)
        return worker

    def test_one_process_and_same_resource_for_detection_and_tracking(self):
        worker = self.worker()
        worker.wait_ready(timeout=5)
        pid = json.loads((worker.folder / 'detected.json').read_text())['pid']
        self.assertFalse(worker.done.is_set())
        self.assertTrue(worker.track())
        self.assertEqual(worker.wait(timeout=5), 0)
        self.assertEqual(json.loads((worker.folder / 'tracking.json').read_text())['pid'], pid)
        self.assertFalse(Path('/proc', str(pid)).exists())

    def test_idle_timeout_and_closed_command_pipe_exit_and_are_reaped(self):
        for mode in ('timeout', 'eof'):
            worker = self.worker(mode, idle=.8)
            worker.wait_ready(timeout=5)
            if mode == 'eof':
                worker.process.stdin.close()
            self.assertEqual(worker.wait(timeout=5), 0)
            self.assertFalse((worker.folder / 'tracking.json').exists())
            self.assertFalse(Path('/proc', str(worker.process.pid)).exists())

    def test_cancel_during_loading_and_repeated_sessions_leave_no_children(self):
        for i in range(3):
            worker = self.worker(str(i), delay=30)
            worker.close()
            self.assertTrue(worker.done.is_set())
            self.assertFalse(Path('/proc', str(worker.process.pid)).exists())

    def test_replacing_warm_slot_releases_previous_worker(self):
        pool = Workers()
        self.addCleanup(pool.close)
        for i in range(2):
            worker = self.worker(str(i))
            worker.wait_ready(timeout=5)
            pool.close_warm()
            self.assertEqual(pool.active, {})
            pool.active[str(i)] = worker
            pool.warm = str(i)
        pool.close()
        self.assertTrue(worker.done.is_set())

    def test_cancel_terminates_descendant_stage_process(self):
        folder = self.folder / 'descendant'
        folder.mkdir()
        script = '''
import sys, subprocess, time
from pathlib import Path
from sam_session import guard_parent
guard_parent()
child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])
Path(sys.argv[1],'child.pid').write_text(str(child.pid))
time.sleep(60)
'''
        worker = Worker([sys.executable, '-B', '-c', script, str(folder)], folder,
                        cwd=folder, env=os.environ)
        self.addCleanup(worker.close)
        deadline=time.monotonic()+5
        while not (folder/'child.pid').exists() and time.monotonic()<deadline:
            time.sleep(.05)
        pid=int((folder/'child.pid').read_text())
        worker.close()
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            try:
                if Path('/proc',str(pid),'stat').read_text().split()[2]=='Z':return
            except (FileNotFoundError, ProcessLookupError):return
            time.sleep(.05)
        self.fail('Descendant stage survived cancellation')

    def test_parent_death_terminates_warm_child(self):
        folder = self.folder / 'orphan'
        folder.mkdir()
        parent = '''
import os, sys
from pathlib import Path
from sam_session import Worker
worker=Worker([sys.executable,'-B','-c',sys.argv[2],sys.argv[1],'60','0'],
              Path(sys.argv[1]),cwd=sys.argv[1],env=os.environ)
worker.wait_ready(5)
os._exit(0)
'''
        subprocess.run([sys.executable, '-B', '-c', parent, str(folder), FAKE_SESSION], check=True, timeout=10)
        pid = json.loads((folder / 'sam-ready.json').read_text())['pid']
        deadline = time.monotonic()+5
        while time.monotonic() < deadline:
            try:
                # An orphan can briefly await init's waitpid; it holds no CUDA context.
                if Path('/proc', str(pid), 'stat').read_text().split()[2] == 'Z':
                    return
            except (FileNotFoundError, ProcessLookupError):
                return
            time.sleep(.05)
        self.fail('SAM3 worker survived its parent')

    def test_gradio_request_thread_can_exit_while_server_stays_alive(self):
        workers=[]
        def request():
            worker=self.worker('request-thread')
            workers.append(worker)
            worker.wait_ready(5)
        thread=threading.Thread(target=request)
        thread.start()
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        worker=workers[0]
        self.assertFalse(worker.done.wait(.5), 'Request thread exit killed the server-owned worker')
        self.assertTrue(worker.track())
        self.assertEqual(worker.wait(5),0)


class BackendLifetimeTests(unittest.TestCase):
    setUp = fixtures.DemoTests.setUp
    upload = fixtures.DemoTests.upload

    def test_clear_owner_cancels_detection_before_ui_receives_token(self):
        _, source = self.upload()
        def pending(folder):
            self.assertEqual(self.backend.workers.owners['browser'], folder.name)
            self.backend.discard_owner('browser')
            self.assertTrue((folder / '.discard').exists())
        with patch.object(self.backend, '_detect_worker', side_effect=pending):
            with self.assertRaisesRegex(ValueError, 'cleared'):
                self.backend.detect_people(source, owner='browser')
        self.assertNotIn('browser', self.backend.workers.owners)

    def test_saved_masks_skip_tracking_and_expired_session_reloads_once(self):
        token, source = self.upload()
        folder = self.backend.upload_path(token)
        with patch.object(self.backend, '_run_worker') as run:
            self.backend._track_upload(folder)
            run.assert_not_called()
            (folder / 'tracking.json').unlink()
            self.backend._track_upload(folder)
            run.assert_called_once_with('track', folder)


class TrackingCacheTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from casual_exo2ego import tracking
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.video = self.folder / 'clip.mp4'
        self.video.write_bytes(b'video')
        self.args = SimpleNamespace(input_long_side=1920, person_score=.5, min_person_area=100, max_people=3)
        self.source = dict(height=64, width=80, frames=22, num_frames=22, fps=30.)
        self.selection = dict(track_ids=[1, 2], seed_frame=0, tracking_image_hw=[64, 80],
                              people=[dict(track_id=i, seed_box_xyxy=[0, 0, 30, 60]) for i in (1, 2)])
        self.masks = np.zeros((2, 22, 64, 80), dtype=np.uint8)
        self.masks[:, :, :10, :10] = 1
        self.save = lambda: tracking.save(self.folder, self.video, self.source, self.args, self.masks, self.selection)
        self.load = lambda: tracking.load(self.folder, self.video, self.source, self.args)
        self.save()

    def test_roundtrip_preserves_all_person_masks_and_selection(self):
        import numpy as np
        masks, selection = self.load()
        np.testing.assert_array_equal(masks, self.masks)
        self.assertEqual(selection, self.selection)

    def test_changed_video_settings_code_or_masks_are_rejected(self):
        self.video.write_bytes(b'other video')
        with self.assertRaises(ValueError):self.load()
        self.video.write_bytes(b'video')
        self.args.person_score=.9
        with self.assertRaises(ValueError):self.load()
        self.args.person_score=.5
        with patch('casual_exo2ego.tracking.implementation', return_value='changed'):
            with self.assertRaises(ValueError):self.load()
        (self.folder / 'tracking.npz').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):self.load()

    def test_invalid_mask_shape_values_and_person_order_are_rejected(self):
        original = self.masks.copy()
        for masks in (original[:, :-1], original.astype('float32'), original+2):
            self.masks=masks
            self.save()
            with self.assertRaises(ValueError):self.load()
        self.masks=original
        self.selection['people'].reverse()
        self.save()
        with self.assertRaises(ValueError):self.load()


if __name__ == '__main__':
    unittest.main()
