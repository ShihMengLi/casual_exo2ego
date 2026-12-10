"""Owned subprocesses: bounded warm SAM3 lifetime and complete GPU cleanup."""
import atexit
import os
from pathlib import Path
import signal
import subprocess
import threading
import time


IDLE_SECONDS = 600


def guard_parent():
    """Linux worker exits with its entire process group if the UI server dies."""
    parent = int(os.environ['CASUAL_DEMO_PARENT_PID'])
    if os.getpgrp() != os.getpid():
        raise RuntimeError('Model worker must own its process group')
    def terminate(*_):
        os.killpg(os.getpid(), signal.SIGKILL)
    signal.signal(signal.SIGTERM, terminate)
    if os.getppid() != parent:
        terminate()
    # PR_SET_PDEATHSIG follows the creating *thread*. Gradio's request thread
    # may retire while its server is still alive, so follow the parent process.
    # Linux reparents us after that process exits, even if its PID is reused.
    def watch():
        while os.getppid() == parent:
            time.sleep(.5)
        terminate()
    threading.Thread(target=watch, daemon=True).start()


class Worker:
    """Reap even an idle worker immediately; cancel only this owned process group."""
    def __init__(self, command, folder, *, cwd, env):
        self.folder = Path(folder)
        self.log_path = self.folder / 'worker.log'
        self.log = self.log_path.open('w')
        self.done = threading.Event()
        self.cancelled = False
        try:
            self.process = subprocess.Popen(command, cwd=cwd,
                env=dict(env, CASUAL_DEMO_PARENT_PID=str(os.getpid())),
                stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT,
                start_new_session=True)
        except BaseException:
            self.log.close()
            raise
        self.reaper = threading.Thread(target=self._reap, daemon=True)
        self.reaper.start()

    def _reap(self):
        self.process.wait()
        self.log.close()
        self.done.set()

    def wait_ready(self, timeout=3600):
        deadline = time.monotonic() + timeout
        while not self.done.wait(.1):
            if (self.folder / 'sam-ready.json').is_file():
                return
            if time.monotonic() >= deadline:
                self.close()
                raise RuntimeError('Person detection timed out. Try a shorter clip.')
        raise RuntimeError('Person detection was interrupted. Detect people again.')

    def track(self):
        if self.done.is_set():
            return False
        try:
            self.process.stdin.write(b'track\n')
            self.process.stdin.flush()
            return True
        except (BrokenPipeError, ValueError):
            return False

    def wait(self, timeout=3600):
        if not self.done.wait(timeout):
            self.close()
            raise RuntimeError('Processing timed out. Try a shorter clip.')
        return self.process.returncode

    def close(self):
        if not self.done.is_set():
            self.cancelled = True
            if self.process.returncode is None:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if not self.done.wait(10):
                raise RuntimeError('The previous model worker is still shutting down. Retry shortly.')
        self.process.stdin.close()


class Workers:
    """One warm SAM3 slot; all running children remain cancellable by upload ID."""
    def __init__(self):
        self.lock = threading.RLock()
        self.active = {}
        self.warm = None
        self.owners = {}
        atexit.register(self.close)

    def close_warm(self):
        with self.lock:
            if self.warm is not None:
                self.stop(self.warm)

    def stop(self, token):
        with self.lock:
            worker = self.active.get(token)
            if worker is not None:
                worker.close()
                self.active.pop(token, None)
            if self.warm == token:
                self.warm = None

    def close(self):
        with self.lock:
            for token in list(self.active):
                self.stop(token)
