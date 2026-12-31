"""Auto-update while FSD is open.

start.bat already installs the newest version from GitHub on every start. This part
looks for new versions every couple of minutes while the app is running. It only
downloads (git fetch); no file changes under the running app. Once FSD has been off
for a minute (or right away with F5) it asks the app to close with exit code 10, and start.bat installs the
update and opens the app again.

Your settings, learned values and recordings are in data/, which git never touches.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESTART_CODE = 10          # start.bat: "install the update and start again"


class Updater:
    def __init__(self, say, is_idle, request_restart, root=ROOT, interval: float = 120.0, idle_s: float = 60.0):
        self.say, self.is_idle, self.request_restart = say, is_idle, request_restart
        self.root = Path(root)
        self.interval, self.idle_s = interval, idle_s
        self.pending = ""                      # full sha of the version waiting to be installed
        self.now = False                       # F5: install as soon as FSD is off
        self.running = False
        self._said = ""
        self._idle_since: float | None = None
        self._tried_file = self.root / "data" / "update_tried"
        self._stop = threading.Event()

    # ------------------------------------------------------------------ git
    def _git(self, *args: str, timeout: float = 60.0) -> str | None:
        """Output of a git command, or None if it failed. Never opens a window or a sign-in prompt."""
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
        try:
            r = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, timeout=timeout, env=env,
                               stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.decode("utf-8", "replace").strip() if r.returncode == 0 else None

    def _tried(self) -> str:
        try:
            return self._tried_file.read_text().strip()
        except OSError:
            return ""

    # ------------------------------------------------------------------ steps
    def check(self) -> bool:
        """Look for a new version on GitHub. Downloads it, installs nothing."""
        if not (self.root / ".git").exists() or self._git("fetch", "-q", "origin", "main") is None:
            return False
        head, new = self._git("rev-parse", "HEAD"), self._git("rev-parse", "FETCH_HEAD")
        if not head or not new:
            return False
        self.pending = new if new != head else ""
        if self.pending and self.pending != self._said:
            self._said = self.pending
            what = self._git("log", "-1", "--format=%s", new) or ""
            how = "Start FSD again to install it." if self._tried() == new else \
                "Installs by itself once FSD has been off for a minute."
            self.say(f"Update ready: {what}. {how}")
        return bool(self.pending)

    def tick(self, now: float) -> bool:
        """Restart into the new version, but only after FSD has sat unused for a while."""
        if not self.pending or not self.is_idle():
            self._idle_since = None
            return False
        if self._idle_since is None:
            self._idle_since = now
        if not self.now and (now - self._idle_since < self.idle_s or self._tried() == self.pending):
            return False
        self.now = False
        try:                                   # one try per version, so a failed install can't loop
            self._tried_file.parent.mkdir(parents=True, exist_ok=True)
            self._tried_file.write_text(self.pending)
        except OSError:
            return False
        self.say("Installing the update - FSD will be back in a moment.")
        self.request_restart()
        return True

    def update_now(self) -> None:
        """F5: check GitHub right now and install without the one-minute wait."""
        if not self.running:
            self.say("Updates only work when FSD is started from its desktop icon or start.bat.")
            return
        self.say("Checking GitHub for updates...")
        ok = self._git("fetch", "-q", "origin", "main") is not None
        if not ok:
            self.say("Couldn't reach GitHub. Check your internet and try again.")
        elif not self.check():
            self.say("You're on the newest version.")
        else:
            self.now = True
            if not self.is_idle():
                self.say("It installs as soon as FSD is off.")

    def announce(self) -> None:
        """After an update: say which version is running now."""
        head = self._git("rev-parse", "HEAD")
        if head and head == self._tried():
            self.say(f"Updated: {self._git('log', '-1', '--format=%s') or head[:7]}")
            try:
                self._tried_file.unlink()      # say it once, not on every start
            except OSError:
                pass

    # ------------------------------------------------------------------ thread
    def start(self) -> None:
        self.running = True
        threading.Thread(target=self._loop, name="updater", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        self.announce()
        next_check = time.monotonic() + 30.0   # start.bat has only just checked
        while not self._stop.wait(1.0):
            now = time.monotonic()
            if now >= next_check:
                self.check()
                next_check = time.monotonic() + self.interval
            if self.tick(time.monotonic()):
                return
