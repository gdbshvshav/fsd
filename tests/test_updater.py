"""Auto-update: finds new versions with real (local) git repos, never touches the running
app's files, waits until FSD has been idle, and never gets stuck in a restart loop."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fsd.updater import Updater

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")

PROJECT = Path(__file__).resolve().parent.parent
IDLE_S = 60.0


def git(cwd, *args):
    r = subprocess.run(["git", *args], cwd=str(cwd), stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    assert r.returncode == 0, f"git {args}: {r.stderr.decode('utf-8', 'replace')}"
    return r.stdout.decode("utf-8", "replace").strip()


def files_in(root):
    """Every file outside .git, with its content."""
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*") if p.is_file() and ".git" not in p.relative_to(root).parts}


@pytest.fixture(autouse=True)
def clean_git_env(tmp_path, monkeypatch):
    """Ignore this computer's git settings, and need none of them."""
    for name in [n for n in os.environ if n.startswith("GIT_")]:
        monkeypatch.delenv(name)
    config = tmp_path / "empty_gitconfig"
    config.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "test@example.invalid")


class Repos:
    """origin.git (stands in for GitHub), a pusher clone, and the installed app's clone."""

    def __init__(self, base):
        self.origin, self.pusher, self.app = base / "origin.git", base / "pusher", base / "my app"
        git(base, "init", "-q", "--bare", str(self.origin))
        git(self.origin, "symbolic-ref", "HEAD", "refs/heads/main")
        git(base, "init", "-q", str(self.pusher))
        git(self.pusher, "symbolic-ref", "HEAD", "refs/heads/main")
        git(self.pusher, "remote", "add", "origin", str(self.origin))
        (self.pusher / ".gitignore").write_text("data/\n")
        self.first = self.push("first version")
        git(base, "clone", "-q", str(self.origin), str(self.app))

    def push(self, subject):
        """Commit a change to app.txt, push it, and return its full sha."""
        (self.pusher / "app.txt").write_text(subject + "\n", encoding="utf-8")
        git(self.pusher, "add", "-A")
        git(self.pusher, "commit", "-q", "-m", subject)
        git(self.pusher, "push", "-q", "origin", "main")
        return git(self.pusher, "rev-parse", "HEAD")

    def install(self):
        """What start.bat does between two runs of the app."""
        git(self.app, "fetch", "-q", "origin", "main")
        git(self.app, "reset", "-q", "--hard", "FETCH_HEAD")


class Harness:
    """An Updater with its callbacks recorded."""

    def __init__(self, root):
        self.said, self.restarts, self.idle = [], 0, True
        self.updater = Updater(self.said.append, lambda: self.idle, self._restart, root=root, idle_s=IDLE_S)

    def _restart(self):
        self.restarts += 1

    def idle_out(self, start=1000.0):
        """Sit idle for the full time; True if that led to a restart."""
        early = self.updater.tick(start)
        return self.updater.tick(start + IDLE_S) or early


@pytest.fixture
def repos(tmp_path):
    return Repos(tmp_path)


@pytest.fixture
def h(repos):
    return Harness(repos.app)


def tried(root):
    return (root / "data" / "update_tried").read_text().strip()


# ---------------------------------------------------------------- check()
def test_up_to_date(h):
    assert h.updater.check() is False
    assert h.updater.pending == ""
    assert h.said == []
    assert h.idle_out() is False and h.restarts == 0


def test_new_commit_detected(repos, h):
    new = repos.push("better lane keeping")
    assert h.updater.check() is True
    assert h.updater.pending == new
    assert len(h.said) == 1 and "better lane keeping" in h.said[0]


def test_pending_clears_once_installed(repos, h):
    repos.push("second")
    assert h.updater.check() is True
    repos.install()
    assert h.updater.check() is False
    assert h.updater.pending == ""


def test_check_leaves_head_and_files_alone(repos, h):
    (repos.app / "app.txt").write_text("edited by the user\n")
    (repos.app / "notes.txt").write_text("untracked\n")
    before = files_in(repos.app), git(repos.app, "status", "--porcelain")
    repos.push("second")
    assert h.updater.check() is True
    assert (files_in(repos.app), git(repos.app, "status", "--porcelain")) == before
    assert git(repos.app, "rev-parse", "HEAD") == repos.first
    assert git(repos.app, "symbolic-ref", "HEAD") == "refs/heads/main"


def test_says_each_new_version_once(repos, h):
    repos.push("second")
    for _ in range(3):
        assert h.updater.check() is True
    assert len(h.said) == 1
    repos.push("third")
    for _ in range(3):
        assert h.updater.check() is True
    assert len(h.said) == 2 and "third" in h.said[1]


def test_offline_then_back_online(repos, h):
    new = repos.push("second")
    away = repos.origin.with_name("unreachable.git")
    repos.origin.rename(away)
    assert h.updater.check() is False
    assert h.updater.pending == "" and h.said == []
    assert h.idle_out() is False and h.restarts == 0
    away.rename(repos.origin)
    assert h.updater.check() is True
    assert h.updater.pending == new


@pytest.mark.parametrize("exists", [True, False], ids=["plain folder", "missing folder"])
def test_not_a_repo(tmp_path, exists):
    root = tmp_path / "unzipped"
    if exists:
        root.mkdir()
    h = Harness(root)
    assert h.updater.check() is False
    h.updater.announce()
    assert h.updater.pending == "" and h.said == []


def test_git_not_installed(repos, h, tmp_path, monkeypatch):
    repos.push("second")
    empty = tmp_path / "empty_path"
    empty.mkdir()
    with monkeypatch.context() as m:
        # A stand-in for "git isn't found" that also holds on Windows, where the search goes beyond PATH.
        def no_git(*_args, **_kwargs):
            raise FileNotFoundError("git")
        m.setenv("PATH", str(empty))
        m.setattr(subprocess, "run", no_git)
        m.setattr(subprocess, "Popen", no_git)
        assert h.updater.check() is False
        h.updater.announce()
    assert h.updater.pending == "" and h.said == []


# ---------------------------------------------------------------- tick()
def test_restarts_only_after_the_full_idle_time(repos, h):
    new = repos.push("second")
    h.updater.check()
    assert h.updater.tick(1000.0) is False
    assert h.updater.tick(1000.0 + IDLE_S - 0.1) is False
    assert h.restarts == 0 and not (repos.app / "data" / "update_tried").exists()
    assert h.updater.tick(1000.0 + IDLE_S) is True
    assert h.restarts == 1
    assert tried(repos.app) == new


def test_sha_is_on_disk_before_the_restart_is_requested(repos):
    new = repos.push("second")
    seen = []
    u = Updater(lambda _: None, lambda: True, lambda: seen.append(tried(repos.app)), root=repos.app, idle_s=IDLE_S)
    u.check()
    u.tick(0.0)
    assert u.tick(IDLE_S) is True
    assert seen == [new]


def test_driving_resets_the_idle_timer(repos, h):
    repos.push("second")
    h.updater.check()
    assert h.updater.tick(0.0) is False
    assert h.updater.tick(50.0) is False
    h.idle = False
    assert h.updater.tick(55.0) is False
    h.idle = True
    assert h.updater.tick(56.0) is False              # the minute starts over here
    assert h.updater.tick(56.0 + IDLE_S - 0.1) is False
    assert h.restarts == 0
    assert h.updater.tick(56.0 + IDLE_S) is True
    assert h.restarts == 1


def test_never_restarts_while_driving(repos, h):
    repos.push("second")
    h.updater.check()
    h.idle = False
    assert not any(h.updater.tick(t * IDLE_S) for t in range(10))
    assert h.restarts == 0


def test_no_second_restart_for_the_same_version(repos, h):
    repos.push("second")
    h.updater.check()
    assert h.idle_out() is True
    assert h.updater.check() is True                  # still not installed
    assert h.idle_out(5000.0) is False
    assert h.restarts == 1


def test_failed_install_does_not_loop_after_reopening(repos, h):
    repos.push("second")
    h.updater.check()
    assert h.idle_out() is True
    reopened = Harness(repos.app)                     # the app came back, HEAD never moved
    reopened.updater.announce()
    assert not any("Updated" in s for s in reopened.said)
    assert reopened.updater.check() is True
    assert reopened.idle_out() is False and reopened.idle_out(5000.0) is False
    assert reopened.restarts == 0


@pytest.mark.parametrize("reopen", [False, True], ids=["same run", "after reopening"])
def test_newer_version_after_a_failed_one_does_restart(repos, h, reopen):
    repos.push("second")
    h.updater.check()
    assert h.idle_out() is True
    newer = repos.push("third")
    if reopen:
        h = Harness(repos.app)
    before = h.restarts
    assert h.updater.check() is True
    assert h.idle_out(5000.0) is True
    assert h.restarts == before + 1
    assert tried(repos.app) == newer


# ---------------------------------------------------------------- announce()
def test_announces_the_installed_update(repos, h):
    repos.push("smoother stops")
    h.updater.check()
    assert h.idle_out() is True
    repos.install()
    reopened = Harness(repos.app)
    reopened.updater.announce()
    assert len(reopened.said) == 1
    assert "Updated" in reopened.said[0] and "smoother stops" in reopened.said[0]
    assert reopened.updater.check() is False


def test_nothing_to_announce_on_a_normal_start(h):
    h.updater.announce()
    assert h.said == []


# ---------------------------------------------------------------- imports
def test_importing_it_does_not_load_the_app():
    code = "import sys, fsd.updater; print([m for m in ('fsd.app', 'cv2', 'numpy') if m in sys.modules])"
    r = subprocess.run([sys.executable, "-c", code], cwd=str(PROJECT), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[]"


def test_update_now_skips_the_wait_but_not_driving():
    """F5 installs at once, except while FSD is busy."""
    from fsd.updater import Updater
    said, restarts, idle = [], [], [False]
    u = Updater(said.append, lambda: idle[0], lambda: restarts.append(1), root="does-not-exist")
    u.update_now()
    assert "icon" in said[-1] and not u.now              # not started by start.bat
    u._git = lambda *a, **k: ""
    u.running = True
    u.check = lambda: False
    u.update_now()
    assert "newest" in said[-1] and not u.now
    u.check = lambda: True
    u.pending = "abc"
    u._tried_file = type("F", (), {"parent": type("P", (), {"mkdir": lambda s, **k: None})(),
                                   "write_text": lambda s, t: None, "read_text": lambda s: "abc"})()
    u.update_now()
    assert not u.tick(0.0) and not restarts               # still driving
    idle[0] = True
    assert u.tick(1.0) and restarts == [1]                # off: right away, even for a version tried before
