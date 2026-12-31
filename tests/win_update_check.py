"""Windows-only check of start.bat with a stand-in app. Run by GitHub Actions.

Starts from the start.bat that was on the user's PC before auto-restart existed, and checks that one
launch: updates to the new start.bat, makes the desktop icon, runs the app, and when the app
exits with code 10 (a newer version was pushed meanwhile) installs that version and runs it."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OLD = "017d7bd"
V1 = """import os, subprocess, sys
open("ran.log", "a").write("v1 " + " ".join(sys.argv[1:]) + "\\n")
subprocess.run([sys.executable, os.environ["PUBLISH"]], check=True)
sys.exit(10)
"""
V2 = """import sys
open("ran.log", "a").write("v2 " + " ".join(sys.argv[1:]) + "\\n")
"""


def git(cwd, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *a],
                          cwd=cwd, check=True, capture_output=True).stdout


tmp = Path(tempfile.mkdtemp()) / "my fsd (test)"      # spaces and brackets, like "fsd (1)" downloads
tmp.mkdir()
git(tmp, "init", "-q", "--bare", "-b", "main", "origin.git")
git(tmp, "clone", "-q", "origin.git", "dev")
dev = tmp / "dev"
(dev / "fsd").mkdir()
(dev / "fsd" / "__init__.py").write_text("")
(dev / "fsd" / "__main__.py").write_text("raise SystemExit('the old version ran')")
(dev / "fsd" / "app.py").write_text("")
(dev / "setup.bat").write_text("@exit /b 0\n")
(dev / "requirements.txt").write_text("")
(dev / "start.bat").write_bytes(git(REPO, "show", f"{OLD}:start.bat"))
git(dev, "add", "-A"), git(dev, "commit", "-qm", "old"), git(dev, "push", "-q", "origin", "HEAD:main")
home = tmp / "home"
app = home / "Desktop" / "my stuff" / "fsd-main (1)"     # the launcher has to find it here
app.parent.mkdir(parents=True), (home / "Local").mkdir()
(home / "AppData/Roaming/Microsoft/Windows/Start Menu/Programs").mkdir(parents=True)
git(tmp, "clone", "-q", "origin.git", str(app))

for f in ("start.bat", "make_shortcut.ps1"):
    shutil.copy(REPO / f, dev / f)
shutil.copytree(REPO / "assets", dev / "assets")
(dev / "fsd" / "__main__.py").write_text(V1)
git(dev, "add", "-A"), git(dev, "commit", "-qm", "v1"), git(dev, "push", "-q", "origin", "HEAD:main")
(tmp / "publish_v2.py").write_text(
    "import subprocess\n"
    f"open(r'{dev / 'fsd' / '__main__.py'}', 'w').write({V2!r})\n"
    "for a in (['add', '-A'], ['commit', '-qm', 'v2'], ['push', '-q', 'origin', 'HEAD:main']):\n"
    f"    subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *a], cwd=r'{dev}', check=True)\n")

(app / ".venv" / "Scripts").mkdir(parents=True)       # pretend setup was done
(app / ".venv" / "Scripts" / "activate.bat").write_text("@echo off\n")
(app / ".venv" / "setup_ok").write_text("ok")
env = dict(os.environ, USERPROFILE=str(home), LOCALAPPDATA=str(home / "Local"), FSD_REPO=str(tmp / "origin.git"),
           PUBLISH=str(tmp / "publish_v2.py"))


def launch():
    r = subprocess.run([str(launcher), "--hello"], cwd=tmp, timeout=200, capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, env=env)
    print(r.stdout, r.stderr)
    return r


launcher = tmp / "ERLC-FSD (1).bat"
shutil.copy(REPO / "ERLC-FSD.bat", launcher)
r = launch()
ran = [x.strip() for x in (app / "ran.log").read_text().splitlines()]
print("ran:", ran, "exit:", r.returncode)
assert ran == ["v1 --hello", "v2 --hello"], ran

ps = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\\ERLC FSD.lnk');"
      "$s.TargetPath;$s.WorkingDirectory;$s.IconLocation")
target, work, icon = subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, env=env, capture_output=True,
                                    text=True).stdout.strip().splitlines()
print(target, work, icon, sep="\n")
assert os.path.samefile(target, app / "start.bat") and os.path.samefile(work, app)
assert os.path.samefile(icon.rsplit(",", 1)[0], app / "assets" / "fsd.ico")

# second launch goes straight to the same folder
launch()
assert (app / "ran.log").read_text().split() == ["v1", "--hello", "v2", "--hello", "v2", "--hello"]

# nothing on the PC: the launcher downloads it (setup is a stand-in, so it stops after that)
env["USERPROFILE"], env["LOCALAPPDATA"] = str(tmp / "empty"), str(tmp / "empty" / "Local")
(tmp / "empty" / "Local").mkdir(parents=True)
launch()
fresh = tmp / "empty" / "Local" / "ERLC-FSD"
assert (fresh / "start.bat").exists() and (fresh / "fsd" / "app.py").exists()
print("PASS")
sys.exit(0)
