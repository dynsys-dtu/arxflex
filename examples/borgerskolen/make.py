# Setup
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path.cwd()
ROOT = HERE.parent.parent
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(
    [str(ROOT / "src"), str(HERE / "src")] + [os.environ.get("PYTHONPATH", "")]))


def run(*cmd):
    """Run a command in this folder; raises an error if it fails."""
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=HERE, env=ENV, check=True)


# The three parts of the vignette
PARTS = ["vignette.py", "vignette_models.py", "vignette_rooms.py"]

run("quarto", "render", "vignette_rooms.py")

# Render the vignette, reusing the cached cells
for part in PARTS: run("quarto", "render", part)

# Render with every cell run again in a new kernel: after changing arxflex
# (the cache only notices changed cells, and Quarto's kernel still has the old
# arxflex imported)
#for part in PARTS: run("quarto", "render", part, "--cache-refresh", "--execute-daemon-restart")

# Live preview in the browser, re-rendered on save; runs in the background
preview = subprocess.Popen(["quarto", "preview", "vignette.py"], cwd=HERE, env=ENV)

# Stop the preview
preview.terminate()

# Executed notebooks vignette*.ipynb (needs: pip install jupytext)
for part in PARTS:
    run(sys.executable, "-m", "jupytext", "--to", "ipynb", "--execute", part)

# check_fitmodel.py: the new code against the legacy models
run(sys.executable, "check_fitmodel.py")

# Build both wheels and list their contents
# The core must not contain the example data, and neither may contain the
# legacy code or the scripts of this folder. setuptools reuses its copy in
# build/, so a file deleted from src/ would still end up in the wheel.
for build in (ROOT / "build", HERE / "build"):
    shutil.rmtree(build, ignore_errors=True)
wheel_dir = tempfile.mkdtemp()
run(sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
    "-q", "-w", wheel_dir, str(ROOT), str(HERE))
for wheel in sorted(Path(wheel_dir).glob("*.whl")):
    print(f"\n{wheel.name}")
    for name in zipfile.ZipFile(wheel).namelist():
        if ".dist-info/" not in name:
            print("   ", name)
shutil.rmtree(wheel_dir)

# Clean: remove the rendered pages, the cache, the notebooks and the temporary
# notebooks (vignette.quarto_ipynb_1, ...) an interrupted render leaves behind.
# Not vignette_header.html, which the parts share.
stems = [Path(part).stem for part in PARTS]
for path in [HERE / name for name in (".jupyter_cache", ".quarto")] \
            + [HERE / f"{stem}{ext}" for stem in stems for ext in (".html", "_files", ".ipynb")] \
            + [p for stem in stems for p in sorted(HERE.glob(f"{stem}.quarto_ipynb*"))]:
    name = path.name
    if path.is_dir():
        shutil.rmtree(path)
        print("removed", name)
    elif path.exists():
        path.unlink()
        print("removed", name)
