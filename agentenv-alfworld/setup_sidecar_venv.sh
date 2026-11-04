#!/bin/bash
# One-time setup for the AlfWorld sidecar: a dedicated venv (agentenv-alfworld's
# own pyproject.toml wants Python "~=3.9"; this cluster's oldest CVMFS python
# module is 3.10.13 -- confirmed via `module spider python`, no 3.9 available --
# which the PEP 440 "~=3.9" specifier itself still permits, so trying 3.10.13
# rather than fighting for conda is the first thing to attempt, not a given),
# alfworld==0.3.3 + this vendored package installed into it, and the ALFRED
# dataset downloaded via `alfworld-download`.
#
# Mirrors agentenv-searchqa/setup.sh's role (data download) but also handles
# venv creation/package install, which that script assumes already done.
#
# Run from INSIDE a Slurm job (compute nodes route outbound HTTPS through the
# cluster proxy; this needs real internet access for pip + the dataset
# download, and alfworld/textworld are not going to be in the Alliance
# wheelhouse, so this uses plain pip, not --no-index), NEVER the login node:
#
#   sbatch --account=<acct> --cpus-per-task=4 --mem=16G --time=2:00:00 \
#       --wrap="bash $(pwd)/setup_sidecar_venv.sh"
#
# ALFWORLD_DATA is redirected to $SCRATCH (not the package's own ~/.cache
# default) -- $HOME has only a 50GB quota and the downloaded dataset is
# sizable; it must not land there.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ALFWORLD_SIDECAR_VENV:-${SCRATCH:-/scratch/$USER}/venvs/alfworld}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-${SCRATCH:-/scratch/$USER}/alfworld_data}"

# opencv-python is an alfworld dependency; the Alliance wheelhouse replaces it
# with a deliberately-broken placeholder wheel that errors on pip install no
# matter what's loaded first (confirmed by trying the module-before-venv
# order the error message itself suggests -- that fix is for making `import
# cv2` resolve against the native module at runtime, not for getting pip
# install past the placeholder in the first place). So: skip opencv-python
# entirely via --no-deps + installing the rest of alfworld==0.3.3's actual
# dependencies by hand (confirmed exhaustively via `curl
# https://pypi.org/pypi/alfworld/0.3.3/json`'s requires_dist, not guessed),
# and rely on the loaded opencv module to supply `cv2` at import time instead
# -- this repo only ever uses AlfWorld's "Text" world_type (no THOR/vision),
# so nothing here should actually call into cv2 at runtime regardless.
module load StdEnv/2023 gcc/12.3 opencv/4.12.0 python/3.10.13
python3 -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

pip install --upgrade pip
pip install --no-deps alfworld==0.3.3
pip install "ai2thor==2.1.0" pandas torch torchvision tqdm "werkzeug==2.0.3"

# textworld's own setup.py build step shells out to `curl` for a ~23MB Inform7
# CLI tarball from emshort.com (textworld-1.7.0/setup.sh: `cd
# textworld/thirdparty/ && curl -LO http://emshort.com/...`), needed only to
# AUTHOR new games (`tw-make`) -- not to play the ALFRED-provided, already-
# compiled game.tw-pddl files this repo actually uses. That curl works fine
# from the login node but returns a truncated non-gzip response through this
# compute node's proxy (confirmed, not guessed: same URL, same `curl`, login
# node gets a real 23MB gzip, the job got ~3KB of garbage). setup.sh's own
# guard (`if [ ! -e I7_6M62_Linux_all.tar.gz ]`) skips the download if the
# file is already there, so: pre-stage it into a local copy of the sdist
# (done once, from the login node, where that URL IS reachable) and install
# from that local path instead of letting pip fetch+build the plain PyPI
# sdist fresh every time.
TEXTWORLD_SRC="${TEXTWORLD_PATCHED_SRC:-${SCRATCH:-/scratch/$USER}/alfworld_build/textworld-1.7.0}"
if [ ! -f "$TEXTWORLD_SRC/textworld/thirdparty/I7_6M62_Linux_all.tar.gz" ]; then
    echo "ERROR: pre-staged textworld source not found at $TEXTWORLD_SRC" >&2
    echo "  (expects textworld/thirdparty/I7_6M62_Linux_all.tar.gz already downloaded there" >&2
    echo "  from the login node -- that curl fails through the compute-node proxy)." >&2
    exit 1
fi
pip install "${TEXTWORLD_SRC}[pddl]"

pip install -e "$HERE"
# exceptiongroup: anyio (a transitive dep of fastapi/uvicorn, pulled in by
# the -e install above) requires it on python<3.11 via an environment
# marker, but pip reported it "already satisfied" here from the opencv/
# python module chain's auto-loaded ipykernel (whose site-packages bundles
# its own exceptiongroup) being on sys.path during this script's install --
# never actually installed into this venv itself. rl-finetune.sh
# deliberately loads NO modules when launching the sidecar at runtime (a
# `module load opencv` there leaked Lmod env changes into the later verl
# invocation and broke its own scipy/transformers import -- see that
# script's own comment), so that module-provided copy isn't on sys.path at
# runtime either, and `import exceptiongroup` failed for real (confirmed on
# Rocky: ModuleNotFoundError at sidecar startup). Installed explicitly here
# instead of relying on the module's incidental, install-time-only presence.
pip install exceptiongroup

# Stub cv2: alfworld's real `alfworld.agents.environment.__init__` unconditionally
# imports alfred_thor_env.py, which does `import cv2` at module level, even
# though this repo only ever requests world_type "Text" (TextWorld-only,
# never THOR/vision) and so never actually calls into cv2. Real OpenCV has
# no Python-3.10 build available via this cluster's `opencv` module (3.11+
# only) or a quick wheel from PyPI (only a slow from-source sdist build for
# this glibc/platform) -- and rl-finetune.sh deliberately loads no modules
# when launching the sidecar at runtime (a `module load opencv` there leaked
# Lmod env changes into the later verl invocation and broke its own
# scipy/transformers import), so there's no real cv2 available at runtime
# either way. This was previously done by hand directly into Vulcan's venv
# (confirmed, not guessed: found this exact file already sitting in that
# venv's site-packages, never captured here) -- a fresh venv on another
# cluster (confirmed missing on Rocky: ModuleNotFoundError: No module named
# 'cv2' at sidecar startup) had no such stub. Written as a real step now
# instead of relying on manual, out-of-band venv state.
cat > "$VENV_DIR/lib/python3.10/site-packages/cv2.py" <<'EOF'
"""Minimal stub so alfworld's dead THOR/vision import chain succeeds.

AlfWorld's real `alfworld.agents.environment.__init__` unconditionally imports
`alfred_thor_env.py`, which does `import cv2` at module level, even when only
the "Text" (TextWorld-only) world_type is ever used -- this repo never calls
any cv2 function. Real OpenCV has no Python-3.10 build available via this
cluster's `opencv` module (3.11+ only) or a quick wheel from PyPI (only a slow
from-source sdist build for this glibc/platform), so this stub exists purely
to satisfy the import. If anything ever actually calls into this module, it
will raise AttributeError immediately and loudly -- not silently misbehave.
"""

def __getattr__(name):
    raise AttributeError(
        f"cv2.{name}: this is a stub cv2 module (no real OpenCV installed in "
        "this venv) -- AlfWorld's Text world_type should never actually call "
        "into cv2. If you see this, something unexpectedly needs vision/THOR support."
    )
EOF

mkdir -p "$ALFWORLD_DATA"
alfworld-download

echo "AlfWorld sidecar venv ready at $VENV_DIR"
echo "ALFWORLD_DATA=$ALFWORLD_DATA"
echo "Launch with: source $VENV_DIR/bin/activate && alfworld --host 0.0.0.0 --port <port>"
