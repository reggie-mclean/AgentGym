#!/bin/bash
# One-time setup for the SearchQA sidecar: a plain Alliance-module-based venv
# (no conda, unlike this package's own environment.yml -- pyserini and
# faiss-gpu there are never actually imported by agentenv_searchqa's code,
# confirmed by grepping every .py file's imports; only faiss (CPU is enough
# here) and torch are real requirements), this vendored package installed
# into it, and the ~70GB Wikipedia dense-retrieval index + corpus + e5
# embedding model downloaded.
#
# Mirrors agentenv-alfworld/setup_sidecar_venv.sh's role/conventions.
#
# Run from INSIDE a Slurm job (the ~70GB download needs real internet access
# and plenty of wall time), NEVER the login node:
#
#   sbatch --account=<acct> --cpus-per-task=8 --mem=32G --time=4:00:00 \
#       --wrap="bash $(pwd)/setup_sidecar_venv.sh"
#
# Known fix baked in below: `module load arrow/24.0.0` (the newest version)
# silently does NOT provide pyarrow for python/3.10 -- `module spider
# arrow/24.0.0` lists its pyarrow extension as compatible with python/3.11+
# only, confirmed by a diagnostic job where `import pyarrow` raised
# ModuleNotFoundError even using the module's own python. arrow/18.1.0 is
# the NEWEST arrow module version that still lists python/3.10 as
# compatible (everything from 19.0.1 up drops it) and was confirmed
# working. Letting `datasets` pull pyarrow from PyPI instead (the naive
# fallback) also doesn't work: Alliance's wheelhouse shadows pyarrow with a
# fake dummy wheel (see this session's alliance_dummy_wheels memory) that
# `avail_wheels pyarrow` confirms is the ONLY wheelhouse entry -- the
# module is the intended route, not a pip install at all.
#
# Knock-on fix: the wheelhouse's only `--no-index` `datasets` version
# (5.0.0) needs `pyarrow.json_()`, added in pyarrow ~19 -- which no
# python/3.10-compatible arrow module (max 18.1.0) ever provides, so
# `import datasets` raises `AttributeError: module 'pyarrow' has no
# attribute 'json_'` no matter which arrow module is loaded. Fixed by
# pinning an older `datasets` release (3.6.0, confirmed via a diagnostic
# job to import cleanly against pyarrow 18.1.0 -- 2.14.0 and older fail a
# DIFFERENT way, a huggingface_hub API that's since moved) installed
# --no-deps from real PyPI instead of the wheelhouse.
#
# Same story for faiss: this venv's pip only ever reports plain
# `linux_x86_64` platform tags (confirmed via
# `pip._internal.utils.compatibility_tags.get_supported()`), never any
# `manylinux_*` tag, even though the node's glibc (2.37) easily qualifies --
# an Alliance/Gentoo-base-image quirk, not a glibc problem. That means NO
# prebuilt PyPI wheel for ANY compiled package can ever be selected here
# (PyPI disallows uploading bare `linux_x86_64` wheels), so `pip install
# faiss-cpu` always falls back to the sdist and tries to build from source,
# which then fails (`swig: No such file or directory`, no swig in this
# venv). `avail_wheels faiss-cpu` returning completely empty (not even a
# dummy entry) was the tell that faiss, like pyarrow, is meant to come from
# a module: `faiss/1.8.0` explicitly lists python/3.10 as compatible
# (confirmed importable, both for the module's own python and this venv's)
# -- note it requires `cuda/12.2` loaded as a prerequisite even for CPU-only
# use (that's just how the module is built, not an indication GPU retrieval
# is required).

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SEARCHQA_SIDECAR_VENV:-${SCRATCH:-/scratch/$USER}/venvs/searchqa}"
DATA_DIR="${SEARCHQA_DATA_DIR:-${SCRATCH:-/scratch/$USER}/searchqa/retrieve_data}"

# --force purge first: good hygiene so nothing from the submitting shell's
# own module state leaks in (see alliance-cvmfs guidance on jobs not
# reliably inheriting module state). See the numpy/scipy comment below for
# why scipy-stack/2024a (auto-loaded by arrow/faiss below) needs explicit
# handling regardless of purge -- it's a real transitive dependency of
# those modules, not a leftover.
module --force purge
module load StdEnv/2023 gcc/12.3 cuda/12.2 arrow/18.1.0 faiss/1.8.0 python/3.10.13

if [ ! -d "$VENV_DIR" ]; then
    virtualenv --no-download "$VENV_DIR"
fi
PY="$VENV_DIR/bin/python"
PIP="$VENV_DIR/bin/pip"

"$PIP" install --no-index --upgrade pip
# torch/transformers/fastapi/uvicorn/tensordict from the Alliance wheelhouse
# (--no-index): plain, no dummy-wheel traps confirmed for these.
"$PIP" install --no-index torch transformers "tensordict==0.5.0" fastapi "uvicorn[standard]" tqdm
# datasets==3.6.0, not the wheelhouse's 5.0.0 (see header comment: 5.0.0
# needs pyarrow.json_(), which pyarrow 18.1.0 doesn't have), and --no-deps
# + real PyPI, not --no-index: pip's resolver would otherwise pull in the
# wheelhouse's dummy pyarrow (which depends on the deliberately-broken
# pyarrow_noinstall sdist) trying to satisfy datasets' own pyarrow
# requirement. pyarrow instead comes from the loaded arrow/18.1.0 module's
# own site-packages (confirmed on sys.path for both the module's python and
# this venv's).
#
# dill/pandas/requests/xxhash/multiprocess: datasets' other real runtime
# deps, installed explicitly via the wheelhouse rather than assumed. An
# earlier version of this script relied on them being pulled in transitively
# by transformers/torch above -- true on the original (Vulcan) diagnostic
# job, but NOT a real guarantee: a later run on a different Alliance cluster
# (Rocky, same wheelhouse family but independently resolving a different
# transformers patch version -- backtracked to 5.3.0 there vs. whatever
# version the original diagnostic happened to land on) hit
# `ModuleNotFoundError: No module named 'multiprocess'` at the import check
# below, proving the transitive pull isn't reliable across clusters/wheelhouse
# drift. huggingface_hub and fsspec are left out here -- confirmed on both
# clusters' logs as genuinely pulled in by transformers/torch above.
"$PIP" install --no-index dill pandas requests xxhash multiprocess
env -u PIP_CONFIG_FILE "$PIP" install --no-deps --index-url https://pypi.org/simple/ datasets==3.6.0

# faiss comes from the loaded faiss/1.8.0 module (see header comment) -- NOT
# pip install, which can only ever find the sdist here and fails to build it.

# Remove this venv's own numpy -- arrow/18.1.0 AND faiss/1.8.0 BOTH
# unavoidably auto-load `scipy-stack/2024a` as a transitive module
# dependency (confirmed via `module list` before/after for each module
# independently -- not a stray leftover module, and not avoidable by
# switching arrow versions), which bundles numpy 1.26.4 + scipy 1.13.1 as a
# matched pair. This venv's own numpy (2.2.2+computecanada, pulled in
# transitively by torch/transformers above -- no older cp310 numpy wheel
# exists in the wheelhouse per `avail_wheels numpy`) sits earlier on
# sys.path and shadows the module's numpy, so `import numpy` resolves to
# 2.2.2 while `import scipy` resolves to a scipy built against 1.26.4 -- a
# major-version ABI break (`ImportError: numpy.core.multiarray failed to
# import` / `AttributeError: _ARRAY_API not found`). A scipy stub was tried
# first (satisfies `datasets`'s unconditional-but-gracefully-skipped
# scipy.io patching) but `transformers` genuinely needs working
# `scipy.optimize.linear_sum_assignment` (imported unconditionally deep in
# its module graph, even just to load a plain BertModel) and broke instead.
# Removing this venv's own numpy lets the module-provided matched pair win
# for both numpy and scipy; torch 2.4.1 / transformers 5.3.0 / datasets
# 3.6.0 / faiss / pyarrow were all confirmed (diagnostic job 1963233) to
# still import cleanly against numpy 1.26.4.
"$PIP" uninstall -y numpy

"$PY" -c "import faiss, torch, transformers, pyarrow, datasets, numpy, scipy; print('deps import cleanly')"

"$PIP" install -e "$HERE"

# ~70GB: part_aa (43GB) + part_ab (22GB) merge into the FAISS index, plus the
# 5GB-gzipped Wikipedia corpus and the ~1GB e5-base-v2 embedding model.
#
# HF_HUB_DISABLE_XET=1: huggingface_hub's newer "xet" chunked-transfer
# backend (via the hf_xet package, pulled in as a huggingface_hub dep)
# raised `OSError: [Errno 5] Input/output error` writing part_aa to
# $SCRATCH on the first real attempt -- a Lustre-network-filesystem/xet
# incompatibility, not a real disk error (confirmed: $SCRATCH itself has
# plenty of free quota). Forcing the plain HTTP download path instead.
export HF_HUB_DISABLE_XET=1
mkdir -p "$DATA_DIR"
if [ ! -f "$DATA_DIR/e5_Flat.index" ]; then
    "$PY" "$HERE/scripts/download.py" --save_path "$DATA_DIR"
    cat "$DATA_DIR"/part_* > "$DATA_DIR/e5_Flat.index"
    rm "$DATA_DIR"/part_*
fi
if [ ! -f "$DATA_DIR/wiki-18.jsonl" ]; then
    gzip -dk "$DATA_DIR/wiki-18.jsonl.gz"
fi

# Query parquets (AgentGym's own item_id -> question/answer mapping, not
# the retrieval index): nq+hotpotqa train, all 7 sub-datasets for test --
# matches the README's Item ID table and setup.sh's own DATA= lists.
LOCAL_DIR="$HERE/agentenv_searchqa/queries"
"$PY" "$HERE/scripts/data_process/qa_search_train_merge.py" --local_dir "$LOCAL_DIR" --data_sources nq,hotpotqa
"$PY" "$HERE/scripts/data_process/qa_search_test_merge.py" --local_dir "$LOCAL_DIR" --data_sources nq,triviaqa,popqa,hotpotqa,2wikimultihopqa,musique,bamboogle

# `import agentenv_searchqa` can't be checked until now: env_wrapper.py's
# module-level `searchqa_env_server = SearchQAEnvServer()` eagerly loads the
# FAISS index at import time (not lazily on first request), so it needs the
# downloaded data + these env vars set first -- exactly what
# scripts/rl-finetune.sh's sidecar launch does before starting `searchqa`.
SEARCHQA_INDEX_PATH="$DATA_DIR/e5_Flat.index" \
SEARCHQA_CORPUS_PATH="$DATA_DIR/wiki-18.jsonl" \
SEARCHQA_RETRIEVAL_MODEL_PATH="$DATA_DIR/e5-base-v2" \
"$PY" -c "import agentenv_searchqa; print('agentenv_searchqa imports cleanly (index loaded)')"

echo "SearchQA sidecar setup complete: venv=$VENV_DIR data=$DATA_DIR"
