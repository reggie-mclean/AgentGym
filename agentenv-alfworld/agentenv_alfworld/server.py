import ctypes
import gc
from collections import Counter

from fastapi import FastAPI
from .env_wrapper import server
from .model import *

app = FastAPI()


def _rss_kb() -> int | None:
    with open("/proc/self/status") as f:
        return next((int(l.split()[1]) for l in f if l.startswith("VmRSS:")), None)


def _smaps_rollup() -> dict:
    """Anonymous (malloc-style heap) vs file-backed (Shared/Private _Clean)
    page breakdown -- same fields as rl-finetune.sh's existing WebShop
    memtrace, here to tell whether the sidecar's residual RSS growth (still
    present after the mementos/registry cache-clear + gc.collect() fixes in
    env_wrapper.py's reset()) is native heap allocation, a real file-backed
    mapping leak, or something else -- `gc.get_objects()` can't see any of
    this, it only tracks Python-level objects."""
    out = {}
    try:
        with open("/proc/self/smaps_rollup") as f:
            for line in f:
                for key in ("Anonymous", "Shared_Clean", "Shared_Dirty", "Private_Clean", "Private_Dirty"):
                    if line.startswith(key + ":"):
                        out[key.lower() + "_kb"] = int(line.split()[1])
    except Exception as e:
        out["error"] = str(e)
    return out

# Baseline live-object type counts, captured once at import time (before any
# /create or /reset has run) -- top-20 BY ABSOLUTE COUNT is dominated by
# baseline library-import noise (torch/numpy/gym/textworld's own huge
# "function"/"dict"/"cell" namespace, present whether or not a leak exists),
# so /memdiag instead reports each type's DELTA from this baseline, sorted by
# growth -- directly surfaces whatever's actually accumulating regardless of
# its baseline rank.
_BASELINE_TYPE_COUNTS = Counter(type(o).__name__ for o in gc.get_objects())


@app.get("/memdiag")
def memdiag():
    """Diagnostic-only, additive: root-causing the per-shard RSS leak
    confirmed by this session's stress test (scripts/
    stress_test_alfworld_sidecar.py), not used by any production code path.

    registry_size: textworld.gym.utils.registry is a module-level dict that
    AlfredTWEnv.init_env() (called fresh on every /reset) adds one
    version-bumped entry to via register_games(), and NEVER removes from --
    a confirmed, unbounded per-reset accumulation (small per-entry, but
    never capped). gc_top_growth: top-20 live-object types by DELTA from
    this process's own startup baseline (_BASELINE_TYPE_COUNTS above), not
    raw count -- isolates real growth from baseline import noise.
    """
    try:
        import textworld.gym.utils as _tw_gym_utils
        registry_size = len(_tw_gym_utils.registry)
    except Exception as e:
        registry_size = f"error: {e}"

    objs = gc.get_objects()
    type_counts = Counter(type(o).__name__ for o in objs)
    growth = Counter({k: v - _BASELINE_TYPE_COUNTS.get(k, 0) for k, v in type_counts.items()})

    return {
        "rss_kb": _rss_kb(),
        "registry_size": registry_size,
        "active_envs": len(server.ls) - len(server.free),
        "total_slots_ever_created": len(server.ls),
        "gc_object_count": len(objs),
        "gc_garbage_count": len(gc.garbage),
        "gc_top_growth": growth.most_common(20),
        **_smaps_rollup(),
    }


@app.post("/memdiag/trim")
def memdiag_trim():
    """Diagnostic-only: forces a full gc.collect() then glibc malloc_trim(0)
    and reports rss_kb before/after. malloc_trim only returns pages glibc's
    allocator has ALREADY internally freed but is holding in its own arena
    rather than handing back to the OS via munmap -- if rss_kb barely
    changes, the memory is still genuinely referenced somewhere (a real
    native leak), not just un-returned-to-the-OS free space."""
    before_kb = _rss_kb()
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
        trim_error = None
    except Exception as e:
        trim_error = str(e)
    after_kb = _rss_kb()
    return {"rss_kb_before": before_kb, "rss_kb_after": after_kb, "trim_error": trim_error}


@app.get("/")
def hello():
    return "This is environment AlfWorld."


@app.post("/create")
async def create():
    return server.create()


@app.post("/release")
async def release(id: int):
    server.release(id)
    return "ok"


@app.post("/step")
async def step(body: StepRequestBody):
    return server.step(body.id, body.action)


@app.post("/reset")
async def reset(body: ResetRequestBody):
    print("body", body)
    return server.reset(body.id, body.game, body.world_type)


@app.get("/available_actions")
def get_available_actions(id: int):
    return server.get_available_actions(id)


@app.get("/observation")
def get_observation(id: int):
    return server.get_observation(id)


@app.get("/detail")
def get_detailed_info(id: int):
    return server.get_detailed_info(id)
