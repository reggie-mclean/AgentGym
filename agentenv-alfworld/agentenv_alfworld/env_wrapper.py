import gc
import os
import json
import threading
from .environment import SingleAlfredTWEnv
from .utils import load_config, process_ob


class ALFWorld_Wrapper:
    def __init__(self, **kwargs):
        # load data_path
        self.data_path = kwargs.get("data_path", None)
        if self.data_path is None:
            raise Exception("missing parameter data_path")
        os.environ["ALFWORLD_DATA"] = self.data_path

        # load config for alfworld benchmark
        self.config_path = kwargs.get("config_path", None)
        if self.config_path is None:
            raise Exception("missing parameter config_path")
        self.config = load_config(self.config_path)

        self._max_id = 0
        self.ls = []
        self.env = {}  # dict[id, env_item]
        self.env_init = {}  # dict[id, env_item]
        self.info = {}  # dict[id, env_info]
        self.games = []  # list[game_file]
        # Free-list of idx slots whose SingleAlfredTWEnv is reusable:
        # reset() already proves a slot's env object can be handed a
        # DIFFERENT game and reloaded (self.env[idx].game_files = [...];
        # init_env() again) -- but create() used to always allocate a brand
        # new idx and NEVER free one, and no /close route even exists
        # upstream (only __del__ at process teardown), so every one of the
        # ~20960 episodes in a full avg@8-binning pass permanently
        # accumulated its own live TextWorld env for the sidecar's entire
        # lifetime. Confirmed as the actual root cause of job 1993216
        # OOM-killing after 3h40m despite a healthy ~0.2% error rate --
        # memory grew unboundedly with total episode COUNT, not peak
        # concurrency. Same lesson, same fix shape as this session's
        # WebShop sidecar (webshop_server/server.py's WebshopPool).
        self.free = []  # list[id] -- idx slots with a built env.env[idx], no live episode
        self._lock = threading.Lock()
        # Serializes reset()'s init_env() call (TextWorld parsing/compiling a
        # specific .tw-pddl game file -- confirmed to be the actual
        # bottleneck, not create()) across concurrent requests. Letting N
        # threads race to do this CPU-bound work in parallel makes each
        # individual call slower (GIL contention), not faster -- exactly the
        # lesson from this session's WebShop sidecar fix (see
        # webshop_server/server.py's WebshopPool._build_lock docstring):
        # ~89% of samples timed out at a 2620-row/8-sample avg@8 scale
        # before this fix (job 1972731, cancelled), vs. zero timeouts at the
        # ~12-row smoke-test scale this bug never showed up at.
        self._reset_lock = threading.Lock()
        
        train_games_root = os.path.join(
            os.environ["ALFWORLD_DATA"], "json_2.1.1", "train"
        )
        test_games_root = os.path.join(
            os.environ["ALFWORLD_DATA"], "json_2.1.1", "valid_train"
        )

        train_mapping_file = os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "..",
            "configs",
            "mappings_train.json",
        )
        test_mapping_file = os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "..",
            "configs",
            "mappings_test.json",
        )

        with open(train_mapping_file, "r") as f:
            mappings = json.load(f)
            for mapping in mappings:
                self.games.append(
                    os.path.join(
                        train_games_root,
                        mapping["task_type"],
                        mapping["task_id"],
                        "game.tw-pddl",
                    )
                )

        with open(test_mapping_file, "r") as f:
            mappings = json.load(f)
            for mapping in mappings:
                self.games.append(
                    os.path.join(
                        test_games_root,
                        mapping["task_type"],
                        mapping["task_id"],
                        "game.tw-pddl",
                    )
                )

    def create(self):
        try:
            with self._lock:
                if self.free:
                    idx = self.free.pop()
                    self.info[idx] = {"done": False, "reward": 0, "deleted": False}
                    return {"id": idx}
                # TODO extend to other kinds of environments
                idx = self._max_id
                self._max_id += 1
            # NOT behind _reset_lock: SingleAlfredTWEnv.__init__ only reads
            # two small static text files shared across every game (the
            # PDDL domain + grammar, via get_game_logic()) -- genuinely
            # cheap, confirmed by reading alfworld's own source. Forcing it
            # to queue behind reset()'s much slower init_env() calls was
            # itself the bug: it made create_episode's own (shorter, 30s)
            # client timeout fail while waiting in that queue, even though
            # create()'s own work was never the bottleneck.
            self.env[idx] = SingleAlfredTWEnv(self.config)
            self.info[idx] = {"done": False, "reward": 0, "deleted": False}
            print(f"-------Env {idx} created--------")
            self.ls.append(idx)
            payload = {"id": idx}
        except Exception as e:
            payload = {"error": f"{e}"}
        return payload

    def release(self, idx: int) -> None:
        """Return idx to the reuse pool (NOT close/delete it).

        The underlying SingleAlfredTWEnv is reusable across episodes --
        reset() already proves this by swapping game_files and re-running
        init_env() on the SAME object. Called from the agent loop's
        `finally` block (see envs/alfworld.py's close_episode, which now
        hits this instead of being a no-op) so slots go back into rotation
        instead of accumulating forever.
        """
        with self._lock:
            if idx in self.env:
                self.free.append(idx)

    def __del__(self):
        for idx in self.ls:
            self.env_init[idx].close()
            print(f"-------Env {idx} closed--------")

    def step(self, idx: int, action: str):
        try:
            self._check_id(idx)
            ob, _, done, info = self.env_init[idx].step([action])
            ob, reward, done = process_ob(ob[0]), float(info["won"][0]), done[0]
            available_actions = info.get("admissible_commands", [[]])[0]
            payload = {
                "observation": ob,
                "reward": reward,
                "available_actions": available_actions,
                "done": done,
            }
            self.info[idx].update(payload)
        except Exception as e:
            print("Error id: ", idx)
            payload = {"error": f"{e}"}
        return payload

    def reset(self, idx: int, game: int, world_type: str):
        if world_type not in ["Text", "Embody", "Hybrid"]:
            return {"error": 'world_type must be one of "Text", "Embody" and "Hybrid"'}
        try:
            self._check_id(idx, True)
            self.env[idx].game_files = [self.games[game]]
            self.env[idx].num_games = 1
            # REAL fix, not just mitigation, for the sustained per-shard
            # native-level RSS leak confirmed this session (scripts/
            # stress_test_alfworld_sidecar.py's gc-object-type delta
            # tracing ruled out Python-level objects -- gc_object_count
            # stayed flat even as RSS kept climbing ~4MB/episode;
            # smaps_rollup showed the growth as Anonymous/native-heap
            # pages; malloc_trim(0) recovered under 1% of it, ruling out
            # "just unreturned glibc arena space"): reuse the SAME
            # TextworldBatchGymEnv instance across every episode on this
            # slot instead of reconstructing the whole SyncBatchEnv/
            # GenericEnvironment object graph via init_env()
            # (register_games()+make()) on every single reset.
            # TextworldBatchGymEnv.reset() (textworld/gym/envs/
            # textworld_batch.py) already does close()-then-load() on its
            # OWN underlying env objects when cycling to a new game --
            # confirmed by direct source read of textworld/envs/batch/
            # batch_env.py's SyncBatchEnv: close() releases each wrapped
            # GenericEnvironment's current game state without discarding
            # the object, load() reopens it with a new game. This is the
            # library's own intended lifecycle; constructing a brand-new
            # instance every reset (the previous code here) bypassed that
            # reuse entirely and is the actual root cause.
            #
            # init_env() is TextWorld parsing/compiling this specific
            # .tw-pddl game file -- the actual bottleneck (confirmed: this
            # is what every timed-out reset_episode call was blocked on).
            # Serialize it so concurrent requests queue instead of racing
            # for the GIL, which only makes each one slower.
            with self._reset_lock:
                gym_env = self.env_init.get(idx)
                if gym_env is None:
                    # First reset for this slot only: construct once via
                    # the normal init_env() path. mementos/registry
                    # clearing (see below) only matters here, since this is
                    # now the ONLY place register_games()/make() still run
                    # -- their growth is bounded by peak concurrent slots
                    # per shard instead of total episode count.
                    try:
                        import mementos.core as _mementos_core
                        _mementos_core._memento_cache.clear()
                    except Exception:
                        pass
                    try:
                        import textworld.gym.utils as _tw_gym_utils
                        _tw_gym_utils.registry.clear()
                    except Exception:
                        pass
                    gym_env = self.env[idx].init_env(batch_size=1)
                    self.env_init[idx] = gym_env
                else:
                    # Every subsequent reset on this slot: point the
                    # EXISTING instance's own game pool at the one new game
                    # and rebuild its iterator -- TextworldBatchGymEnv.
                    # seed() just redoes the shuffled cycle over
                    # self.gamefiles (same mechanism __init__ uses), it
                    # does not touch self.batch_env -- then let its own
                    # .reset() below do the close()+load()+reset() cycle on
                    # the SAME underlying objects.
                    gym_env.gamefiles = [self.games[game]]
                    gym_env.seed(1234)
                gc.collect()
                ob, info = gym_env.reset()
            ob = "\n".join(ob[0].split("\n\n")[1:])
            available_actions = info.get("admissible_commands", [[]])[0]
            payload = {
                "id": idx,
                "observation": ob,
                "available_actions": available_actions,
                "task_type": "/".join(info["extra.gamefile"][0].split("/")[-3:-1]),
            }
            self.info[idx] = {
                "world_type": world_type,
                "game": game,
                "observation": ob,
                "available_actions": available_actions,
                "done": False,
                "reward": 0,
                "deleted": False,
            }
        except Exception as e:
            payload = {"error": str(e)}
        return payload

    def get_observation(self, idx: int):
        try:
            self._check_id(idx)
            return self.info[idx]["observation"]
        except Exception as e:
            return {"error": str(e)}

    def get_available_actions(self, idx: int):
        try:
            self._check_id(idx)
            return self.info[idx]["available_actions"]
        except Exception as e:
            return {"error": str(e)}

    def get_detailed_info(self, idx: int):
        try:
            self._check_id(idx)
            return self.info[idx]
        except Exception as e:
            return {"error": str(e)}

    def _check_id(self, idx: int, is_reset: bool = False):
        if idx not in self.info:
            raise NameError(f"The id {idx} is not valid.")
        if self.info[idx]["deleted"]:
            raise NameError(f"The task with environment {idx} has been deleted.")
        if not is_reset and self.info[idx]["done"]:
            print("is reset", is_reset)
            print("done", self.info[idx]["done"])
            raise NameError(f"The task with environment {idx} has finished.")


# Patched from upstream: the original unconditionally overwrote ALFWORLD_DATA
# to ~/.cache/alfworld here, clobbering whatever the launching shell set
# beforehand. On this cluster $HOME has only a 50GB quota and job I/O must go
# to $SCRATCH (see setup_sidecar_venv.sh), so this now only supplies that
# path as a fallback default, not an override.
os.environ.setdefault("ALFWORLD_DATA", os.path.expanduser("~/.cache/alfworld"))
server = ALFWorld_Wrapper(
    data_path=os.environ["ALFWORLD_DATA"],
    config_path=os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "..", "configs", "base_config.yaml"
    ),
)
