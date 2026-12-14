"""Contract instance generator.

A contract is a list of functions; each function is a dict of numeric
features (see bug_catalogue.FEATURES). Bugs are planted by setting a
function's features to a bug class signature. Decoys set a look-alike
pattern with its protection present. Ground truth labels are recorded.

Difficulty tiers:
  1 (easy):   exactly 1 bug, no decoys, no observation noise.
  2 (medium): 0-2 bugs (clean contracts possible), 1-2 decoys,
              light observation noise.
  3 (hard):   0-3 bugs, 2-4 decoys, heavier observation noise.

Observation noise is applied by the environment, not here: the generator
always returns true features. `feature_noise` in the tier config tells
the env how much to corrupt what the agent sees, which is what makes
probing (an independent signal from true state) valuable.

Consistency guarantee: after planting, any non-planted function whose
features accidentally form a full bug signature is repaired by setting
that class's protective feature. Ground truth therefore always matches
the true features: a full signature in true features is always a
planted bug, and every planted bug shows its full signature.
"""

import random

from bug_catalogue import BUG_CLASSES, CLASS_NAMES, FEATURES

N_FUNCTIONS = 8

TIERS = {
    1: {"bug_count": (1, 1), "decoys": (0, 0), "feature_noise": 0.0,
        "probe_noise": 0.05, "budget": 16},
    2: {"bug_count": (0, 2), "decoys": (1, 2), "feature_noise": 0.08,
        "probe_noise": 0.12, "budget": 20},
    3: {"bug_count": (0, 3), "decoys": (2, 4), "feature_noise": 0.15,
        "probe_noise": 0.20, "budget": 24},
}

# Base sampling probabilities for a "typical" function.
_BINARY_P = {
    "state_writes_after_call": 0.25,
    "access_modifier_present": 0.6,
    "uses_block_timestamp": 0.3,
    "arithmetic_unchecked": 0.2,
    "return_value_checked": 0.7,
    "delegatecall_present": 0.1,
    "oracle_price_used": 0.25,
    "twap_or_staleness_check": 0.5,
    "zero_address_check": 0.6,
    "reentrancy_guard": 0.4,
    "value_transfer": 0.4,
    "admin_function": 0.3,
    "user_input_address": 0.35,
    "slippage_protection": 0.5,
}


class Contract:
    def __init__(self, functions, bugs, difficulty, seed):
        self.functions = functions          # list[dict feature->value]
        self.bugs = bugs                    # list[(fn_index, class_name)]
        self.difficulty = difficulty
        self.seed = seed

    def feature_matrix(self):
        return [[fn[feat] for feat in FEATURES] for fn in self.functions]


def _sample_function(rng):
    fn = {}
    fn["external_calls"] = rng.choices([0, 1, 2, 3], weights=[4, 3, 2, 1])[0]
    fn["state_writes_total"] = rng.choices([0, 1, 2, 3, 4],
                                           weights=[2, 3, 3, 1, 1])[0]
    for feat, p in _BINARY_P.items():
        fn[feat] = 1 if rng.random() < p else 0
    return fn


def generate(seed, difficulty=1):
    """Deterministic: same (seed, difficulty) always yields same contract."""
    if difficulty not in TIERS:
        raise ValueError("difficulty must be 1, 2 or 3")
    tier = TIERS[difficulty]
    rng = random.Random(seed * 100003 + difficulty * 101)

    functions = [_sample_function(rng) for _ in range(N_FUNCTIONS)]
    order = list(range(N_FUNCTIONS))
    rng.shuffle(order)

    n_bugs = rng.randint(*tier["bug_count"])
    n_decoys = rng.randint(*tier["decoys"])

    bugs = []
    used_classes = []
    cursor = 0
    for _ in range(n_bugs):
        fn_idx = order[cursor]
        cursor += 1
        # Prefer distinct classes per contract; allow repeats if needed.
        pool = [c for c in CLASS_NAMES if c not in used_classes] or CLASS_NAMES
        class_name = rng.choice(pool)
        used_classes.append(class_name)
        functions[fn_idx].update(BUG_CLASSES[class_name].plant)
        bugs.append((fn_idx, class_name))

    planted_fns = {fn for fn, _ in bugs}
    for _ in range(n_decoys):
        if cursor >= N_FUNCTIONS:
            break
        fn_idx = order[cursor]
        cursor += 1
        class_name = rng.choice(CLASS_NAMES)
        functions[fn_idx].update(BUG_CLASSES[class_name].decoy)

    # Consistency repair: no accidental full signatures outside planted bugs,
    # and a planted function matches only its own bug class (so flagging a
    # signature the agent can see is never an unfair false positive).
    planted_class = dict(bugs)
    for idx, fn in enumerate(functions):
        for bug in BUG_CLASSES.values():
            if planted_class.get(idx) == bug.name:
                continue
            if not bug.is_present(fn):
                continue
            if idx not in planted_class:
                pfeat, psafe = bug.protective
                fn[pfeat] = psafe
            else:
                own = BUG_CLASSES[planted_class[idx]]
                for feat, cond in bug.required.items():
                    if feat in own.required:
                        continue
                    # Break this condition without touching own signature.
                    fn[feat] = 0 if isinstance(cond, tuple) else 1 - cond
                    break

    return Contract(functions, sorted(bugs), difficulty, seed)
