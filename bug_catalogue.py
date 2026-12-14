"""Bug catalogue for the smart-contract bug-hunting gym.

Eight bug classes. Each class has:
- severity: reward weight when correctly flagged.
- required: feature conditions that together form the bug's observable
  signature. A value is either an exact required value, or ("min", n)
  meaning the feature must be >= n.
- plant: feature values the generator sets to create the bug.
- decoy: feature values that look like the bug but are safe (a protection
  is present). Decoys are the main source of false positives.
- protective: (feature, safe_value) — when present, the pattern is safe
  even if the rest of the signature matches.

All code and content written fresh for this hackathon.
"""

# Fixed feature schema: every function is a vector in this order.
FEATURES = [
    "external_calls",           # count of external calls
    "state_writes_after_call",  # 1 if state is written after an external call
    "access_modifier_present",  # 1 if caller restriction modifier present
    "uses_block_timestamp",     # 1 if logic depends on block.timestamp
    "arithmetic_unchecked",     # 1 if arithmetic is in an unchecked block
    "return_value_checked",     # 1 if external call return values are checked
    "delegatecall_present",     # 1 if delegatecall is used
    "oracle_price_used",        # 1 if an external price oracle is read
    "twap_or_staleness_check",  # 1 if oracle reads are TWAP/staleness guarded
    "zero_address_check",       # 1 if address inputs are zero-checked
    "reentrancy_guard",         # 1 if a reentrancy guard modifier is present
    "value_transfer",           # 1 if the function moves ETH/tokens out
    "admin_function",           # 1 if the function changes privileged state
    "user_input_address",       # 1 if caller supplies an address argument
    "slippage_protection",      # 1 if min-output / deadline protection present
    "state_writes_total",       # count of state writes
]

FEATURE_INDEX = {name: i for i, name in enumerate(FEATURES)}


class BugClass:
    def __init__(self, name, severity, required, plant, decoy, protective, summary):
        self.name = name
        self.severity = severity
        self.required = required
        self.plant = plant
        self.decoy = decoy
        self.protective = protective
        self.summary = summary

    def signature_match(self, features):
        """Fraction of required conditions met, 0.0-1.0.

        If the protective feature holds its safe value, the pattern is
        safe and the match is capped below 1.0 (it can look suspicious
        but is never a full signature).
        """
        met = 0
        for feat, cond in self.required.items():
            value = features.get(feat, 0)
            if isinstance(cond, tuple):  # ("min", n)
                if value >= cond[1]:
                    met += 1
            elif value == cond:
                met += 1
        score = met / len(self.required)
        pfeat, psafe = self.protective
        if features.get(pfeat, 0) == psafe:
            # Protection present: pattern reads as guarded, not as a bug.
            score *= 0.6
        return score

    def is_present(self, features):
        """True if the full signature holds and no protection negates it."""
        pfeat, psafe = self.protective
        if features.get(pfeat, 0) == psafe:
            return False
        for feat, cond in self.required.items():
            value = features.get(feat, 0)
            if isinstance(cond, tuple):
                if value < cond[1]:
                    return False
            elif value != cond:
                return False
        return True


BUG_CLASSES = {
    "reentrancy": BugClass(
        name="reentrancy",
        severity=10,
        required={"external_calls": ("min", 1), "state_writes_after_call": 1,
                  "reentrancy_guard": 0},
        plant={"external_calls": 2, "state_writes_after_call": 1,
               "reentrancy_guard": 0, "value_transfer": 1},
        decoy={"external_calls": 2, "state_writes_after_call": 1,
               "reentrancy_guard": 1, "value_transfer": 1},
        protective=("reentrancy_guard", 1),
        summary="External call before state update, no reentrancy guard.",
    ),
    "access_control": BugClass(
        name="access_control",
        severity=9,
        required={"admin_function": 1, "access_modifier_present": 0},
        plant={"admin_function": 1, "access_modifier_present": 0},
        decoy={"admin_function": 1, "access_modifier_present": 1},
        protective=("access_modifier_present", 1),
        summary="Privileged function callable by anyone.",
    ),
    "delegatecall_misuse": BugClass(
        name="delegatecall_misuse",
        severity=9,
        required={"delegatecall_present": 1, "user_input_address": 1},
        plant={"delegatecall_present": 1, "user_input_address": 1,
               "zero_address_check": 0},
        decoy={"delegatecall_present": 1, "user_input_address": 0},
        protective=("user_input_address", 0),
        summary="Delegatecall to a caller-supplied target address.",
    ),
    "oracle_manipulation": BugClass(
        name="oracle_manipulation",
        severity=8,
        required={"oracle_price_used": 1, "twap_or_staleness_check": 0},
        plant={"oracle_price_used": 1, "twap_or_staleness_check": 0,
               "value_transfer": 1},
        decoy={"oracle_price_used": 1, "twap_or_staleness_check": 1},
        protective=("twap_or_staleness_check", 1),
        summary="Spot oracle price trusted with no TWAP or staleness check.",
    ),
    "integer_overflow": BugClass(
        name="integer_overflow",
        severity=6,
        required={"arithmetic_unchecked": 1, "state_writes_total": ("min", 2)},
        plant={"arithmetic_unchecked": 1, "state_writes_total": 3},
        decoy={"arithmetic_unchecked": 0, "state_writes_total": 4},
        protective=("arithmetic_unchecked", 0),
        summary="Unchecked arithmetic feeding multiple state writes.",
    ),
    "unchecked_call": BugClass(
        name="unchecked_call",
        severity=5,
        required={"external_calls": ("min", 1), "return_value_checked": 0},
        plant={"external_calls": 1, "return_value_checked": 0,
               "value_transfer": 1},
        decoy={"external_calls": 2, "return_value_checked": 1},
        protective=("return_value_checked", 1),
        summary="External call return value ignored.",
    ),
    "frontrunning": BugClass(
        name="frontrunning",
        severity=4,
        required={"value_transfer": 1, "slippage_protection": 0,
                  "uses_block_timestamp": 1},
        plant={"value_transfer": 1, "slippage_protection": 0,
               "uses_block_timestamp": 1},
        decoy={"value_transfer": 1, "slippage_protection": 1,
               "uses_block_timestamp": 1},
        protective=("slippage_protection", 1),
        summary="Value-moving swap with no slippage/deadline protection.",
    ),
    "zero_address": BugClass(
        name="zero_address",
        severity=3,
        required={"user_input_address": 1, "zero_address_check": 0,
                  "state_writes_total": ("min", 1)},
        plant={"user_input_address": 1, "zero_address_check": 0,
               "state_writes_total": 2},
        decoy={"user_input_address": 1, "zero_address_check": 1,
               "state_writes_total": 2},
        protective=("zero_address_check", 1),
        summary="Caller-supplied address stored without zero check.",
    ),
}

CLASS_NAMES = list(BUG_CLASSES.keys())
