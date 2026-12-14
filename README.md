# BugHunt Gym — Smart-Contract Bug Hunting RL Environment

A reinforcement-learning environment where an agent audits generated smart
contracts for planted vulnerabilities. Pure Python 3 standard library, zero
external dependencies. Built by Prasad Nimmakayala (github.com/prasadreddys)
with AI assistance; originally designed for the HackerRank RL Gym Hackathon
2026 and released here as an open-source portfolio project.

## The task

Each episode is one generated smart contract: 8 functions, each described
by a 16-number feature vector (external calls, state writes after call,
access modifier present, reentrancy guard, oracle usage, etc. — see
`bug_catalogue.FEATURES`). Between 0 and 3 bugs are planted from an
8-class catalogue. The agent spends a limited action budget probing
functions and flagging suspected bugs, then submits.

Bug classes and severity weights: reentrancy 10, access_control 9,
delegatecall_misuse 9, oracle_manipulation 8, integer_overflow 6,
unchecked_call 5, frontrunning 4, zero_address 3.

## Interface

```python
from env import BugHuntEnv
env = BugHuntEnv(difficulty=2)      # 1 easy, 2 medium, 3 hard
obs = env.reset(seed=42)
obs, reward, done, info = env.step(("probe", 3))
obs, reward, done, info = env.step(("flag", 3, "reentrancy"))
obs, reward, done, info = env.step(("submit",))
```

Actions: `("probe", fn)`, `("flag", fn, class_name)`, `("submit",)`.
Each probe/flag costs 1 budget; the episode ends on submit or budget
exhaustion. Integer action encoding for RL wrappers is in `env.py`
(`encode_action` / `decode_action`, 73 actions).

Observation dict: `features` (8×16 matrix), `budget_left`,
`probe_signals` ({fn: {class: score}} for probed functions), `flags`,
`difficulty`.

## Reward design

- True positive flag: **+severity** of the bug class.
- False positive flag: **−4** (wrong function, or right function wrong
  class — both count; each function can be flagged once, duplicates −1).
- Probe: **−0.25**.
- Missed bugs: no direct penalty; the lost severity is the cost.

This makes precision/recall the core trade-off, as in real auditing:
flagging everything is catastrophic, flagging nothing scores exactly 0,
and beating 0 requires flagging only when evidence is strong.

## Difficulty tiers

| Tier | Bugs | Decoys | Feature noise | Probe noise σ | Budget |
|------|------|--------|---------------|---------------|--------|
| 1 | exactly 1 | 0 | 0 | 0.05 | 16 |
| 2 | 0–2 | 1–2 | 0.08 | 0.12 | 20 |
| 3 | 0–3 | 2–4 | 0.15 | 0.20 | 24 |

- **Decoys** are look-alike patterns with their protection present
  (e.g. external call + state write after, but reentrancy guard on).
- **Feature noise**: at tiers 2–3 the observed feature matrix is a noisy
  view of the truth (binary features flipped), fixed per episode. A
  decoy can therefore *look* like a planted bug in the observation.
- **Probes** return a noisy per-class suspicion signal computed from the
  *true* features, so probing is how the agent resolves observation
  uncertainty. Which function to probe next, and when to stop probing
  and flag, is the sequential decision problem.
- **Clean contracts** (0 bugs) occur at tiers 2–3 and punish
  trigger-happy flagging.

Generator guarantee: ground truth always matches true features. Every
planted bug shows its full signature, no unlabelled function forms a
full signature, and a planted function matches only its own class — so
a flag based on a visible signature is never an unfair false positive.
Generation is seeded and deterministic.

## Measured baselines (200 seeded episodes per cell, 5 Dec 2026)

`python3 baselines.py 200`

| Difficulty | Agent | Mean reward | Precision | Recall |
|---|---|---|---|---|
| 1 | random | −13.713 | 0.011 | 0.035 |
| 1 | greedy heuristic | +4.360 | 0.803 | 1.000 |
| 1 | oracle (upper bound) | +6.835 | 1.000 | 1.000 |
| 2 | random | −13.925 | 0.023 | 0.085 |
| 2 | greedy heuristic | −0.333 | 0.414 | 0.979 |
| 2 | oracle | +6.515 | 1.000 | 1.000 |
| 3 | random | −14.275 | 0.020 | 0.048 |
| 3 | greedy heuristic | −2.595 | 0.334 | 0.731 |
| 3 | oracle | +9.930 | 1.000 | 1.000 |

Skill gradient is clear at every tier. The greedy heuristic beats random
by a wide margin but stays below the flag-nothing score of 0 at tiers
2–3: its precision is not high enough for the −4 false-positive penalty.
A learned policy that probes more selectively and flags at higher
confidence has real headroom between greedy and oracle — that gap is
the benchmark.

## Anti-gaming (measured, 200 episodes per cell)

| Strategy | Tier 1 | Tier 2 | Tier 3 |
|---|---|---|---|
| Flag every function | −30.32 | −30.67 | −28.92 |
| Flag nothing | 0.00 | 0.00 | 0.00 |
| Probe everything, flag nothing | −2.00 | −2.00 | −2.00 |

No degenerate strategy scores well. Budget (16–24) is below the
probe+flag combination space, so brute-force enumeration cannot cover
the contract; clean contracts punish blanket flagging; severity weights
reward finding the dangerous bugs, not just any bug.

## Tests

`python3 -m unittest tests.test_gym -v` — 15 tests, all passing
(5 Dec 2026): generator determinism, seed diversity, planted bugs match
labels, no unlabelled signatures, bug counts per tier, feature schema,
observation shape stability, reward accounting (TP/FP/probe/duplicate),
wrong-class false positive, submit and budget termination, clean
contracts exist, action encoding round-trip, invalid input handling.

## Files

- `bug_catalogue.py` — feature schema, 8 bug classes, signatures,
  plant/decoy patterns, severity weights.
- `generator.py` — seeded contract generation, difficulty tiers,
  ground-truth consistency repair.
- `env.py` — environment, reward, probe signal model, action encoding.
- `baselines.py` — random / greedy / oracle agents and evaluation.
- `tests/test_gym.py` — test suite.

## What remains once the format email arrives

1. Wrapper: map `reset/step` and the observation dict onto the required
   SDK/interface; flatten observation if a fixed-size vector is required
   (features 8×16 + probe signals 8×8 + flags/budget — encoding is
   mechanical).
2. Confirm runtime limits (episode count, step timeout, language) and
   adjust `N_FUNCTIONS`/budget if needed.
3. Calibration pass with the real evaluation protocol: false-positive
   penalty vs severity scale, probe noise, tier mix. Current numbers
   leave greedy below 0 at tiers 2–3, which is intentional headroom but
   should be re-checked against however the platform scores agents.
4. Packaging: pin nothing (stdlib only), clean-room run, submission
   write-up with baseline table.
5. Optional if text observations are supported: code-as-text rendering
   of the same generated contracts as a harder tier. Not load-bearing.

## Measured baselines (14 Dec 2026, 50 episodes per cell, `python3 demo.py 50`)

| Difficulty | Agent | Mean reward | Precision | Recall |
|---|---|---|---|---|
| 1 | random | -14.550 | 0.000 | 0.000 |
| 1 | greedy heuristic | 4.110 | 0.794 | 1.000 |
| 1 | oracle (ceiling) | 6.640 | 1.000 | 1.000 |
| 2 | random | -13.910 | 0.034 | 0.133 |
| 2 | greedy heuristic | 0.940 | 0.478 | 0.978 |
| 2 | oracle (ceiling) | 6.360 | 1.000 | 1.000 |
| 3 | random | -14.900 | 0.017 | 0.052 |
| 3 | greedy heuristic | -4.160 | 0.288 | 0.759 |
| 3 | oracle (ceiling) | 7.880 | 1.000 | 1.000 |

The gap between random, heuristic and oracle at every tier is the learnable
signal: probing costs reward, false flags cost more, and severity-weighted
true finds pay. A trained agent has headroom above the heuristic at tiers 2-3.

## Quick start

- Tests: `python3 -m unittest discover -s tests` (22 tests)
- Demo: `python3 demo.py 50`
- Trainer interface: `wrapper.make_env(difficulty)` gives a flat 218-float
  observation and a 73-action discrete space with `action_mask()`.
