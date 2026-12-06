"""Does the director learn as well from one reward per line as from one per bit?

Usage:
    python -m sim.evaluate_reward_unit

Exp 52 (D-143). The director picks one mode per bit and today updates once per bit with the bit's mean laugh
level / 3. A camera-based reward would arrive per line, so: same decision unit, same room, but five
`update` calls per bit, one per joke, each with that joke's level / 3. Arms, all LinUCB with the uniform prior and
the same contexts and environment seeds per seed (so every difference is paired):
  per_bit         today: one update with the bit's mean reward.
  per_line        five updates per bit, one per joke, alpha = BIT_REWARD_SD as today.
  per_line_alpha  as per_line, with alpha = BIT_REWARD_SD * sqrt(jokes_per_bit).
`random` is the floor; the oracle loses 0 by definition. Per-line decisions are out of scope (rejected in Exp 16).

alpha for per_line_alpha is a judgment call: BIT_REWARD_SD * sqrt(jokes_per_bit) = 0.15 * sqrt(5) = 0.34. The env
draws each joke's noise independently given the mode's mean, so one joke's reward is sqrt(5) noisier than the bit
mean. Checked once in the shipped room (1,500 shows, one context, random modes, residual from the exact expected
level): bit-reward sd 0.127, per-joke sd 0.285, ratio 2.24 = sqrt(5). The policy's 0.15 is the repo's rounded-up
figure, so 0.34 sits a little above the measured 0.285. Real jokes in one bit share more than the sim's do.

Gate, fixed before running: per-line is worth adopting if, at 5 shows, its paired change in laughs lost against
per_bit is negative by more than the CI half-width (the whole 95% CI below 0). The ceiling is per_bit's own
laughs lost at 5 shows. Writes reports/metrics/reward_unit.json (cached by params). Importable: run(), table(),
criteria().
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # parallel sims on the laptop OOM-crashed it; keep BLAS single-threaded

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sim.cache import run_or_load
from sim.env import AudienceEnv
from sim.evaluate_policies import CONTEXTS, ci
from sim.policies import BIT_REWARD_SD, LinUCB, Random, prior_means

ARMS = ("per_bit", "per_line", "per_line_alpha", "random")
HORIZONS = ((5, 1000), (30, 200), (300, 20))  # (shows, seeds)
WORKERS = 4


def make_policy(arm: str, env: AudienceEnv, seed: int):
    if arm == "random":
        return Random(env.n_modes, seed=seed)
    alpha = BIT_REWARD_SD * (np.sqrt(env.jokes_per_bit) if arm == "per_line_alpha" else 1.0)
    return LinUCB(prior_means(env, "uniform", seed=seed), alpha=alpha, seed=seed)


def career_unit(policy_for, n_shows: int, seed: int, per_line: bool, audience: dict | None = None):
    """`evaluate_policies.career`, except that with per_line the policy gets one update per joke, not one per bit.
    The next bit's obs is untouched: it still carries the bit's `last_reward` as the env makes it."""
    env = AudienceEnv(audience)
    policy = policy_for(env, seed)
    ctx_rng = np.random.default_rng(seed)
    laughs, lost = np.zeros(n_shows), np.zeros(n_shows)
    for s in range(n_shows):
        obs = env.reset(CONTEXTS[ctx_rng.integers(len(CONTEXTS))], seed=seed * 100_000 + s)
        done = False
        while not done:
            a = policy.act(obs)
            nxt, r, done, info = env.step(a)
            if per_line:
                for level in info["levels"]:
                    policy.update(obs, a, level / 3)
            else:
                policy.update(obs, a, r)
            obs = nxt
            laughs[s] += sum(info["levels"])
            lost[s] += info["regret"] * 3 * env.jokes_per_bit
    return laughs, lost


def _job(args):
    arm, shows, seed = args
    return career_unit(lambda env, s: make_policy(arm, env, s), shows, seed, per_line=arm.startswith("per_line"))


def paired(lost_a: np.ndarray, lost_b: np.ndarray) -> tuple[float, float]:
    """Mean and 95% half-width of a - b, one difference per seed."""
    return ci(lost_a - lost_b)


def horizon(shows: int, seeds: int, pool) -> dict:
    lost, laughs = {}, {}
    for arm in ARMS:
        out = list(pool.map(_job, [(arm, shows, s) for s in range(seeds)], chunksize=20))
        laughs[arm] = np.stack([o[0] for o in out])
        lost[arm] = np.stack([o[1] for o in out])
    res = {"arms": {arm: {"lost": ci(lost[arm].sum(1)), "laughs_per_show": ci(laughs[arm].mean(1)),
                          "lost_curve": [round(v, 2) for v in lost[arm].cumsum(1).mean(0)]} for arm in ARMS},
           "diff": {}}
    for arm in ("per_line", "per_line_alpha"):
        res["diff"][arm] = {"lost": paired(lost[arm].sum(1), lost["per_bit"].sum(1)),
                            "laughs_per_show": paired(laughs[arm].mean(1), laughs["per_bit"].mean(1))}
    res["oracle_lost"] = 0.0
    return res


def run(horizons: list = [list(h) for h in HORIZONS]) -> dict:
    out = {"horizons": {}}
    with ProcessPoolExecutor(WORKERS) as pool:
        for shows, seeds in horizons:
            out["horizons"][str(shows)] = {"seeds": seeds, **horizon(shows, seeds, pool)}
            print(shows, flush=True)
    out["criteria"] = criteria(out)
    return out


def criteria(res: dict) -> dict:
    """An arm is worth adopting if, at 5 shows, its paired change in laughs lost is below zero by more than the half-width."""
    five = res["horizons"]["5"]
    rows = {}
    for arm, d in five["diff"].items():
        mean, half = d["lost"]
        rows[arm] = {"mean": mean, "half": half, "adopt": bool(mean < -half)}
    return {"ceiling": five["arms"]["per_bit"]["lost"][0], "arms": rows,
            "adopt_any": any(r["adopt"] for r in rows.values())}


def table(res: dict) -> str:
    out = ["| Shows | Seeds | Arm | Laughs lost vs oracle | Laughs per show | Change in laughs lost vs per_bit (paired, 95% CI) |",
           "|---|---|---|---|---|---|"]
    for shows, h in res["horizons"].items():
        for arm, r in h["arms"].items():
            d = h["diff"].get(arm)
            diff = f"{d['lost'][0]:+.1f} ± {d['lost'][1]:.1f}" if d else "–"
            out.append(f"| {shows} | {h['seeds']} | {arm} | {r['lost'][0]:.1f} ± {r['lost'][1]:.1f} | "
                       f"{r['laughs_per_show'][0]:.2f} ± {r['laughs_per_show'][1]:.2f} | {diff} |")
        out.append(f"| {shows} | {h['seeds']} | oracle | 0 | – | – |")
    return "\n".join(out)


if __name__ == "__main__":
    res = run_or_load("reward_unit", run, horizons=[list(h) for h in HORIZONS])
    print(table(res))
    print(res["criteria"])
