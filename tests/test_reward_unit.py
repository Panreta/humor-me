"""Exp 52: per-line updates. Short careers only."""
import numpy as np
import pytest

from sim.env import AudienceEnv
from sim.evaluate_policies import career
from sim.evaluate_reward_unit import career_unit, criteria, make_policy, paired
from sim.policies import LinUCB, prior_means


def _linucb(env, s):
    return make_policy("per_bit", env, s)


def test_per_bit_arm_reproduces_career_exactly():
    ref = career(lambda env, s: LinUCB(prior_means(env, "uniform", seed=s), seed=s), 3, 4)
    got = career_unit(_linucb, 3, 4, per_line=False)
    np.testing.assert_array_equal(ref[0], got[0])
    np.testing.assert_array_equal(ref[1], got[1])


class Spy:
    def __init__(self, inner):
        self.inner, self.calls, self.acts = inner, [], []

    def act(self, obs):
        self.acts.append(obs["t"])
        return self.inner.act(obs)

    def update(self, obs, a, r):
        self.calls.append((obs["t"], a, r))
        self.inner.update(obs, a, r)


def test_per_line_updates_once_per_joke_with_that_jokes_level():
    spies = []

    def make(env, s):
        spies.append(Spy(_linucb(env, s)))
        return spies[0]

    career_unit(make, 1, 2, per_line=True)
    spy, n = spies[0], AudienceEnv().jokes_per_bit
    assert len(spy.calls) == len(spy.acts) * n
    assert all(r in (0, 1 / 3, 2 / 3, 1) for _, _, r in spy.calls)
    for bit in range(len(spy.acts)):  # one decision per bit, so the n updates of a bit share obs and action
        chunk = spy.calls[bit * n:(bit + 1) * n]
        assert {t for t, _, _ in chunk} == {bit} and len({a for _, a, _ in chunk}) == 1


def test_arms_share_contexts_and_room_so_same_action_gives_same_levels():
    class Fixed:
        def act(self, obs):
            return 0

        def update(self, *_):
            pass

    a = career_unit(lambda e, s: Fixed(), 3, 7, per_line=False)
    b = career_unit(lambda e, s: Fixed(), 3, 7, per_line=True)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_per_line_alpha_scales_with_sqrt_jokes_and_plain_per_line_does_not():
    env = AudienceEnv()
    assert make_policy("per_line", env, 0).alpha == pytest.approx(make_policy("per_bit", env, 0).alpha)
    assert make_policy("per_line_alpha", env, 0).alpha == pytest.approx(
        make_policy("per_bit", env, 0).alpha * np.sqrt(env.jokes_per_bit))


def test_paired_difference_ci_hand_example():
    m, h = paired(np.array([1.0, 3.0, 5.0]), np.array([0.0, 1.0, 2.0]))  # differences 1, 2, 3
    assert m == pytest.approx(2.0)
    assert h == pytest.approx(1.96 * 1.0 / np.sqrt(3))


def _res(mean, half):
    return {"horizons": {"5": {"arms": {"per_bit": {"lost": [40.0, 1.0]}}, "diff": {"per_line": {"lost": [mean, half]}}}}}


def test_gate_needs_the_whole_ci_below_zero():
    assert criteria(_res(-2.0, 1.0))["adopt_any"]
    assert not criteria(_res(-1.0, 1.0))["adopt_any"]  # exactly touching zero is not enough
    assert not criteria(_res(-2.0, 3.0))["adopt_any"]
    assert criteria(_res(-2.0, 1.0))["ceiling"] == 40.0


def test_per_line_equals_per_bit_with_weaker_prior():
    # Jokes in a bit share features, so 5 per-line updates = one per-bit update counted 5x against the prior.
    from sim.policies import BIT_REWARD_SD
    k = AudienceEnv().jokes_per_bit
    for seed in range(2):
        for arm, alpha in (("per_line", BIT_REWARD_SD / np.sqrt(k)), ("per_line_alpha", BIT_REWARD_SD)):
            line = career_unit(lambda e, s: make_policy(arm, e, s), 10, seed, per_line=True)[1]
            bit = career_unit(lambda e, s: LinUCB(prior_means(e, "uniform", seed=s), alpha=alpha,
                                                  prior_strength=1 / k, seed=s), 10, seed, per_line=False)[1]
            np.testing.assert_allclose(line, bit)
