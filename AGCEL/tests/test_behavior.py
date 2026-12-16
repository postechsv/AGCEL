"""Invariant tests of the behavior policies: BonusMaxRL and WaypointRL tables against an independent implementation of
their updates on hand-written episodes, and the tie rule of the novelty-ground policy on the toy module."""
import random, unittest
import toyenv as T
from AGCEL.DQNLearning import BonusMaxPolicy, WaypointPolicy, NoveltyGroundPolicy

GAMMA, ALPHA = 0.95, 0.2


class P:
    """a term stand-in with a print"""
    def __init__(self, s): self.s = s
    def prettyPrint(self, _): return self.s


class Stub:
    """an environment stand-in: action mask of the current state; digest = the ground-state name"""
    def __init__(self): self.mask = []
    def action_mask(self): return self.mask
    def digest(self, g): return g


def obs(o, g): return {'state': P(o), 'G_state': g}

# episodes as (obs s, ground s, action, obs s', ground s', legal rules at s', done); stage(ground) for waypoint
EP1 = [('oA', 'A', 0, 'oM', 'B', [2], False), ('oM', 'B', 2, 'oG', 'G', [], True)]
EP2 = [('oA', 'A', 0, 'oM', 'C', [2], False), ('oM', 'C', 2, 'oD', 'D', [], True)]
EP3 = [('oA', 'A', 0, 'oM', 'B', [2], False)]                     # cut at the step limit
STAGE = {'A': 0, 'B': 1, 'C': 1, 'D': 0, 'G': 2}


def feed(pol, ep):
    env = Stub()
    for o, g, a, o2, g2, nxt, done in ep:
        env.mask = [1 if i in nxt else 0 for i in range(3)]
        pol.record(obs(o, g), a, obs(o2, g2), env, done)
    pol.end_episode()


def ref_bonusmax(eps, truncation):
    Q, V = {}, {}
    q = lambda s, a: Q.get((s, a), 1.0)
    for ep in eps:
        n = len(ep)
        for i in range(n - 1, -1, -1):
            s, _, a, s2, _, nxt, done = ep[i]
            V[(s, a)] = V.get((s, a), 0) + 1
            r = 1.0 / V[(s, a)]
            last = i == n - 1
            boot = (not last) or (truncation == 'bootstrap' and not done)
            target = max(r, GAMMA * max([q(s2, b) for b in nxt], default=0.0)) if boot else max(r, 0.0)
            Q[(s, a)] = (1 - ALPHA) * q(s, a) + ALPHA * target
    return Q, V


def ref_waypoint(eps, truncation, top=2):
    Q, V = {}, {}
    q = lambda p, s, a: Q.get((p, s, a), 1.0)
    for ep in eps:
        n = len(ep)
        hit = [i for i, x in enumerate(ep) if STAGE[x[4]] == top]
        istar = hit[0] if hit else None
        for i in range(n - 1, -1, -1):
            s, g, a, s2, g2, nxt, done = ep[i]
            p, p2 = STAGE[g], STAGE[g2]
            V[(p, s, a)] = V.get((p, s, a), 0) + 1
            r = 1.0 / V[(p, s, a)]
            if p == p2:
                boot = i < n - 1 or (truncation == 'bootstrap' and not done)
                target = max(r, GAMMA * max([q(p, s2, b) for b in nxt], default=0.0)) if boot else max(r, 0.0)
            else:
                prog = 2.0 if p2 > p else 0.0
                fin = 2.0 * GAMMA ** (istar - i) if istar is not None and istar >= i else 0.0
                target = max(r, GAMMA * (prog + fin))
            Q[(p, s, a)] = (1 - ALPHA) * q(p, s, a) + ALPHA * target
    return Q, V


class TestBehavior(unittest.TestCase):
    def test_bonusmax_updates(self):
        """BonusMaxPolicy tables equal the documented updates on hand-written episodes (both truncation rules)"""
        for tr in ('terminal', 'bootstrap'):
            pol = BonusMaxPolicy(1, truncation=tr)
            eps = [EP1, EP3, EP2, EP1, EP3]
            for ep in eps: feed(pol, ep)
            Q, V = ref_bonusmax(eps, tr)
            self.assertEqual(pol.V, V, tr)
            self.assertEqual(set(pol.Q), set(Q), tr)
            for k in Q: self.assertAlmostEqual(pol.Q[k], Q[k], delta=1e-12, msg=(tr, k))

    def test_waypoint_updates(self):
        """WaypointPolicy tables equal the documented updates on hand-written episodes (both truncation rules)"""
        for tr in ('terminal', 'bootstrap'):
            pol = WaypointPolicy(1, truncation=tr)
            pol.top = 2; pol.stage_of = dict(STAGE)
            eps = [EP1, EP3, EP2, EP1, EP3]
            for ep in eps: feed(pol, ep)
            Q, V = ref_waypoint(eps, tr)
            self.assertEqual(pol.V, V, tr)
            self.assertEqual(set(pol.Q), set(Q), tr)
            for k in Q: self.assertAlmostEqual(pol.Q[k], Q[k], delta=1e-12, msg=(tr, k))

    def test_waypoint_stage_from_model(self):
        """WaypointPolicy reads the stage from the model's goalProgress and goalMax"""
        env = T.make_env()
        pol = WaypointPolicy(1); pol.begin_episode(env)
        self.assertEqual(pol.top, 2)
        self.assertEqual({k: pol.stage(env, T.term(k)) for k in T.PRINTS}, STAGE)

    def test_novelty_ground_ties(self):
        """NoveltyGroundPolicy draws uniformly over (rule, successor entry) pairs with the smallest count: at A
        with no counts r1 has 3 of 4 pairs (B, B, C) and r2 1 (D); with N(B) = 1 the pairs are (r1, C) and (r2, D)"""
        env = T.make_env()
        pol = NoveltyGroundPolicy(1)
        offered = []
        class Rec:
            def choice(self, xs): offered.append(list(xs)); return xs[0]
        pol.rng = Rec()
        env.reset()
        pol.greedy(None, env, env.get_obs(), [0, 1])
        pairs = [(i, T.name_of(s)) for i, s in offered[-1]]
        self.assertEqual(sorted(pairs), [(0, 'B'), (0, 'B'), (0, 'C'), (1, 'D')])
        pol.N[env.digest(T.term('B'))] = 1
        pol.greedy(None, env, env.get_obs(), [0, 1])
        self.assertEqual(sorted((i, T.name_of(s)) for i, s in offered[-1]), [(0, 'C'), (1, 'D')])
        self.assertIsNone(env.next_successor)


if __name__ == '__main__':
    unittest.main()
