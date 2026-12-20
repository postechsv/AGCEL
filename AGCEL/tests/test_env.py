"""Invariant tests of MaudeEnv and of the episode loop on the toy module (expected values by hand; see toyenv.py)."""
import math, random, unittest
import toyenv as T
from AGCEL.MaudeEnv import MaudeEnv
from AGCEL.DQNLearning import make_behavior, StartPolicy


class RecordingEnv(MaudeEnv):
    """MaudeEnv that records every assignment of filter_successors and next_successor"""
    def __setattr__(self, k, v):
        if k in ('filter_successors', 'next_successor'):
            self.__dict__.setdefault('_assigned', []).append((k, v))
        object.__setattr__(self, k, v)


class TestEnvironment(unittest.TestCase):
    def test_is_done(self):
        """is_done(s) iff s is a goal state or no labeled rule applies; covers a goal, a dead end and ordinary states"""
        env = T.make_env()
        expected = {'A': False, 'B': False, 'C': False, 'D': True, 'G': True}
        for k, done in expected.items():
            env.reset(to_state=T.term(k))
            self.assertEqual(env.is_done(), done, k)
            self.assertEqual(env.success, k == 'G', k)
            self.assertEqual(env.curr_reward, 1.0 if k == 'G' else 0.0, k)

    def test_successor_lists(self):
        """the list step_indexed draws from equals G_state.apply(rule) as a multiset; labels of action terms equal the rule"""
        env = T.make_env()
        self.assertEqual(env.rules, T.RULES)
        expected = {('A', 0): ['B', 'B', 'C'], ('A', 1): ['D'], ('B', 2): ['G'], ('C', 2): ['D']}
        for k in T.PRINTS:
            env.reset(to_state=T.term(k))
            self.assertEqual(env.action_mask(), T.MASK[k], k)
            for i, lab in enumerate(env.rules):
                drawn = sorted(T.name_of(x) for x, a in env.nbrs if env._extract_label(a) == lab)
                applied = sorted(T.name_of(r) for r, *_ in env.G_state.apply(lab))
                self.assertEqual(drawn, applied, (k, lab))
                self.assertEqual(drawn, sorted(expected.get((k, i), [])), (k, lab))
            for x, a in env.nbrs:
                self.assertIn(env._extract_label(a), env.rules)
                self.assertTrue(a.prettyPrint(0).startswith("_`{_`}('" + env._extract_label(a) + ','), a.prettyPrint(0))

    def test_successor_draw_list(self):
        """the list step_indexed passes to env.rng.choice equals G_state.apply(rule) as a multiset, for every legal rule"""
        class Recorder:
            def __init__(self): self.r = random.Random(0); self.calls = []
            def choice(self, xs): self.calls.append(list(xs)); return self.r.choice(xs)
        env = T.make_env()
        checked = 0
        for k in T.PRINTS:
            env.reset(to_state=T.term(k))
            for i, on in enumerate(T.MASK[k]):
                if not on: continue
                env.reset(to_state=T.term(k))
                applied = sorted(T.name_of(r) for r, *_ in env.G_state.apply(env.rules[i]))
                env.rng = rec = Recorder()
                env.step_indexed(i)
                self.assertEqual(len(rec.calls), 1, (k, i))
                self.assertEqual(sorted(T.name_of(x) for x in rec.calls[0]), applied, (k, i))
                checked += 1
        self.assertEqual(checked, 4)

    def test_uniform_successor_draw(self):
        """rule r1 at A draws B with probability 2/3 (two entries of three); exact two-sided binomial test, p > 0.001"""
        env = T.make_env(seed=12345)
        n, k = 3000, 0
        for _ in range(n):
            env.reset()
            env.step_indexed(0)
            k += T.name_of(env.G_state) == 'B'
        p0 = 2 / 3
        lp = lambda j: math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(p0) + (n - j) * math.log(1 - p0)
        pk = [math.exp(lp(j)) for j in range(n + 1)]
        pval = sum(x for x in pk if x <= pk[k] * (1 + 1e-9))
        print(f'draws of r1 at A: {k} of {n} to B, two-sided exact binomial p = {pval:.6g}')
        self.assertGreater(pval, 0.001, (k, n, pval))

    def test_no_successor_choice_under_env(self):
        """under successor_choice env no behavior sets filter_successors or next_successor during training"""
        for name in ('none', 'filter', 'bonusmax', 'filter+bonusmax', 'bonusmax-ground', 'waypoint', 'novelty-ground'):
            env = T.make_env(seed=1, cls=RecordingEnv)
            env._assigned = []
            d = T.learner(behavior=make_behavior(name, 1), behavior_epsilon=0.05, act_rng=random.Random(2),
                          replay_rng=random.Random(3), batch_size=4, goal_ratio=0.3)
            d.train(env, 40, max_steps=300)
            bad = [(k, v) for k, v in env._assigned if (k == 'filter_successors' and v) or (k == 'next_successor' and v is not None)]
            self.assertEqual(bad, [], name)

    def test_stored_transitions(self):
        """every stored transition equals the tuple recomputed by hand along the executed trajectory"""
        env = T.make_env(seed=7)
        steps = []
        orig = env.step_indexed
        def step(i):
            s = T.name_of(env.G_state)
            out = orig(i)
            steps.append((s, i, T.name_of(env.G_state)))
            return out
        env.step_indexed = step
        d = T.learner(behavior_epsilon=1.0, act_rng=random.Random(8), replay_rng=random.Random(9), batch_size=4,
                      goal_ratio=0.3, buffer_size=100000)
        d.train(env, 60, max_steps=300)
        buf = list(d.replay_buffer.buffer)
        self.assertEqual(len(buf), len(steps))
        goal_ids = {id(e) for e in d.replay_buffer.goal_buffer}
        for e, (s, i, s2) in zip(buf, steps):
            done = s2 in ('D', 'G')
            self.assertTrue(e.state.equal(T.encode_name(s)))
            self.assertEqual(e.action, i)
            self.assertEqual(e.reward, 1.0 if s2 == 'G' else 0.0)
            self.assertTrue(e.next_state.equal(T.encode_name(s2) * 0 if done else T.encode_name(s2)))
            self.assertEqual(e.done, done)
            self.assertEqual(e.next_mask, None if done else T.MASK[s2])
            self.assertEqual(id(e) in goal_ids, s2 == 'G')

    def test_cut_is_not_terminal(self):
        """with dqn_max_steps 1 an episode that moves A to B ends by the cut, and its transition has done false"""
        env = T.make_env(seed=3)
        d = T.learner(behavior_epsilon=1.0, act_rng=random.Random(4), replay_rng=random.Random(5), batch_size=4)
        _, lengths = d.train(env, 30, max_steps=1)
        self.assertEqual(set(lengths), {1})
        cut = [e for e in d.replay_buffer.buffer if e.action == 0 and e.next_state.equal(T.encode_name('B'))]
        self.assertTrue(cut)
        for e in cut:
            self.assertFalse(e.done)
            self.assertEqual(e.next_mask, T.MASK['B'])

    def test_terminal_start(self):
        """an episode that starts in a goal state or a dead end stores no transition and takes 0 steps"""
        for k in ('G', 'D'):
            env = T.make_env(init=T.term(k).prettyPrint(0), seed=1)
            d = T.learner(behavior_epsilon=1.0, act_rng=random.Random(1), replay_rng=random.Random(1), batch_size=4)
            _, lengths = d.train(env, 5, max_steps=300)
            self.assertEqual(lengths, [0] * 5, k)
            self.assertEqual(len(d.replay_buffer), 0, k)

    def test_goal_with_rule_is_done(self):
        """G2 is a goal state at which r3 still applies and which A does not reach: is_done(G2) is true, and an episode
        starting at G2 stores no transition and takes 0 steps"""
        m = T.module()
        g2 = m.parseTerm('[g2 | nil]'); g2.reduce()
        self.assertTrue(list(g2.apply('r3')))
        seen, todo = set(), [T.term('A')]
        while todo:
            t = todo.pop(); p = t.prettyPrint(0)
            if p in seen: continue
            seen.add(p)
            for x, *_ in t.search(1, m.parseTerm('X:State'), depth=1):
                x.reduce(); todo.append(x)
        self.assertNotIn(g2.prettyPrint(0), seen)
        env = T.make_env()
        env.reset(to_state=g2)
        self.assertTrue(env.success)
        self.assertTrue(env.is_done())
        env = T.make_env(init='[g2 | nil]', seed=1)
        d = T.learner(behavior_epsilon=1.0, act_rng=random.Random(1), replay_rng=random.Random(1), batch_size=4)
        _, lengths = d.train(env, 5, max_steps=300)
        self.assertEqual(lengths, [0] * 5)
        self.assertEqual(len(d.replay_buffer), 0)

    def test_start_policy_observe(self):
        """StartPolicy.observe adds only new ground states that are neither goal states nor dead ends"""
        env = T.make_env()
        sp = StartPolicy(0.5, 1)
        for k in ('A', 'B', 'D', 'G', 'B', 'C', 'A'):
            env.reset(to_state=T.term(k))
            sp.observe(env)
        self.assertEqual([T.name_of(T.module().parseTerm(p)) for p in sp.archive], ['A', 'B', 'C'])
        self.assertEqual(sp.eligible, [0, 1, 2])


if __name__ == '__main__':
    unittest.main()
