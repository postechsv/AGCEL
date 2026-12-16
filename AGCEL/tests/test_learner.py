"""Invariant tests of DQNLearner and its replay buffer on the toy module (expected values by hand; see toyenv.py)."""
import inspect, random, unittest
import torch
import torch.nn as nn
import toyenv as T
import AGCEL.DQNLearning as DL
from AGCEL.DQNLearning import PrioritizedReplayBuffer


class Const(nn.Module):
    """a network whose output is the same vector for every input (one parameter per output)"""
    def __init__(self, values):
        super().__init__()
        self.v = nn.Parameter(torch.tensor(values, dtype=torch.float32))
    def forward(self, x):
        return self.v.expand(x.shape[0], -1)


def capture_targets(d):
    """run one optimize_model and return (current Q, target) passed to the loss"""
    seen = {}
    orig = DL.F.smooth_l1_loss
    def loss(cur, tgt):
        seen['cur'], seen['tgt'] = cur.detach().clone(), tgt.detach().clone()
        return orig(cur, tgt)
    DL.F.smooth_l1_loss = loss
    try:
        d.optimize_model()
    finally:
        DL.F.smooth_l1_loss = orig
    return seen['cur'], seen['tgt']


class TestLearner(unittest.TestCase):
    def test_masked_bootstrap(self):
        """the bootstrap action at s' is the argmax over rules legal at s' only; done transitions do not bootstrap"""
        d = T.learner(batch_size=2, goal_ratio=0.0, replay_rng=random.Random(0))
        d.q_network = Const([10.0, 5.0, 1.0])        # largest output at r1, illegal at B
        d.target_network = Const([7.0, 3.0, 2.0])
        A, B = T.encode_name('A'), T.encode_name('B')
        for _ in range(2):
            d.replay_buffer.push(A, 0, 0.0, B, False, T.MASK['B'], False)
        _, tgt = capture_targets(d)
        self.assertTrue(torch.allclose(tgt, torch.tensor([0.95 * 2.0, 0.95 * 2.0])), tgt)
        d2 = T.learner(batch_size=2, goal_ratio=0.0, replay_rng=random.Random(0))
        d2.q_network = Const([10.0, 5.0, 1.0]); d2.target_network = Const([7.0, 3.0, 2.0])
        for _ in range(2):
            d2.replay_buffer.push(B, 2, 1.0, torch.zeros(4), True, None, False)
        _, tgt = capture_targets(d2)
        self.assertTrue(torch.equal(tgt, torch.tensor([1.0, 1.0])), tgt)

    def test_only_executed_rule_gets_gradient(self):
        """output-layer rows of rules not executed in the batch receive zero gradient from the loss"""
        d = T.learner(batch_size=4, goal_ratio=0.0, replay_rng=random.Random(0))
        A, B = T.encode_name('A'), T.encode_name('B')
        for a in (0, 0, 2, 2):
            d.replay_buffer.push(A if a == 0 else B, a, 0.0, B, False, T.MASK['B'], False)
        d.optimize_model()
        last = d.q_network.net[4]
        self.assertTrue(torch.all(last.weight.grad[1] == 0) and last.bias.grad[1] == 0)
        self.assertTrue(last.weight.grad[0].abs().sum() > 0 or last.bias.grad[0] != 0)

    def test_goal_share(self):
        """a batch holds min(floor(batch_size x goal_ratio), |goal buffer|) goal transitions; the documented fallback otherwise"""
        def fill(ng, nn_):
            b = PrioritizedReplayBuffer(10000, rng=random.Random(1))
            for j in range(ng): b.push(('g', j), 0, 1.0, None, True, None, True)
            for j in range(nn_): b.push(('n', j), 0, 0.0, None, False, None, False)
            return b
        for ng, nn_, ratio, bs, want in ((10, 100, 0.3, 64, 10), (50, 100, 0.3, 64, 19), (50, 100, 0.29, 100, None),
                                         (30, 200, 0.25, 64, 16)):
            b = fill(ng, nn_)
            if want is None:
                want = min(29, ng)   # floor(100 x 0.29) = 29
            if nn_ < bs - want:
                continue
            for _ in range(1000):
                batch = b.sample(bs, goal_ratio=ratio)
                self.assertEqual(len(batch), bs)
                self.assertEqual(sum(e.state[0] == 'g' for e in batch), want, (ng, nn_, ratio))
                self.assertEqual(len({e.state for e in batch}), bs)
        # (b) the non-goal buffer holds fewer than the rest: the goal share first, the rest drawn from the whole buffer
        b = fill(50, 20)
        for _ in range(1000):
            batch = b.sample(64, goal_ratio=0.3)
            self.assertTrue(all(e.state[0] == 'g' for e in batch[:19]))
            self.assertEqual(len({e.state for e in batch[19:]}), 45)
            self.assertEqual(len(batch), 64)
        # no goal transition yet, or fewer transitions than a batch: a uniform draw from the whole buffer
        self.assertEqual(len(fill(0, 100).sample(64, 0.3)), 64)
        self.assertEqual(len(fill(3, 10).sample(64, 0.3)), 13)
        # no importance weights: the loss takes only the current and target Q values
        src = inspect.getsource(DL.DQNLearner.optimize_model)
        self.assertIn('F.smooth_l1_loss(current_q_values, target_q_values)', src)
        self.assertNotIn('weight', src)

    def test_update_schedule(self):
        """optimizer steps every update_frequency env steps (once a batch exists), soft target updates every
        target_update_frequency env steps with tau, and a scheduler only under lr_schedule plateau"""
        for sched in ('plateau', 'none'):
            env = T.make_env(seed=5)
            d = T.learner(batch_size=8, update_frequency=4, target_update_frequency=50, tau=0.01, lr_schedule=sched,
                          behavior_epsilon=1.0, act_rng=random.Random(6), replay_rng=random.Random(7))
            self.assertEqual(d.scheduler is not None, sched == 'plateau')
            opt_at, tgt_at = [], []
            ostep = d.optimizer.step
            def step(*a, **k):
                opt_at.append(d.training_step); return ostep(*a, **k)
            d.optimizer.step = step
            utn = d.update_target_network
            def upd():
                tgt_at.append(d.training_step); return utn()
            d.update_target_network = upd
            n = 0
            while d.training_step < 400:
                d.train(env, 1, max_steps=300); n += 1
            T_ = d.training_step
            self.assertEqual(opt_at, [t for t in range(T_) if t % 4 == 0 and t + 1 >= 8])
            self.assertEqual(tgt_at, [t for t in range(T_) if t % 50 == 0])
        # one soft update: target = tau x online + (1 - tau) x target
        d = T.learner(tau=0.01)
        with torch.no_grad():
            for p in d.target_network.parameters(): p.add_(1.0)
        before = [p.detach().clone() for p in d.target_network.parameters()]
        online = [p.detach().clone() for p in d.q_network.parameters()]
        d.update_target_network()
        for b, o, a in zip(before, online, d.target_network.parameters()):
            self.assertTrue(torch.allclose(a, 0.01 * o + 0.99 * b, atol=1e-7))

    def test_value_depends_on_observation(self):
        """V depends only on the observation; per-obs ignores outputs of rules not legal for it; legal_any when unseen"""
        env = T.make_env()
        d = T.learner()
        d.q_network = Const([9.0, 4.0, 1.0])     # a large output at r1, which is not legal at B or C
        for k in ('A', 'B', 'C', 'D'):
            env.reset(to_state=T.term(k)); d._note_legal(env.get_obs(), env)
        V = d.get_value_function(readout='per-obs')
        Va = d.get_value_function(readout='all')
        env.reset(to_state=T.term('B')); ob = env.state
        env.reset(to_state=T.term('C')); oc = env.state
        self.assertEqual(V(ob), V(oc))
        self.assertEqual(V(ob), 1.0)
        self.assertEqual(Va(ob), 9.0)
        env.reset(to_state=T.term('D'))
        self.assertEqual(V(env.state), 0.0)            # seen only with no legal rule
        d2 = T.learner(); d2.q_network = Const([9.0, 4.0, 1.0])
        env.reset(to_state=T.term('B')); d2._note_legal(env.get_obs(), env)
        env.reset(to_state=T.term('A'))
        self.assertEqual(d2.get_value_function()(env.state), 1.0)   # unseen observation: legal_any = {r3}


if __name__ == '__main__':
    unittest.main()
