import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import deque, namedtuple
import datetime
from typing import Dict, Optional, Callable
from AGCEL.MaudeEnv import *

# next_mask: legal-action mask of next_state (None = all actions), used to restrict the
# bootstrap max to rules applicable there
Experience = namedtuple('Experience',
                        ['state', 'action', 'reward', 'next_state', 'done', 'next_mask'],
                        defaults=(None,))

# how the search value is read from the network outputs (get_value_function)
READOUTS = ('per-obs', 'all')

class ReplayBuffer:
    def __init__(self, capacity: int = 10000, rng=random):
        self.buffer = deque(maxlen=capacity)
        self.rng = rng   # generator of the samples (default: the random module)

    def push(self, state, action, reward, next_state, done, next_mask=None, success=False):
        self.buffer.append(Experience(state, action, reward, next_state, done, next_mask))

    def sample(self, batch_size: int):
        return [self.buffer[i] for i in self.rng.sample(range(len(self.buffer)), batch_size)]

    def __len__(self):
        return len(self.buffer)

class PrioritizedReplayBuffer:
    """
    replay buffer that separates goal/non-goal buffer
    that ensures goal experiences are sampled frequently (above certain ratio)
    rng: the generator of the samples (default: the random module)

    Goal transitions are oversampled up to goal_ratio of a batch, without importance weights. This is
    deliberate: it keeps sparse goal rewards visible in the updates. Under aliased observations the
    replay distribution, not the visit distribution, defines what Q converges to; the value is used to
    rank states, not as a calibrated estimate.
    """

    def __init__(self, capacity: int = 10000, rng=random):
        self.rng = rng
        self.buffer = deque(maxlen=capacity)
        self.goal_buffer = deque(maxlen=capacity)
        self.non_goal_buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done, next_mask=None, success=False):
        """success: the transition entered a goal state; it decides the goal buffer"""
        exp = Experience(state, action, reward, next_state, done, next_mask)
        self.buffer.append(exp)
        if success:
            self.goal_buffer.append(exp)
        else:
            self.non_goal_buffer.append(exp)

    def _draw(self, buf, k):
        """k distinct entries of buf drawn by index: the same random numbers and entries as
        rng.sample(list(buf), k), without copying the buffer"""
        return [buf[i] for i in self.rng.sample(range(len(buf)), k)]

    def sample(self, batch_size: int, goal_ratio: float = 0.2):
        """
        sample batch with goal_ratio of goal experiences: min(floor(batch_size * goal_ratio), goal buffer size)
        goal transitions and the rest from the non-goal buffer.
        Current behavior, not a decided design: while the non-goal buffer holds fewer transitions than the
        rest, the rest is drawn from the whole buffer, goal transitions included, so a batch early in
        training can hold more goal samples than the goal share; with no goal transition yet, or fewer
        transitions than batch_size, the batch is a uniform draw from the whole buffer.
        """
        if len(self.goal_buffer) == 0 or len(self.buffer) < batch_size:
            return self._draw(self.buffer, min(batch_size, len(self.buffer)))

        # floor(batch_size * goal_ratio) without floating-point loss (100 * 0.29 is 28.999999999999996 in floating point)
        n_goal = min(int(batch_size * goal_ratio + 1e-9), len(self.goal_buffer))
        n_normal = batch_size - n_goal

        goal_samples = self._draw(self.goal_buffer, n_goal)
        if len(self.non_goal_buffer) >= n_normal:
            normal_samples = self._draw(self.non_goal_buffer, n_normal)
        else:
            normal_samples = self._draw(self.buffer, n_normal)

        return goal_samples + normal_samples
    
    def __len__(self):
        return len(self.buffer)

class DQN(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
    
    def forward(self, x):
        return self.net(x)

class BehaviorPolicy:
    """exploration during training: replaces only the greedy branch of epsilon-greedy and may
    narrow the candidate rules of both branches. A policy chooses rule indices only.
    successor_choice (set by DQNLearner): "env" (default) leaves the successor of the chosen rule
    to the environment's uniform draw, so the transitions stored for the value learner follow the
    model's P(s'|s,a); "policy" lets filter and novelty-ground choose or narrow the successor as
    well (the behavior of earlier versions, kept to reproduce their runs).
    name "none": the plain epsilon-greedy of DQNLearner.select_action."""
    name = 'none'
    filter = False
    successor_choice = 'env'

    def policy_successor(self):
        """whether this policy may choose or narrow the successor drawn for its rule"""
        return self.successor_choice == 'policy'

    def params(self):
        return {}

    def candidates(self, env, legal):
        """the rules both branches choose from; the env's legal mask is what the buffer stores"""
        if self.filter:
            fresh = env.fresh_rules()
            cand = [i for i in legal if i in fresh]
            return cand or legal
        return legal

    def greedy(self, learner, env, obs, cand):
        """the greedy choice among cand: the q_network argmax unless a policy overrides it"""
        return learner.greedy_action(obs, cand)

    def begin_episode(self, env):
        pass

    def record(self, obs, action, next_obs, env, done):
        pass

    def end_episode(self):
        pass

    def stats(self):
        """counters of the policy recorded with the run (none by default)"""
        return None


class FilterPolicy(BehaviorPolicy):
    """candidates: legal rules with a successor not visited in this episode (all legal rules if
    none). With successor_choice "env" the environment then draws the successor of the chosen rule
    uniformly among all of its successors; with "policy" it draws among the unvisited ones."""
    name = 'filter'
    filter = True

    def begin_episode(self, env):
        env.filter_successors = self.policy_successor()


class BonusMaxPolicy(BehaviorPolicy):
    """tabular BonusMaxRL (Borgarelli et al., OOPSLA 2024, Algorithm 2), keyed by
    (observation print, rule index), or with key "ground" by (ground-state digest, rule index):
    Q = 1 and V = 0 initially; the greedy branch takes the argmax of Q over the candidates, ties
    broken uniformly by a generator of its own. At the end of an episode the trace is processed
    backwards: t = V(s, a) + 1, V(s, a) = t, r = 1 / t,
    Q(s, a) = (1 - alpha) Q(s, a) + alpha max(r, gamma max_a' Q(s', a')) with a' over the rules
    applicable in s'. The last transition of an episode uses max(r, 0) with truncation "terminal"
    (Algorithm 2 as written); with truncation "bootstrap" only when the episode ended at a goal
    state or a dead end, and an episode cut at the step limit bootstraps from s' as every other
    transition does. Every action taken is counted, whichever branch chose it."""
    name = 'bonusmax'

    def __init__(self, seed, alpha=0.2, gamma=0.95, filter=False, truncation='terminal', key='obs'):
        if truncation not in ('terminal', 'bootstrap'):
            raise ValueError(f'unknown truncation rule {truncation!r}')
        if key not in ('obs', 'ground'):
            raise ValueError(f'unknown table key {key!r}')
        self.alpha, self.gamma, self.filter = alpha, gamma, filter
        self.truncation, self.key = truncation, key
        self.seed = seed
        self.rng = random.Random(f'bonusmax/{seed}')
        self.Q, self.V = {}, {}
        self.trace = []
        if filter:
            self.name = 'filter+bonusmax'
        if key == 'ground':
            self.name = 'bonusmax-ground'

    def params(self):
        return dict(alpha=self.alpha, gamma=self.gamma, q_init=1.0, rng=f'random.Random("bonusmax/{self.seed}")',
                    truncation=self.truncation, key=self.key)

    def begin_episode(self, env):
        env.filter_successors = self.filter and self.policy_successor()
        self.trace = []

    def q(self, s, a):
        return self.Q.get((s, a), 1.0)

    def state_key(self, env, o):
        """the table key of a state: its observation print, or the digest of its ground state"""
        return env.digest(o['G_state']) if self.key == 'ground' else o['state'].prettyPrint(0)

    def greedy(self, learner, env, obs, cand):
        s = self.state_key(env, obs)
        vals = [self.q(s, a) for a in cand]
        top = max(vals)
        return self.rng.choice([a for a, v in zip(cand, vals) if v == top])

    def record(self, obs, action, next_obs, env, done):
        nxt = [i for i, on in enumerate(env.action_mask()) if on] if not done else []
        self.trace.append((self.state_key(env, obs), action, self.state_key(env, next_obs), nxt, done))

    def bootstrap_last(self):
        """whether the last transition of the trace bootstraps from its s'"""
        return self.truncation == 'bootstrap' and not self.trace[-1][4]

    def end_episode(self):
        n = len(self.trace)
        boot_last = n > 0 and self.bootstrap_last()
        for i in range(n - 1, -1, -1):
            s, a, s2, nxt, _ = self.trace[i]
            t = self.V.get((s, a), 0) + 1
            self.V[(s, a)] = t
            r = 1.0 / t
            if i < n - 1 or boot_last:
                target = max(r, self.gamma * max((self.q(s2, b) for b in nxt), default=0.0))
            else:
                target = max(r, 0.0)
            self.Q[(s, a)] = (1 - self.alpha) * self.q(s, a) + self.alpha * target
        self.trace = []

    def table_size(self):
        return len(self.V)


class WaypointPolicy(BehaviorPolicy):
    """tabular WaypointRL (Borgarelli et al., OOPSLA 2024, Algorithms 3-4) with the stage of a ground
    state p(s) = goalProgress(s) of the model (0 .. goalMax; goalMax is the goal) as the active
    predicate. Tables Q_p and V_p for every stage below goalMax, keyed by (observation print, rule
    index); Q = 1, V = 0 initially; the greedy branch takes the argmax of Q_{p(s)} over the
    candidates, ties broken by a generator of its own; oneTime is false. At the end of an episode the
    trace (s, a, s', p, p') is processed backwards: t = V_p(s, a) + 1, V_p(s, a) = t, explR = 1 / t;
    if p = p' the BonusMaxRL update within Q_p (the last transition as by the truncation rule);
    otherwise progR = 2 if p' > p else 0, finalR = 2 gamma^(i* - i) if the episode entered the goal
    at transition i* >= i else 0, and Q_p(s, a) = (1 - alpha) Q_p(s, a) + alpha max(explR, gamma (progR + finalR)).
    The goal ends an episode, so reaching the final predicate is the transition into the goal and the
    goal stage never chooses an action."""
    name = 'waypoint'

    def __init__(self, seed, alpha=0.2, gamma=0.95, truncation='bootstrap'):
        if truncation not in ('terminal', 'bootstrap'):
            raise ValueError(f'unknown truncation rule {truncation!r}')
        self.alpha, self.gamma, self.truncation, self.seed = alpha, gamma, truncation, seed
        self.rng = random.Random(f'waypoint/{seed}')
        self.Q, self.V = {}, {}
        self.trace, self.stage_of, self.top = [], {}, None
        self.transitions = {}   # (p, p') -> number of training transitions

    def params(self):
        return dict(alpha=self.alpha, gamma=self.gamma, q_init=1.0, rng=f'random.Random("waypoint/{self.seed}")',
                    truncation=self.truncation, key='obs', stage='goalProgress', goal_stage=self.top,
                    prog_reward=2.0, final_reward=2.0, one_time=False)

    def stage(self, env, g):
        """goalProgress of the ground state g, cached by its digest"""
        d = env.digest(g)
        p = self.stage_of.get(d)
        if p is None:
            t = env.m.parseTerm(f'goalProgress({g.prettyPrint(0)})')
            t.reduce()
            p = self.stage_of[d] = t.toInt()
        return p

    def begin_episode(self, env):
        if self.top is None:
            t = env.m.parseTerm('goalMax')
            if t is None or env.m.parseTerm('goalProgress(init)') is None:
                raise ValueError('waypoint: the module does not define goalProgress and goalMax')
            t.reduce()
            self.top = t.toInt()
        env.filter_successors = False
        self.trace = []

    def q(self, p, s, a):
        return self.Q.get((p, s, a), 1.0)

    def greedy(self, learner, env, obs, cand):
        p, s = self.stage(env, obs['G_state']), obs['state'].prettyPrint(0)
        vals = [self.q(p, s, a) for a in cand]
        top = max(vals)
        return self.rng.choice([a for a, v in zip(cand, vals) if v == top])

    def record(self, obs, action, next_obs, env, done):
        nxt = [i for i, on in enumerate(env.action_mask()) if on] if not done else []
        p, p2 = self.stage(env, obs['G_state']), self.stage(env, next_obs['G_state'])
        self.transitions[(p, p2)] = self.transitions.get((p, p2), 0) + 1
        self.trace.append((obs['state'].prettyPrint(0), action, next_obs['state'].prettyPrint(0), p, p2, nxt, done))

    def end_episode(self):
        n = len(self.trace)
        reached = next((i for i, x in enumerate(self.trace) if x[4] == self.top), None)
        boot_last = n > 0 and self.truncation == 'bootstrap' and not self.trace[-1][6]
        for i in range(n - 1, -1, -1):
            s, a, s2, p, p2, nxt, _ = self.trace[i]
            t = self.V.get((p, s, a), 0) + 1
            self.V[(p, s, a)] = t
            r = 1.0 / t
            if p == p2:
                if i < n - 1 or boot_last:
                    target = max(r, self.gamma * max((self.q(p, s2, b) for b in nxt), default=0.0))
                else:
                    target = max(r, 0.0)
            else:
                prog = 2.0 if p2 > p else 0.0
                final = 2.0 * self.gamma ** (reached - i) if reached is not None and i <= reached else 0.0
                target = max(r, self.gamma * (prog + final))
            self.Q[(p, s, a)] = (1 - self.alpha) * self.q(p, s, a) + self.alpha * target
        self.trace = []

    def table_size(self):
        return {str(p): sum(1 for k in self.V if k[0] == p) for p in sorted({k[0] for k in self.V})}

    def stats(self):
        return {f'{p}->{q}': c for (p, q), c in sorted(self.transitions.items())}


class NoveltyGroundPolicy(BehaviorPolicy):
    """diagnostic, not a method: global counts N(g) of the ground-state digests entered in training
    (the initial state of every episode included); the greedy branch picks, among the successors
    listed for the candidate rules, one with the smallest N (ties broken by a generator of its own)
    and returns the index of its rule. With successor_choice "env" the environment then draws the
    successor of that rule uniformly; with "policy" it steps to the picked successor
    (MaudeEnv.next_successor). The epsilon branch is unchanged.
    The draw is uniform over (rule, successor entry) pairs whose successor has the smallest N, so a rule
    that lists more such entries (several matches, or the same state more than once) is more likely to be
    returned; accepted for a diagnostic policy."""
    name = 'novelty-ground'

    def __init__(self, seed):
        self.seed = seed
        self.rng = random.Random(f'novelty/{seed}')
        self.N = {}

    def params(self):
        return dict(rng=f'random.Random("novelty/{self.seed}")', count='ground-state digests entered in training')

    def begin_episode(self, env):
        env.filter_successors = False
        d = env.digest(env.G_state)
        self.N[d] = self.N.get(d, 0) + 1

    def greedy(self, learner, env, obs, cand):
        by_label = {}
        for i in cand:
            by_label.setdefault(env.rules[i], i)   # a label's first candidate index (labels may repeat)
        succ = [(by_label[lab], s) for s, a in env.nbrs for lab in (env._extract_label(a),) if lab in by_label]
        if not succ:   # no successor listed for the candidates: the env draws as for the epsilon branch
            return self.rng.choice(cand)
        counts = [self.N.get(env.digest(s), 0) for _, s in succ]
        low = min(counts)
        i, s = self.rng.choice([x for x, c in zip(succ, counts) if c == low])
        if self.policy_successor():
            env.next_successor = s
        return i

    def record(self, obs, action, next_obs, env, done):
        d = env.digest(env.G_state)
        self.N[d] = self.N.get(d, 0) + 1

    def table_size(self):
        return len(self.N)


def make_behavior(name, seed, truncation=None):
    """behavior policy by name: none | filter | bonusmax | filter+bonusmax | bonusmax-ground | waypoint |
    novelty-ground; truncation (terminal | bootstrap) is the last-transition rule of the tabular ones,
    passed only when given (None: each policy's own default, terminal for BonusMaxRL, bootstrap for WaypointRL)"""
    rule = {} if truncation is None else dict(truncation=truncation)
    if name == 'none':
        return BehaviorPolicy()
    if name == 'filter':
        return FilterPolicy()
    if name in ('bonusmax', 'filter+bonusmax', 'bonusmax-ground'):
        return BonusMaxPolicy(seed, filter=name == 'filter+bonusmax', key='ground' if name == 'bonusmax-ground' else 'obs',
                              **rule)
    if name == 'waypoint':
        return WaypointPolicy(seed, **rule)
    if name == 'novelty-ground':
        return NoveltyGroundPolicy(seed)
    raise ValueError(f'unknown behavior policy {name!r}')


class StartPolicy:
    """where a training episode starts (exploration side: it changes only the episode starts).
    observe(env) after every ground state entered in training: a new digest that is neither a goal state nor a
    dead end is added to the archive (its print), and marked eligible when keep is None or keep(env, digest).
    choose(env) at every episode start: with an empty eligible set the start is init (no random number);
    otherwise with probability p a uniform eligible entry (reduced), else init. Own generator
    random.Random("start/<seed>")."""

    def __init__(self, p, seed, keep=None, name='archive'):
        self.p, self.seed, self.keep, self.name = p, seed, keep, name
        self.rng = random.Random(f'start/{seed}')
        self.seen, self.archive, self.eligible = set(), [], []
        self.ep_start, self.ep_archive, self.ep_eligible = [], [], []

    def observe(self, env):
        if env.success or not env.nbrs:
            return
        d = env.digest(env.G_state)
        if d in self.seen:
            return
        self.seen.add(d)
        self.archive.append(env.G_state.prettyPrint(0))
        if self.keep is None or self.keep(env, d):
            self.eligible.append(len(self.archive) - 1)

    def choose(self, env):
        self.ep_archive.append(len(self.archive)); self.ep_eligible.append(len(self.eligible))
        if not self.eligible or self.rng.random() >= self.p:
            self.ep_start.append(0)
            return None
        t = env.m.parseTerm(self.archive[self.eligible[self.rng.randrange(len(self.eligible))]])
        t.reduce()
        self.ep_start.append(1)
        return t

    def params(self):
        return dict(name=self.name, p=self.p, rng=f'random.Random("start/{self.seed}")', filter=self.keep is not None)


class DQNLearner:
    """
    Double DQN over rule-index actions, with masked bootstrap targets.

    Random streams: act_rng (action selection and its epsilon test) and replay_rng (replay samples)
    default to the random module, which MaudeEnv also uses for successor draws by default. This shared
    mode is the default so that past runs reproduce. Giving each of them, and MaudeEnv.rng, a generator
    of its own separates successor draws, action selection and replay, so that learner settings do not
    change the trajectory when the action rule does not depend on Q.

    Legal sets: the training target takes the max over the rules legal in the next state (its action
    mask); the per-obs readout of get_value_function takes the max over the rules seen legal for the
    observation in training. Both read only outputs that training has updated.
    """
    def __init__(self,
                 state_encoder: Callable,
                 input_dim: int,
                 num_actions: int,
                 learning_rate: float = 5e-4,
                 gamma: float = 0.95,
                 tau: float = 0.01,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05,
                 epsilon_decay: float = 0.0005,
                 batch_size: int = 64,
                 update_frequency: int = 4,
                 target_update_frequency: int = 50,
                 goal_ratio: float = 0.2,
                 buffer_size: int = 10000,
                 device: Optional[str] = None,
                 behavior: Optional[BehaviorPolicy] = None,
                 behavior_epsilon: Optional[float] = None,
                 act_rng=None,
                 replay_rng=None,
                 lr_schedule: str = 'plateau',
                 successor_choice: str = 'env'):
        
        self.state_encoder = state_encoder
        self.input_dim = input_dim
        self.num_actions = num_actions

        # detect device
        if device is None:
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        
        # double DQN structure: q_network (online), target_network (moving copy)
        self.q_network = DQN(input_dim, num_actions).to(self.device)
        self.target_network = DQN(input_dim, num_actions).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        # lr_schedule "plateau": ReduceLROnPlateau on the mean loss, stepped every 50 episodes once 100 losses exist;
        # "none": no scheduler is created and the learning rate stays fixed
        if lr_schedule not in ('plateau', 'none'):
            raise ValueError(f'lr_schedule must be "plateau" or "none", got {lr_schedule!r}')
        self.lr_schedule = lr_schedule
        # successor_choice "env": a behavior policy chooses rule indices only and the environment draws the
        # successor uniformly; "policy": filter and novelty-ground may choose or narrow the successor (earlier versions)
        if successor_choice not in ('env', 'policy'):
            raise ValueError(f'successor_choice must be "env" or "policy", got {successor_choice!r}')
        self.successor_choice = successor_choice
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=50, min_lr=1e-5
        ) if lr_schedule == 'plateau' else None
        self.lr_reductions = 0   # scheduler steps that lowered the learning rate
        
        # hyperparameters
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.batch_size = batch_size
        self.update_frequency = update_frequency
        self.target_update_frequency = target_update_frequency
        self.goal_ratio = goal_ratio
        
        # generators of action selection (epsilon draws included) and of replay samples; None: the
        # random module, the stream the env's successor draws also use by default
        self.act_rng = random if act_rng is None else act_rng
        self.replay_buffer = PrioritizedReplayBuffer(buffer_size, rng=random if replay_rng is None else replay_rng)

        # training status
        self.training_step = 0
        self.episode_count = 0
        self.loss_history = []
        self.scheduler_step_calls = 0   # calls of scheduler.step during training
        
        # cache for value function lookup during search
        self.value_cache = {}

        # rules seen applicable per observation while training (legal_any: in any state);
        # the search value takes its max over these, so it depends on the observation only
        self.legal_by_obs = {}
        self.legal_any = set()

        # exploration during training (None: plain epsilon-greedy); set after the networks are built
        self.behavior = behavior
        # epsilon of action selection in training: the schedule, or this constant when set
        self.behavior_epsilon = behavior_epsilon
        self.ep_epsilon = []   # the epsilon applied in each training episode
        self.start = None   # StartPolicy: where training episodes start (None: init)
   
    def _encode(self, state):
        """encode state via the state encoder."""
        return self.state_encoder(state)

    def _note_legal(self, obs, env):
        """record the rules applicable in the current env state under its observation"""
        legal = {i for i, on in enumerate(env.action_mask()) if on}
        self.legal_by_obs.setdefault(obs['state'].prettyPrint(0), set()).update(legal)
        self.legal_any |= legal

    def diagnose_buffer(self):
        """
        print buffer statistics
        """

        if len(self.replay_buffer) == 0:
            return
        
        n_goal = len(self.replay_buffer.goal_buffer)
        n_non_goal = len(self.replay_buffer.non_goal_buffer)
        n_total = len(self.replay_buffer)

        unique_states = len(set(tuple(exp.state.numpy()) for exp in self.replay_buffer.buffer))

        print(f'  Buffer')
        print(f'    total         : {n_total}')
        print(f'    goal          : {n_goal} ({n_goal/n_total*100:.1f}%)')
        print(f'    non_goal      : {n_non_goal}')
        print(f'    unique_states : {unique_states}')

    def select_action(self, env, obs: Dict, epsilon: Optional[float] = None) -> Optional[int]:
        """
        select action using epsilon-greedy policy
        return selected action index, or none if no possible(legal) action available
        """

        # compute epsilon
        if epsilon is None:
            epsilon = self.current_epsilon()
        
        # look up action mask
        action_mask = env.action_mask()
        legal_actions = [i for i, valid in enumerate(action_mask) if valid]
        if not legal_actions: return None

        if self.behavior is not None:
            cand = self.behavior.candidates(env, legal_actions)
            if self.act_rng.random() < epsilon:
                return self.act_rng.choice(cand)
            return self.behavior.greedy(self, env, obs, cand)

        # epsilon-greedy: choose randomly with prob epsilon, otherwise greedy
        if self.act_rng.random() < epsilon:
            return self.act_rng.choice(legal_actions)
        else:
            with torch.no_grad():
                state_tensor = self._encode(obs['state']).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor).squeeze(0)
                
                # mask illegal actions
                masked_q_values = q_values.clone()
                for i in range(self.num_actions):
                    if not action_mask[i]:
                        masked_q_values[i] = -float('inf')
                
                return masked_q_values.argmax().item()

    def current_epsilon(self):
        """the epsilon of action selection: behavior_epsilon when set, else the schedule at episode_count"""
        if self.behavior_epsilon is not None:
            return self.behavior_epsilon
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            np.exp(-self.epsilon_decay * self.episode_count)

    def greedy_action(self, obs, cand):
        """argmax of the q_network over the rule indices cand"""
        with torch.no_grad():
            state_tensor = self._encode(obs['state']).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor).squeeze(0)
            masked_q_values = torch.full_like(q_values, -float('inf'))
            masked_q_values[cand] = q_values[cand]
            return masked_q_values.argmax().item()
    
    def store_experience(self, state, action, reward, next_state, done, next_mask=None, success=False):
        """store observed trainsition while in replay buffer while training"""
        state_tensor = self._encode(state)
        next_state_tensor = self._encode(next_state) if next_state is not None else torch.zeros_like(state_tensor)
        
        self.replay_buffer.push(
            state_tensor,
            action,
            reward,
            next_state_tensor,
            done,
            next_mask,
            success
        )

    def optimize_model(self, env=None):
        if len(self.replay_buffer) < self.batch_size:
            return
        
        batch = self.replay_buffer.sample(self.batch_size, goal_ratio=self.goal_ratio)
        
        # batch to tensors
        state_batch = torch.stack([e.state for e in batch]).to(self.device)
        action_batch = torch.tensor([e.action for e in batch], dtype=torch.long, device=self.device).unsqueeze(1)
        reward_batch = torch.tensor([e.reward for e in batch], dtype=torch.float32, device=self.device)
        next_state_batch = torch.stack([e.next_state for e in batch]).to(self.device)
        done_batch = torch.tensor([e.done for e in batch], dtype=torch.float32, device=self.device)
        next_mask_batch = torch.tensor([e.next_mask if e.next_mask is not None else [1] * self.num_actions
                                        for e in batch], dtype=torch.bool, device=self.device)
        
        current_q_values = self.q_network(state_batch).gather(1, action_batch).squeeze(1)
        
        # use online network to select best action, and use target network to evaluate that action
        with torch.no_grad():
            next_actions = self._target_actions(next_state_batch, next_mask_batch)

            next_q_values_target = self.target_network(next_state_batch)
            next_q_values = next_q_values_target.gather(1, next_actions).squeeze(1)

            target_q_values = reward_batch + self.gamma * next_q_values * (1 - done_batch)
        
        loss = F.smooth_l1_loss(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)

        self.optimizer.step()
        
        self.loss_history.append(loss.item())
        
    def _target_actions(self, next_state_batch, next_mask_batch):
        """double-DQN action choice at s', restricted to the rules applicable in s'"""
        q = self.q_network(next_state_batch).masked_fill(~next_mask_batch, -float('inf'))
        return q.argmax(dim=1, keepdim=True)

    def update_target_network(self):
        # soft update: target = tau * online + (1 - tau) * target
        for target_param, param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
    
    def train(self, env, n_episodes: int, max_steps: int = 10000):
        if self.start is None:
            return self._train(env, n_episodes, max_steps)
        env.start_policy = self.start   # episode starts come from the start policy during training only
        try:
            return self._train(env, n_episodes, max_steps)
        finally:
            env.start_policy = None

    def _train(self, env, n_episodes: int, max_steps: int = 10000):
        print('  Hyperparameters')
        print(f'    lr            : {self.learning_rate}')
        print(f'    gamma         : {self.gamma}')
        print(f'    tau           : {self.tau}')
        print(f'    epsilon_end   : {self.epsilon_end}')
        print(f'    epsilon_decay : {self.epsilon_decay}')
        print(f'    target_freq   : {self.target_update_frequency}')
        print(f'    goal_ratio    : {self.goal_ratio}')
        print(f'    batch_size    : {self.batch_size}')
        print(f'    buffer_size   : {self.replay_buffer.buffer.maxlen}')
        print(f'  Network')
        print(f'    input_dim     : {self.input_dim}')
        print(f'    num_actions   : {self.num_actions}')
        print(f'    device        : {self.device}')
        print('  Progress')

        episode_rewards = []
        episode_lengths = []
        success_count = 0

        for episode in range(n_episodes):
            self.episode_count = episode
            # print progress every 50 episodes
            if episode % 50 == 0:
                eps = self.current_epsilon()   # the epsilon applied in this episode
                n_goals = len(self.replay_buffer.goal_buffer)
                recent_loss = np.mean(self.loss_history[-50:]) if len(self.loss_history) > 50 else 0
                avg_steps = np.mean(episode_lengths[-50:]) if episode_lengths else 0
                print(f'    Ep {episode:5d} | eps={eps:.3f} | buf={len(self.replay_buffer):5d} | goal={n_goals:4d} | steps={avg_steps:6.1f} | loss={recent_loss:.4f}')

            self.ep_epsilon.append(self.current_epsilon())
            if self.behavior is not None:
                self.behavior.successor_choice = self.successor_choice
            obs = env.reset()
            self._note_legal(obs, env)
            if self.start is not None:
                self.start.observe(env)
            if self.behavior is not None:
                self.behavior.begin_episode(env)
            episode_reward = 0.0
            steps = 0  # environment steps actually taken this episode

            # an episode whose first state is terminal (a goal state or a dead end) ends at once: 0 steps, nothing stored
            for step in range(0 if env.is_done() else max_steps):
                action_idx = self.select_action(env, obs)
                
                if action_idx is None:
                    break
                
                next_obs, reward, done = env.step_indexed(action_idx)
                self._note_legal(next_obs, env)
                if self.start is not None:
                    self.start.observe(env)
                episode_reward += reward
                if self.behavior is not None:
                    self.behavior.record(obs, action_idx, next_obs, env, done)
                
                self.store_experience(
                    obs['state'],
                    action_idx,
                    reward,
                    next_obs['state'] if not done else None,
                    done,
                    list(env.action_mask()) if not done else None,
                    env.success
                )
                
                if self.training_step % self.update_frequency == 0:
                    self.optimize_model()
                
                if self.training_step % self.target_update_frequency == 0:
                    self.update_target_network()
                
                self.training_step += 1
                steps += 1
                obs = next_obs
                
                if done:
                    if env.success:
                        success_count += 1
                    break

            if self.behavior is not None:
                self.behavior.end_episode()
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(steps)

            if self.scheduler is not None and len(self.loss_history) >= 100 and episode % 50 == 0:
                recent_avg_loss = np.mean(self.loss_history[-100:])
                self.scheduler_step_calls += 1
                lr_before = self.optimizer.param_groups[0]['lr']
                self.scheduler.step(recent_avg_loss)
                if self.optimizer.param_groups[0]['lr'] < lr_before:
                    self.lr_reductions += 1
        
        self.diagnose_buffer()
        print('  Training completed')
        
        return episode_rewards, episode_lengths
    
    def get_value_function(self, mode: str = "dqn", readout: str = "per-obs") -> Callable:
        """
        V(obs_term): a function of the observation only; g_state is accepted for the search
        interface and ignored.
        readout "per-obs": max Q over the rules that were applicable, during training, in some
        state with this observation (unseen observation: rules applicable in any training state).
        This reads the learned Q.
        readout "all": max Q over every output, including outputs of rules never applicable to
        this observation in training, which no update has fitted for it; such an output can be
        the max. It is kept to reproduce and diagnose results recorded with it.
        A learner before any training step has no recorded legal rule (legal_by_obs and legal_any empty);
        its per-obs readout then reads every output, the same as "all".
        Each returned V has its own cache, kept in self.value_cache.
        """
        if readout not in READOUTS:
            raise ValueError(f'readout must be one of {READOUTS}, got {readout!r}')
        self.q_network.eval()
        cache = self.value_cache = {}

        @torch.no_grad()
        def V(obs_term, g_state=None) -> float:
            if obs_term is not None:
                ck = obs_term.prettyPrint(0)
                if ck in cache:
                    return cache[ck]
            seen = self.legal_by_obs.get(ck) if obs_term is not None else None
            legal = seen if seen is not None else self.legal_any

            state_tensor = self._encode(obs_term).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor).squeeze(0)

            if mode == "zero":
                result = 0.0
            elif mode == "random":
                result = random.random()
            elif readout == "all":
                result = q_values.max().item()
            elif legal:
                result = q_values[sorted(legal)].max().item()
            elif seen is not None:  # only ever observed in states with no applicable rule
                result = 0.0
            else:  # no applicability recorded (untrained learner): all outputs
                result = q_values.max().item()

            # cache result if state is seen
            if obs_term is not None:
                cache[ck] = result

            return result

        V.needs_obs = True
        return V
    
    def hyperparameters(self):
        """every constructor value in use (behavior_epsilon as set now; buffer_size is the replay capacity)"""
        return dict(input_dim=self.input_dim, num_actions=self.num_actions, learning_rate=self.learning_rate,
                    gamma=self.gamma, tau=self.tau, epsilon_start=self.epsilon_start, epsilon_end=self.epsilon_end,
                    epsilon_decay=self.epsilon_decay, batch_size=self.batch_size, update_frequency=self.update_frequency,
                    target_update_frequency=self.target_update_frequency, goal_ratio=self.goal_ratio,
                    buffer_size=self.replay_buffer.buffer.maxlen, device=str(self.device),
                    behavior_epsilon=self.behavior_epsilon, lr_schedule=self.lr_schedule,
                    successor_choice=self.successor_choice)

    def save(self, path: str):
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_step': self.training_step,
            'episode_count': self.episode_count,
            'loss_history': self.loss_history,
            'legal_by_obs': {k: sorted(v) for k, v in self.legal_by_obs.items()},
            'legal_any': sorted(self.legal_any),
            'hyperparameters': self.hyperparameters(),
            'lr_reductions': self.lr_reductions
        }
        torch.save(checkpoint, path)
    
    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_step = checkpoint['training_step']
        self.episode_count = checkpoint['episode_count']
        self.loss_history = checkpoint['loss_history']
        self.legal_by_obs = {k: set(v) for k, v in checkpoint.get('legal_by_obs', {}).items()}
        self.legal_any = set(checkpoint.get('legal_any', []))
        self.lr_reductions = checkpoint.get('lr_reductions', 0)
        
        if 'hyperparameters' in checkpoint:
            hp = checkpoint['hyperparameters']
            self.gamma = hp.get('gamma', self.gamma)
            self.tau = hp.get('tau', self.tau)
            self.batch_size = hp.get('batch_size', self.batch_size)
    
    def dump_value_function(self, filename: str, module_name: str, goal: str):
        with open(filename, 'w') as f:
            f.write(f'--- DQN-learned heuristic generated at {datetime.datetime.now()}\n')
            f.write('mod DQN-HEURISTIC is\n')
            f.write(f'  pr HEURISTIC-BASE . pr {module_name} .\n')
            f.write('  var S : MDPState . var A : MDPAct .\n')
            
            for state_str, value in self.value_cache.items():
                f.write(f'  eq score({goal}, {state_str}) = {value} .\n')
            
            f.write(f'  eq score({goal}, S) = 0.0 [owise] .\n')
            f.write('endm\n')
        
        print(f"Value function exported to {filename}")