import hashlib
import random

class MaudeEnv():
    """
    maude based RL env: wraps maude module to provide gym-like interface for RL agent

    state representation:
    - G_state: ground state, actual maude term
    - state: abstracted observation (= obs(G_state))
    - actions: list of applicable actions
    - success: whether the ground state satisfies the goal (computed once per state in reset)

    episode visit set: digests of the ground states entered since the episode started. reset()
    called by the learner starts an episode and clears it; a step keeps it. With
    filter_successors on, step_indexed draws among the successors of the chosen rule that are
    not in it (all of them if none is new). The set itself draws no random number.
    next_successor: when a policy sets it to one successor of the current state, the next
    step_indexed goes there (no random draw) and clears it.
    Both change the successor distribution; DQNLearner sets them only with successor_choice "policy".
    start_policy: when set, reset() without a state asks start_policy.choose(self) for the
    episode start (None: init).
    rng: the generator of the successor draws of step and step_indexed (default: the random
    module, the stream shared with the learner).

    action representation:
    - (qtable) obs_act term (label + substitution binding)
    - (DQN) rule index (0 ~ len(rules)-1)
    """

    start_policy = None

    def __init__(self, m, goal, initializer):
        self.m = m
        self.goal = m.parseTerm(goal)
        self.init = initializer
        self.filter_successors = False
        self.visited = set()
        self.revisit = False
        self._stepping = False
        self._digests = {}
        self._fresh = None
        self.next_successor = None
        self.rng = random
        self.rules = []
        for rl in m.getRules():
            if not rl.getLabel() == None:
                self.rules.append(rl.getLabel())
        self.reset()


    def reset(self, to_state=None):
        """
        reset env to init or given state
        (arg) to_state: maude term to reset to (init() if none)
        (return) obs {G_state, state, actions}
        """

        if to_state is None and self.start_policy is not None:
            to_state = self.start_policy.choose(self)
        if to_state == None:
            self.G_state = self.m.parseTerm(self.init())
        else:
            self.G_state = to_state
        self.state = self.obs(self.G_state)
        self.curr_reward = self.get_reward()
        t = self.m.parseTerm(f'{self.G_state.prettyPrint(0)} |= {self.goal.prettyPrint(0)}')
        t.reduce()
        self.success = t.prettyPrint(0) == 'true'

        d = self.digest(self.G_state)
        if self._stepping:
            self.revisit = d in self.visited
        else:
            self.visited, self.revisit = set(), False
        self.visited.add(d)
        self._fresh = None
        
        # compute all applicable rule applications and cache action mask
        self.nbrs = []
        self._action_mask = [0] * len(self.rules)
        for idx, label in enumerate(self.rules):
            for rhs, sb, _, _ in self.G_state.apply(label):
                self.nbrs.append((rhs, self.obs_act(label, sb)))
                self._action_mask[idx] = 1
        return self.get_obs()
    

    def step(self, action):
        """
        take action step using action term (for qtable)
        (arg) action term to apply
        (return) tuple (obs, reward, done)
        """

        next_states = [s for s, a in self.nbrs if a.equal(action)]
        if next_states == []:
            raise Exception("invalid action")
        obs = self._enter(self.rng.choice(next_states))
        return obs, self.curr_reward, self.is_done()
    

    def get_obs(self):
        """
        get current observation
        (return) dict {G_state, state, actions}
        """

        acts = [a for _,a in self.nbrs]
        out = []
        for t in acts:  # t = self.obs_act(rule label, substitution)
            if not any(t.equal(u) for u in out):
                out.append(t)
        return {'G_state': self.G_state, 'state': self.state, 'actions': out}


    def is_done(self):
        """check if current state satisfies goal or is terminal (no applicable rule)"""
        return self.success or self.nbrs == []


    def _enter(self, state):
        """move to a successor within the current episode"""
        self._stepping = True
        try:
            return self.reset(state)
        finally:
            self._stepping = False


    def digest(self, term):
        """digest of a ground state, taken from its reduced form (successors from apply are not reduced)"""
        p = term.prettyPrint(0)
        k = hashlib.blake2b(p.encode(), digest_size=16).digest()
        d = self._digests.get(k)
        if d is None:
            if len(self._digests) >= 500000:
                self._digests.clear()
            t = self.m.parseTerm(p)
            t.reduce()
            d = self._digests[k] = hashlib.blake2b(t.prettyPrint(0).encode(), digest_size=12).digest()
        return d


    def fresh_rules(self):
        """indices of the rules with at least one successor not visited in this episode"""
        if self._fresh is None:
            labels = {self._extract_label(a) for s, a in self.nbrs if self.digest(s) not in self.visited}
            self._fresh = {i for i, label in enumerate(self.rules) if label in labels and self._action_mask[i]}
        return self._fresh
    

    def get_reward(self):
        """compute reward for current state"""
        t = self.m.parseTerm(f'reward({self.state.prettyPrint(0)})')
        t.reduce()
        return t.toFloat()

    
    def action_mask(self):
        """
        get binary mask of legal actions for DQN - uses cached mask computed in reset()
        (return) list of binary values for each rule: legal(1) or not(0)
        """
        return self._action_mask
    

    def step_indexed(self, action_idx):
        """
        take action step by rule index (for DQN)
        (arg) action_idx: index of self.rules -> applicable as self.rules[action_idx]
        (return) tuple (obs, reward, done) as result of selected action

        An action is a rule index, not a rule match. When the rule has several matches, one successor is
        drawn uniformly (self.rng), so a Q value learned for the action estimates the mean over the
        matches, not the best match.
        """

        if action_idx >= len(self.rules):
            raise ValueError(f"Invalid action index: {action_idx}")
        
        label = self.rules[action_idx]
        next_states = [s for s, a in self.nbrs if self._extract_label(a) == label]
        
        if not next_states:
            next_states = [rhs for rhs, _, _, _ in self.G_state.apply(label)]
            if not next_states:
                raise ValueError(f"Action {label} not applicable")

        if self.next_successor is not None:
            chosen, self.next_successor = self.next_successor, None
            if not any(s is chosen for s in next_states):
                raise ValueError(f"the successor set for the next step is not one of rule {label}")
            obs = self._enter(chosen)
            return obs, self.curr_reward, self.is_done()

        if self.filter_successors:
            fresh = [s for s in next_states if self.digest(s) not in self.visited]
            if fresh:
                next_states = fresh

        obs = self._enter(self.rng.choice(next_states))
        reward = self.curr_reward
        
        return obs, reward, self.is_done()


    def _extract_label(self, act_term):
        # act_term = 'label { bindings }; the label is the Qid first argument of _{_}
        return str(list(act_term.arguments())[0]).lstrip("'")


    def obs(self, term):
        """
        compute state obs (abstraction) term - of ground state term
        (arg) maude term to reduce
        (return) state obs term reduced
        """

        term = self.m.parseTerm('obs(' + term.prettyPrint(0) + ')')
        term.reduce()
        return term


    def obs_act(self, label, subs):
        """
        compute action obs term - from rule label and substitution
        (arg) label: rule label / subs: list of (var, val) pairs
        (return) action obs term reduced
        """

        bindings = ' ; '.join([
            f"obs('{label},'{var.getVarName()},data({val.prettyPrint(0)}))" 
            for var, val in subs
        ])
        act = self.m.parseTerm("'" + label + " { " +  bindings + "}")   # 'label { obs('label,'var,data(val)) }
        act.reduce()
        return act