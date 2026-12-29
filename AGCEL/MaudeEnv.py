"""Reinforcement learning environment for the rules of a Maude module."""

import hashlib
import random

class MaudeEnv():
    """Wrap a Maude module as a reinforcement learning environment.

    The environment is in a ground state, a Maude term. Its observation is the reduced term
    obs(ground state), which lists propositions with their truth values. An action is a rule label
    with variable bindings for step, and a rule index for step_indexed.

    The attributes below change how successors or episode starts are chosen.

    Attributes:
        next_successor: Successor that the next step_indexed enters; it is then set to None.
        filter_successors: If True, step_indexed draws among the successors not visited in the
            episode, or among all of them when every one was visited.
        start_policy: StartPolicy that chooses the ground state of a reset without to_state.
        rng: Generator of the successor draws; the random module by default.

    Args:
        m: Maude module that defines obs, reward and the goal.
        goal: Goal proposition as a string.
        initializer: Function that returns the initial state as a string.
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
        """Start an episode and return its first observation.

        Args:
            to_state: Ground state to start from, as a Maude term. None stands for the choice of
                start_policy if one is set, and for the initial state otherwise.

        Returns:
            The dict of get_obs.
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
        """Apply an action term.

        When the action leads to several successors, one is drawn uniformly.

        Args:
            action: One of the terms in the actions of get_obs.

        Returns:
            (dict of get_obs, reward, done) after the step.

        Raises:
            Exception: If the action does not apply to the current ground state.
        """

        next_states = [s for s, a in self.nbrs if a.equal(action)]
        if next_states == []:
            raise Exception("invalid action")
        obs = self._enter(self.rng.choice(next_states))
        return obs, self.curr_reward, self.is_done()
    

    def get_obs(self):
        """Return the current state of the environment as a dict.

        Returns:
            G_state is the ground state, state its observation, and actions the list of distinct
            action terms that apply. All are Maude terms.
        """

        acts = [a for _,a in self.nbrs]
        out = []
        for t in acts:  # t = self.obs_act(rule label, substitution)
            if not any(t.equal(u) for u in out):
                out.append(t)
        return {'G_state': self.G_state, 'state': self.state, 'actions': out}


    def is_done(self):
        """Return whether the ground state satisfies the goal or has no applicable rule."""
        return self.success or self.nbrs == []


    def _enter(self, state):
        """Move to a successor within the current episode."""
        self._stepping = True
        try:
            return self.reset(state)
        finally:
            self._stepping = False


    def digest(self, term):
        """Return a digest of a ground state, equal for terms with the same reduced form."""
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
        """Return the indices of the rules with a successor not visited in this episode."""
        if self._fresh is None:
            labels = {self._extract_label(a) for s, a in self.nbrs if self.digest(s) not in self.visited}
            self._fresh = {i for i, label in enumerate(self.rules) if label in labels and self._action_mask[i]}
        return self._fresh
    

    def get_reward(self):
        """Return the reward that the module gives to the current observation."""
        t = self.m.parseTerm(f'reward({self.state.prettyPrint(0)})')
        t.reduce()
        return t.toFloat()

    
    def action_mask(self):
        """Return a list with 1 for each rule that applies to the ground state and 0 otherwise."""
        return self._action_mask
    

    def step_indexed(self, action_idx):
        """Apply a rule given by its index.

        An action stands for all matches of a rule. When the rule has several matches, one successor
        is drawn uniformly, unless next_successor or filter_successors is set.

        Args:
            action_idx: Index into rules.

        Returns:
            (dict of get_obs, reward, done) after the step.

        Raises:
            ValueError: If the index is too large, the rule does not apply, or next_successor is not
                a successor of the rule.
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
        """Return the observation of a ground state as a reduced Maude term."""

        term = self.m.parseTerm('obs(' + term.prettyPrint(0) + ')')
        term.reduce()
        return term


    def obs_act(self, label, subs):
        """Return the action term of a rule match.

        Args:
            label: Rule label.
            subs: Substitution of the match, as pairs of a variable and its value.
        """

        bindings = ' ; '.join([
            f"obs('{label},'{var.getVarName()},data({val.prettyPrint(0)}))" 
            for var, val in subs
        ])
        act = self.m.parseTerm("'" + label + " { " +  bindings + "}")   # 'label { obs('label,'var,data(val)) }
        act.reduce()
        return act