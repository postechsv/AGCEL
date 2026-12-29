"""Tabular Q-learning over observations."""

import random
import numpy as np
import datetime
from AGCEL.common import parse_trace

# Training parameters
learning_rate = 0.7  # Learning rate

# Environment parameters
max_steps = 300  # Max steps per episode
gamma = 0.95  # Discounting rate

# Exploration parameters
max_epsilon = 1.0  # Exploration probability at start
min_epsilon = 0.05  # Minimum exploration probability
decay_rate = 0.0005  # Exponential decay rate for exploration prob

class QLearner():
    """Learn a Q-table that maps an observation and an action term to a value.

    The learning rate, discount factor, step limit and exploration rates are module constants.
    """

    def __init__(self):
        self.q_init = 0.0
        self.q_dict = dict() # score(s,a)
        self.v_dict = dict()
        self.scores = dict() # score(p,q)

    def get_q(self, s, a):
        """Return the Q-value of action a in observation s, or 0.0 if none is stored."""
        if s in self.q_dict:
            return self.q_dict[s].get(a, self.q_init)
        return self.q_init

    def set_q(self, s, a, q):
        """Store q as the Q-value of action a in observation s.

        A value of 0.0 is not stored, so an existing entry then keeps its old value.
        """
        if q == 0.0:
            return
        if not s in self.q_dict:
            self.q_dict[s] = { a : q }
        else:
            self.q_dict[s][a] = q

    def argmax_q(self, s, actions):
        """Return the action with the highest Q-value, the first one among equals.

        The result is -1 if the table has no entry for s or actions is empty.
        """
        q_dict = self.q_dict
        if s in q_dict and len(actions) != 0:
            d = { a : q_dict[s].get(a, self.q_init) for a in actions } # Q-values of the given actions
            return max(d, key=d.get)
        else:
            return -1

    def max_q(self, s):
        """Return the highest Q-value stored for observation s, or 0.0 if none is stored."""
        q_dict = self.q_dict
        if s in q_dict: # assume q_dict[t] is nonempty
            return max(q_dict[s].values())
        return self.q_init

    def max_q_avail(self, s, actions):
        """Return the highest Q-value of s over the given actions, or 0.0 if there are none."""
        d = self.q_dict.get(s)
        if d is None or len(actions) == 0:
            return self.q_init
        return max(d.get(a, self.q_init) for a in actions)
    
    def get_size(self):
        """Return the number of entries in the Q-table."""
        ret = 0
        for _, d in self.q_dict.items():
            ret += len(d)
        return ret
    
    def print_v(self):
        """Print the value of every observation as equations of a Maude module SCORE."""
        q_dict = self.q_dict
        print(f'fmod SCORE is')
        for t in q_dict:
            print(f'  eq score({t}) = {self.max_q(t)} .')
        print(f'  eq score(X) = {self.q_init} [owise] .')
        print(f'endfm')        
    
    def dump(self, filename, module_name, goal):
        """Write the Q-table to a file as a Maude module QTABLE.

        Args:
            filename: File to write.
            module_name: Name of the Maude module that QTABLE imports.
            goal: Goal proposition, the first argument of q in every equation.
        """
        f = open(filename, 'w')
        f.write(f'--- automatically generated at {datetime.datetime.now()}\n')
        f.write('mod QTABLE is\n')
        f.write(f'  pr QTABLE-BASE . pr {module_name} .\n')
        f.write('  var S : MDPState . var A : MDPAct .\n')
        q_dict = self.q_dict
        for s, d in q_dict.items():
            for a, q in d.items():
                f.write(f'  eq q({goal}, {s}, {a}) = {q} [print "hit"] .\n')
        f.write(f'  eq q({goal}, S, A) = bot [owise print "miss"] .\n')
        f.write('endm\n')
        f.close()

    def make_v_dict(self):
        """Set the value of every observation to the highest Q-value stored for it."""
        self.v_dict = dict()
        for key, d in self.q_dict.items():
            self.v_dict[key] = max(d.values()) if d else self.q_init


    def get_value_function(self):
        """Return a function from an observation to its value, 0.0 for an unknown observation.

        The function takes the ground state as an optional second argument and ignores it.
        """
        v = self.v_dict; qi = self.q_init
        def V(obs_term, g_state=None):
            return v.get(obs_term, qi)
        return V

    def dump_value_function(self, filename):
        """Write one line "observation |-> value" to a file for every observation."""
        with open(filename, 'w') as f:
            for key, val in self.v_dict.items():
                f.write(f'{key} |-> {val}\n')

    def load_value_function(self, filename, m):
        """Replace the value function with a file written by dump_value_function.

        Args:
            filename: File to read.
            m: Maude module that parses the observations.
        """
        self.v_dict = dict()
        with open(filename, 'r') as f:
            for line in f.readlines():
                line = line.rstrip('\n')
                if not line:
                    continue
                state_str, value = line.rsplit(' |-> ', 1)
                t = m.parseTerm(state_str); t.reduce()
                self.v_dict[t] = float(value)

    def greedy_policy(self, obs):
        """Return the action with the highest Q-value for the dict obs of MaudeEnv.get_obs.

        For an observation without entries the action is drawn at random. The result is -1 if no
        action applies.
        """
        state = obs["state"]
        actions = obs["actions"]
        a = self.argmax_q(state, actions)
        if isinstance(a, int) and a == -1 and actions:  # unseen state: every Q is q_init
            return random.choice(actions)
        return a
    
    def eps_greedy_policy(self, obs, epsilon):
        """Return a random action with probability epsilon, and the greedy action otherwise.

        The result is -1 if no action applies.
        """
        r = random.uniform(0, 1)
        if r > epsilon: # exploitation
            return self.greedy_policy(obs)
        else: # exploration
            actions = obs["actions"]
            if len(actions) != 0:
                return random.choice(actions)
            else:
                return -1

    def oracle_policy(self, s, ns, actions, env):
        """Return an action that leads env to a successor with observation ns, or -1 if none does.

        The argument s is not used.
        """
        for a in actions:
            for next_state, act in env.nbrs:
                if act == a:
                    obs_ns = env.obs(next_state)
                    if obs_ns == ns:
                        return a
        return -1

    def pretrain(self, env, trace_path, repeat=10):
        """Update the Q-table along a trace and compute the value function.

        Args:
            env: MaudeEnv of the model.
            trace_path: Trace file, as read by parse_trace.
            repeat: Number of passes over the trace.
        """
 
        trace = parse_trace(trace_path)
        matched = 0
        total = 0

        for _ in range(repeat):
            for i in range(len(trace)):
                s_str, _, ns_str = trace[i]

                s_term = env.m.parseTerm(s_str)
                s_term.reduce()

                ns_term = env.m.parseTerm(ns_str)
                ns_term.reduce()

                env.reset(to_state=s_term)

                obs_s = env.get_obs()
                s = obs_s['state']
                ns = env.obs(ns_term)

                a = self.oracle_policy(s, ns, obs_s['actions'], env)
                total += 1
                if isinstance(a, int) and a == -1:
                    continue
                matched += 1

                reward_term = env.m.parseTerm(f'reward({ns.prettyPrint(0)})')
                reward_term.reduce()
                r = reward_term.toFloat()

                if i < len(trace) - 1:
                    _, _, next_ns_str = trace[i]
                    next_s_term = env.m.parseTerm(next_ns_str)
                    next_s_term.reduce()
                    next_ns = env.obs(next_s_term)
                    env.reset(to_state=next_s_term)
                    max_next_q = self.max_q(next_ns)
                else:
                    max_next_q = 0.0

                q = self.get_q(s, a)
                nq = q + learning_rate * (r + gamma * max_next_q - q)
                self.set_q(s, a, nq)

        print(f'  Pretrain')
        print(f'    matched       : {matched//repeat}/{total//repeat} ({100*matched/total:.1f}%)')
        self.make_v_dict()
        
    def train(self, env, n_training_episodes):
        """Train with epsilon-greedy episodes and compute the value function.

        An episode starts with env.reset() and ends at a goal state, at a state without applicable
        rule, or after max_steps steps.
        """
        
        for episode in range(n_training_episodes):
            # decay epsilon over episodes (because we need less and less exploration)
            epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)

            obs = env.reset()
            done = False

            for _ in range(max_steps):
                s = obs["state"]
                a = self.eps_greedy_policy(obs, epsilon)

                # assert action not -1
                if type(a) == type(-1):
                    break

                obs, reward, done = env.step(a)
                ns = obs['state']

                # Update Q(s,a) = Q(s,a) + lr [R(s,a) + gamma * max Q(s',a') - Q(s,a)],
                # max over the actions available in s'; no bootstrap from a terminal s'
                q_sa = self.get_q(s, a)
                next_q = 0.0 if done else self.max_q_avail(ns, obs['actions'])
                nq = q_sa + learning_rate * (
                    reward + gamma * next_q - q_sa
                )
                self.set_q(s, a, nq)

                if done:
                    break

        self.make_v_dict()
        print(f'  Training completed')