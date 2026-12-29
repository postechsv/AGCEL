"""Best-first search for goal states, guided by a value function."""

import heapq

class Node():
    """Hold a ground state as a search node; nodes are equal when their terms are.

    Args:
        m: Maude module of the term.
        t: Maude term of sort State; it is reduced in place.
    """

    def __init__(self, m, t):
        self.m = m # Maude Module
        t.reduce()
        self.t = t # Maude Term of sort State
        self.key = None
        self._obs = None

    def _ensure_key(self):
        if self.key is None:
            self.key = self.t.prettyPrint(0)
    
    def __hash__(self):
        return hash(self.t)

    def __eq__(self, other):
        if isinstance(other, Node):
            return self.t == other.t # check if modulo ac
        return False

    def __lt__(self, other):
        return 0

    def get_obs(self):
        """Return the observation of the ground state as a reduced Maude term."""
        obs = self.m.parseTerm('obs(' + self.t.prettyPrint(0) + ')')
        obs.reduce()
        return obs

    def get_score(self, V):
        """Return the value of the node under the value function V.

        V is called with the observation and the ground state. If the attribute needs_obs of V is
        False, the observation is not computed and V gets None in its place.
        """
        if getattr(V, 'needs_obs', True) is False:
            return V(None, self.t)
        if self._obs is None:
            self._ensure_key()
            self._obs = self.m.parseTerm('obs(' + self.key + ')')
            self._obs.reduce()
        return V(self._obs, self.t)

    def get_next(self):
        """Return a node for each ground state reachable in one rule application."""
        return [Node(self.m,t) for t, subs, path, nrew in self.t.search(1, self.m.parseTerm('X:State'), depth = 1)]

    def print_term(self):
        """Print the ground state."""
        print(self.t.prettyPrint(0))

    def is_goal(self):
        """Return whether the ground state satisfies the proposition goal of the module."""
        # t = self.m.parseTerm(f'{self.t.prettyPrint(0)} |= goal')
        self._ensure_key()
        t = self.m.parseTerm(f'{self.key} |= goal')
        t.reduce()
        return t.prettyPrint(0) == 'true'

class NodeSet():
    """Store the nodes that a search has visited."""

    def __init__(self):
        self.set = set()

    def add(self, node):
        """Add a node."""
        self.set.add(node)

    def remove(self, node):
        """Remove a node; raise KeyError if it is not in the set."""
        self.set.remove(node)

    def has(self, node):
        """Return whether the set contains the node."""
        return node in self.set

class NodeQueue():
    """Order nodes by score, highest first, and nodes with equal scores by depth, lowest first."""

    def __init__(self):
        self.queue = []

    def is_empty(self):
        """Return whether the queue holds no node."""
        return self.queue == [] 

    def push(self, score, depth, node):
        """Add a node with its score and its depth in the search."""
        #self.queue = [node] + self.queue
        heapq.heappush(self.queue, (-score, depth, node))

    def pop(self):
        """Remove the first node and return (negated score, depth, node)."""
        #return 0, self.queue.pop()
        p, d, n =  heapq.heappop(self.queue)    # priority(min score), depth, node
        return p, d, n

class Search():
    """Run a best-first search over ground states."""

    def search(self, init_node, V, bound):
        """Search for a goal state, expanding the node with the highest value first.

        The search ends when it finds a goal state or has no node left to expand.

        Args:
            init_node: Node where the search starts.
            V: Value function, called as in Node.get_score.
            bound: Accepted and not used.

        Returns:
            (True, goal node, number of expanded nodes) when a goal state is found, and
            (False, number of expanded nodes) otherwise.
        """
    
        que = NodeQueue()
        vis = NodeSet()
        cnt = 0
        hit_cnt = 0
        state_cnt = 0

        if init_node.is_goal(): return (True, init_node, 0)
        que.push(init_node.get_score(V), 0, init_node)
        vis.add(init_node)

        while True:
            if que.is_empty(): return (False, cnt)
            cnt += 1
            _, d, curr_node = que.pop()

            for next_node in curr_node.get_next():
                if vis.has(next_node): continue
                vis.add(next_node)
                score = next_node.get_score(V)
                state_cnt += 1
                # compute hit ratio: count encountered states with non-zero value
                if abs(score) > 1e-8:
                    hit_cnt += 1
                if next_node.is_goal():
                    if hit_cnt == 0:
                        print(f'  Heuristic hits  : 0/{state_cnt} (no guidance)')
                    else:
                        print(f'  Heuristic hits  : {hit_cnt}/{state_cnt} ({hit_cnt/state_cnt:.1%})')
                    return (True, next_node, cnt)
                que.push(score, d + 1, next_node)