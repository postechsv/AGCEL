"""Shared set-up of the tests: the toy module data/toy.maude, loaded once per process, and helpers computed by hand.

Graph of the toy module: init A = [a | t t u]; rule r1 at A has the successor list [B, B, C]; rule r2 at A goes to the dead
end D; rule r3 goes from B to the goal state G and from C to D; obs(B) = obs(C). Rule indices: r1 0, r2 1, r3 2."""
import os, random
import maude
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_module = None

def module():
    global _module
    if _module is None:
        maude.init(advise=False)
        maude.load(os.path.join(HERE, 'data', 'toy.maude'))
        _module = maude.getModule('TOY')
    return _module

def make_env(init='init', seed=None, cls=None):
    from AGCEL.MaudeEnv import MaudeEnv
    m = module()
    env = (cls or MaudeEnv)(m, 'goalp', lambda: init)
    if seed is not None:
        env.rng = random.Random(seed)
    return env

PRINTS = {'A': '[a | t t u]', 'B': '[b | nil]', 'C': '[c | nil]', 'D': '[d | nil]', 'G': '[g | nil]'}
MASK = {'A': [1, 1, 0], 'B': [0, 0, 1], 'C': [0, 0, 1], 'D': [0, 0, 0], 'G': [0, 0, 0]}
TRUE_PROPS = {'A': {'atA'}, 'B': {'mid'}, 'C': {'mid'}, 'D': {'atD'}, 'G': {'goalp'}}
VOCAB = ['atA', 'atD', 'goalp', 'mid']   # sorted predicate names of the initial observation
RULES = ['r1', 'r2', 'r3']

def term(name):
    t = module().parseTerm(PRINTS[name]); t.reduce(); return t

def name_of(t):
    """A..G of a ground-state term (reduced first)"""
    x = module().parseTerm(t.prettyPrint(0)); x.reduce(); p = x.prettyPrint(0)
    return next(k for k in PRINTS if term(k).prettyPrint(0) == p)

def encode_name(name):
    return torch.tensor([1.0 if v in TRUE_PROPS[name] else 0.0 for v in VOCAB])

def encoder(obs):
    """encode(o): 1 for each vocabulary predicate printed true in the observation term"""
    true = set()
    def walk(t):
        if str(t.symbol()) == '_:_':
            n, v = list(t.arguments())
            if v.prettyPrint(0) == 'true': true.add(n.prettyPrint(0))
            return
        for x in t.arguments(): walk(x)
    walk(obs)
    return torch.tensor([1.0 if v in true else 0.0 for v in VOCAB])

def learner(**kw):
    from AGCEL.DQNLearning import DQNLearner
    torch.manual_seed(kw.pop('torch_seed', 0))
    kw.setdefault('device', 'cpu')
    return DQNLearner(encoder, len(VOCAB), len(RULES), **kw)
