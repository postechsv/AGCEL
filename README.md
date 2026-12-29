# AGCEL: RL-based Heuristic Learning for Model Checking

Learn search heuristics using reinforcement learning (Q-Table and DQN) to guide state-space exploration in Maude-based model checking.


## Quick Start

```bash
mkdir -p trained

# Train
python3 train.py \
  benchmarks/dining-philosophers/dining-philosophers-focus-analysis.maude \
  init \
  deadlock \
  500 \
  trained/dining-philosophers-focus-init3-deadlock-500

# Test
python3 test.py \
  testcases/dining-philosophers-focus-5.maude \
  init \
  deadlock \
  trained/dining-philosophers-focus-init3-deadlock-500-c
```


## How It Works

1. **Training**: RL agents explore state space from a small initial state and learn which states are closer to the goal
2. **Testing**: Learned heuristics guide search on larger instances


## PROMELA Models

`semantics/` contains an executable semantics of PROMELA in Maude, a translation of the K semantics `promela.k`. `benchmarks-promela/` contains models over this semantics; the `*-analysis.maude` files work with `train.py` and `test.py`. The scripts in `scripts/` generate models for a given number of processes, and lists of propositions about the statements that the processes execute next.

```bash
mkdir -p trained out

# Train and test on a model with two processes
python3 train.py benchmarks-promela/dining-philosophers-analysis.maude init deadlock 500 trained/promela-dining-2
python3 test.py benchmarks-promela/dining-philosophers-analysis.maude init deadlock trained/promela-dining-2-c

# Generate a model with three processes, and a list of propositions for it
python3 scripts/gen_promela_bench.py dining 3 out/dining-3.maude
python3 scripts/gen_promela_props.py gen example dining-3 krole1
```

The last command writes its files to `out/ext/example/`. Maude prints warnings about ambiguous parses while it loads the semantics. The docstrings of the two scripts list the model families and the kinds of proposition lists.


## Project Structure

```
.
├── README.md
├── LICENSE
│
├── AGCEL
│   ├── AStar.py
│   ├── QLearning.py
│   ├── DQNLearning.py
│   ├── MaudeEnv.py
│   ├── common.py
│   └── tests
│
├── benchmarks
│   ├── bakery
│   ├── dining-philosophers
│   ├── filter
│   ├── onethirdrule
│   └── qlock
│       ├── qlock.maude
│       ├── qlock-analysis.maude
│       └── qlock-focus-analysis.maude
│
├── benchmarks-promela
│   ├── *-2procs.maude, chan-buffered-1.maude, dining-philosophers-2.maude
│   ├── *-analysis.maude
│   ├── focus-*.maude
│   └── spink-examples
│
├── data-structures
│   ├── binary-tree.maude
│   ├── priority-queue.maude
│   ├── toset-l.maude
│   └── toset-le.maude
│
├── scripts
│   ├── gen_promela_bench.py
│   ├── gen_promela_props.py
│   ├── gen_promela_act.py
│   └── check_promela_act.py
│
├── semantics
│   ├── promela-*.maude
│   ├── k-prelude.maude
│   ├── prelude.maude
│   └── tests*.maude
│
├── testcases
│   ├── bakery-*.maude
│   ├── bakery-focus-*.maude
│   ├── dining-philosophers-*.maude
│   ├── dining-philosophers-focus-*.maude
│   ├── filter-*.maude
│   ├── filter-focus-*.maude
│   ├── onethirdrule-*.maude
│   ├── onethirdrule-focus-*.maude
│   ├── qlock-*.maude
│   └── qlock-focus-*.maude
│
├── traces
│   └── *.trace
├── trained (created by the commands above)
├── out (created by the commands above)
│
├── tool.maude
├── tool2.maude
├── train.py
└── test.py
```

Every folder in `benchmarks` has a model, `*-analysis.maude` with its propositions, and `*-focus-analysis.maude` with separate propositions for some of the processes. The testcases of the filter benchmark set `@NL` to one less than the number of processes. The last level of the filter lock is then left out, and mutual exclusion can fail.


## Output Files

- `*-c.agcel` - Q-Table value function
- `*-c-d.pt` - DQN model checkpoint
- `*-c-v.json` - DQN vocabulary (proposition names)
- `*-o<n>.agcel` - Q-Table value function trained from a trace, written when the last argument of `train.py` is a trace file with a name ending in `-<n>.trace`


## Key Metrics

- Hits: States encountered during search that have a non-zero heuristic value
- States: States expanded before reaching goal

## Requirements

- Python
- PyTorch
- NumPy
- SciPy
- Maude Python bindings

`pip install torch numpy scipy maude` installs the packages. The `maude` package contains Maude itself, so the commands above need no separate Maude installation and no `MAUDE_LIB`. `scripts/check_promela_act.py` also runs the Maude executable; the environment variable `MAUDE` gives its path. The commands above were tested with Python 3.14, PyTorch 2.10, NumPy 2.4, SciPy 1.17 and `maude` 1.6.
