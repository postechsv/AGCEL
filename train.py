"""Learn value functions for a Maude model with Q-tables and a deep Q-network.

Usage:
    python3 train.py <maude_model> <init_term> <goal_prop> <num_samples> <output_file_prefix>
        [trace_path]
    python3 train.py <maude_model> <init_term> <goal_prop> <num_samples> <output_file_prefix>
        sweep <lr> <gamma> <tau> <epsilon_end> <epsilon_decay> <target_update_freq>
        <goal_ratio> <batch_size> <buffer_size>

The first form trains a Q-table and a deep Q-network, and with a trace also a Q-table that
starts from the trace. The second form trains only the network, with the given hyperparameters.

Arguments:
    maude_model: Maude file; the last module it loads is the model.
    init_term: Initial state, a term of the model.
    goal_prop: Goal proposition; an episode ends when it holds.
    num_samples: Number of training episodes for each method.
    output_file_prefix: Path and name prefix of the files written; the folder must exist.
    trace_path: Path to a goal state, as printed by the Maude command show path.

Environment:
    AGCEL_SEED: Integer seed of the random generators. Without it, results vary between runs.

Files written:
    <prefix>-c.agcel: Value function of the Q-table.
    <prefix>-c-d.pt: Networks and training state.
    <prefix>-c-v.json: Vocabulary of the network.
    <prefix>-o<n>.agcel: Value function of the Q-table that starts from the trace. <n> is the
        part of trace_path after its last "-", without the extension. A trace_path without
        "-" gives <prefix>-oracle.agcel.
    <prefix>-c-d-<values>.pt, <prefix>-c-v-<values>.json: The network files of the second form,
        where <values> lists the hyperparameters.
"""

import maude
from AGCEL.MaudeEnv import MaudeEnv
from AGCEL.QLearning import QLearner
from AGCEL.DQNLearning import DQNLearner
from AGCEL.common import build_vocab, make_encoder, compare_qtable_dqn
import os, sys, json, time, subprocess, numpy as np

def run_oracle():
    """Train a Q-table that starts from the trace and write its value function."""
    print('\nMethod: Warm (With Oracle)')
    print('-' * 40)

    learner = QLearner()
    t0 = time.time()
    learner.pretrain(env, trace_path)
    states_after_pretrain = len(learner.v_dict)
    pairs_after_pretrain = learner.get_size()

    learner.train(env, num_samples)
    t1 = time.time()
    suffix = "-o" + trace_path.split("-")[-1].split(".")[0] if "-" in trace_path else "-oracle"
    out_file = output_pref + suffix + '.agcel'
    learner.dump_value_function(out_file)
    print(f'  Time            : {t1 - t0:.2f} s')
    print(f'  States          : {states_after_pretrain} -> {len(learner.v_dict)}')
    print(f'  (S,A) Pairs     : {pairs_after_pretrain} -> {learner.get_size()}')
    print(f'  Value Function  : {out_file}')

def run_cold():
    """Train a Q-table without a trace and write its value function."""
    print('\nMethod: Cold (No Oracle)')
    print('-' * 40)

    learner = QLearner()
    t2 = time.time()
    learner.train(env, num_samples)
    t3 = time.time()
    out_file = output_pref + "-c.agcel"
    learner.dump_value_function(out_file)
    print(f'  Time            : {t3 - t2:.2f} s')
    print(f'  States          : {len(learner.v_dict)}')
    print(f'  (S,A) Pairs     : {learner.get_size()}')
    print(f'  Value Function  : {out_file}')

def run_dqn(learning_rate=5e-4,
            gamma=0.95,
            tau=0.01,
            epsilon_end=0.05,
            epsilon_decay=0.0005,
            target_update_frequency=50,
            goal_ratio=0.2,
            batch_size=64,
            buffer_size=10000,
            sweep_suffix=None):
    """Train a deep Q-network, write it with its vocabulary, and return the learner.

    The parameters are those of DQNLearner. With sweep_suffix, the names of the files written end
    in this suffix.
    """
    print('\nMethod: DQN')
    print('-' * 40)
    
    vocab = build_vocab(env)
    dqn = DQNLearner(
        state_encoder=make_encoder(vocab),
        input_dim=len(vocab),       # input_dim = len(vocab) = number of propositions
        num_actions=len(env.rules), # output_dim = num_actions = len(env.rules) = number of rules
        learning_rate=learning_rate,
        gamma=gamma,
        tau=tau,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
        target_update_frequency=target_update_frequency,
        goal_ratio=goal_ratio,
        batch_size=batch_size,
        buffer_size=buffer_size
    )

    t4 = time.time()
    episode_rewards, episode_lengths = dqn.train(
        env=env,
        n_episodes=num_samples,
        max_steps=10000
    )
    t5 = time.time()
    
    if sweep_suffix:
        model_file = output_pref + f"-c-d-{sweep_suffix}.pt"
        vocab_file = output_pref + f"-c-v-{sweep_suffix}.json"
    else:
        model_file = output_pref + "-c-d.pt"
        vocab_file = output_pref + "-c-v.json"

    dqn.save(model_file)

    with open(vocab_file, 'w') as f:
        json.dump(vocab, f)

    print(f'  Time            : {t5 - t4:.2f} s')

    if len(episode_rewards) > 0:
        success_count = sum(1 for r in episode_rewards if r > 1e-7)
        print(f'  Success Rate    : {success_count / len(episode_rewards):.1%} ({success_count}/{len(episode_rewards)})')

        if success_count > 0:
            successful_lengths = [episode_lengths[i] for i in range(len(episode_rewards)) if episode_rewards[i] > 1e-7]
            print(f'  Success Steps   : min={np.min(successful_lengths)}, max={np.max(successful_lengths)}, mean={np.mean(successful_lengths):.1f}')

        print(f'  Avg Reward      : {(sum(episode_rewards[-100:]) / min(100, len(episode_rewards))):.3f} (last 100)')
        print(f'  All Steps       : min={np.min(episode_lengths)}, max={np.max(episode_lengths)}, mean={np.mean(episode_lengths):.1f}')

    print(f'  Model           : {os.path.basename(model_file)}')
    print(f'  Vocab           : {os.path.basename(vocab_file)}')
    return dqn

if __name__ == "__main__":
    model_path   = sys.argv[1]
    init_term    = sys.argv[2]
    goal_prop    = sys.argv[3]
    num_samples  = int(sys.argv[4])
    output_pref  = sys.argv[5]

    # AGCEL_SEED fixes the seeds; without it, results vary between runs
    _seed = os.environ.get("AGCEL_SEED")
    if _seed is not None:
        _seed = int(_seed)
        import random as _random, torch as _torch
        _random.seed(_seed); np.random.seed(_seed); _torch.manual_seed(_seed)
        print(f'  Seed            : {_seed}')

    trace_path = None
    sweep_mode = False
    
    # default hyperparameters
    learning_rate=5e-4
    gamma=0.95
    tau=0.01
    epsilon_end=0.05
    epsilon_decay=0.0005
    target_update_frequency=50
    goal_ratio = 0.3
    batch_size = 64
    buffer_size = 10000

    # sweep mode hyperparameters
    if len(sys.argv) > 6 and sys.argv[6] == "sweep":
        sweep_mode = True
        learning_rate = float(sys.argv[7])
        gamma = float(sys.argv[8])
        tau = float(sys.argv[9])
        epsilon_end = float(sys.argv[10])
        epsilon_decay = float(sys.argv[11])
        target_update_frequency = int(sys.argv[12])
        goal_ratio = float(sys.argv[13])
        batch_size = int(sys.argv[14])
        buffer_size = int(sys.argv[15])
        sweep_suffix = f"lr{learning_rate}-g{gamma}-t{tau}-e{epsilon_end}-d{epsilon_decay}-f{target_update_frequency}-gr{goal_ratio}-bs{batch_size}-buf{buffer_size}"
    # oracle trace path if given
    elif len(sys.argv) > 6:
        trace_path = sys.argv[6]

    mode = os.environ.get("MODE")
    if mode:
        maude.init()
        maude.load(model_path)
        m = maude.getCurrentModule()
        env = MaudeEnv(m, goal_prop, lambda: init_term)

        # experiment metadata
        if mode == "oracle" or (mode == "cold" and trace_path is None):
            print('\nExperiment')
            print(f'  Module          : {m}')
            print(f'  Init            : {init_term}')
            print(f'  Goal            : {goal_prop}')
            print(f'  Samples         : {num_samples}')
            if trace_path and not sweep_mode:
                print(f'  Trace           : {trace_path}')
            print(f'  Output          : {output_pref}')

        if mode == "oracle":
            if trace_path is None:
                print("[WITH ORACLE] skipped (no trace provided)")
            else:
                run_oracle()
        elif mode == "cold":
            run_cold()
        elif mode == "dqn":
            dqn = run_dqn(
                learning_rate=learning_rate,
                gamma=gamma,
                tau=tau,
                epsilon_end=epsilon_end,
                epsilon_decay=epsilon_decay,
                target_update_frequency=target_update_frequency,
                goal_ratio=goal_ratio,
                batch_size=batch_size,
                buffer_size=buffer_size,
                sweep_suffix=sweep_suffix if sweep_mode else None
            )
            compare_qtable_dqn(output_pref + '-c', dqn, m)
        sys.exit(0)

    # sweep mode: only run DQN
    if sweep_mode:
        envp = os.environ.copy()
        envp["MODE"] = "dqn"
        p = subprocess.run(
            [sys.executable] + sys.argv,
            env=envp, capture_output=True, text=True
        )
        if p.stdout: print(p.stdout, end="")
        if p.stderr: print(p.stderr, file=sys.stderr, end="")
        sys.exit(0)
    
    # normal mode: run oracle (if trace is given), cold, dqn
    modes = []
    if trace_path is not None:
        modes.append("oracle")
    modes += ["cold", "dqn"]

    for mname in modes:
        envp = os.environ.copy()
        envp["MODE"] = mname
        args = [sys.executable, sys.argv[0], model_path, init_term, goal_prop, str(num_samples), output_pref]
        
        if trace_path:
            args.append(trace_path)

        p = subprocess.run(
            args,
            env=envp, capture_output=True, text=True
        )
        if p.stdout: print(p.stdout, end="")
        if p.stderr: print(p.stderr, file=sys.stderr, end="")