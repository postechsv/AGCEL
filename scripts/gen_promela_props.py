#!/usr/bin/env python3
"""Generate lists of propositions about what the processes of a PROMELA model execute.

The computation of a process is the list of items it has still to execute. The generator takes
the computation of each process in the initial configuration and follows the rules of the
semantics that act on it. It evaluates no guard and visits no state of the model, so a list can
contain a computation that the model never reaches. It stops with an error at process creation,
declarations and goto.

Usage:
    gen_promela_props.py gen <tag> <bench> <arm>
    gen_promela_props.py sizes [BENCH ...] [--arms ARM ...]
    gen_promela_props.py check [BENCH ...] [--arms ARM ...] [--cap N]

The command gen writes the lists of one arm, and sizes prints how long the lists are. The
command check tests whether the lists cover every computation found by enumerating up to N
states of the model; it needs an experiment driver that is not part of the repository.

Arguments:
    tag: Folder for the files, under the output folder.
    bench: dining, filter, qlock, onethirdrule, chan or bakery for a two-process model of
        benchmarks-promela, or <family>-<n> for a model of gen_promela_bench.py.
    arm: Kind of list. A number <n> is the number of leading items that are compared.
        execL: The rule applied last.
        execK<n>: The rule applied last, and the computation it was applied to.
        kpre<n>: The computations of single processes, next to the propositions of the model.
        kitem<n>: The computations of single processes, next to the goal alone.
        krole<n>: Whether some process is at a position of its program. Processes whose
            programs differ only in names and numbers share their positions.
        kroleq<n>: Also whether at least two processes, and whether all of them, are there.
        khead<n>: As krole<n>, without what follows the first statement of a branch.
        klabel<n>: As krole<n>, with the rules that can act next as positions.
        focus<k>: The positions of each process 0 to k - 1, and as kroleq1 for the others.

Environment:
    AGCEL_EXT_OUT: Output folder, out/ext by default.

Files written by gen, under <output folder>/<tag>:
    models/<bench>_<arm>.props.maude: The lists, as a module ARM-PROPS.
    models/<bench>_<arm>.props.maude.json: Their sizes and a description of the input.
    models/<bench>-analysis.maude: The model, if it is generated.
    wrappers/<bench>_<arm>.collect.maude: The module from which the lists are generated.
"""

import argparse, hashlib, json, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_promela_bench as bench_gen

REPO = bench_gen.REPO
OUT = os.environ.get('AGCEL_EXT_OUT') or os.path.join(REPO, 'out', 'ext')

LOAD_RULE = {'_;_': 'load-seq', 'atomic`{_`}': 'load-atomic', 'if_fi': 'load-if', 'do_od': 'load-do',
             'goto_': 'load-goto', 'break': 'load-break'}
NOT_COVERED = ('#wait', '#done', '#run', '#init', '#repeat', '#proctype', '#activeProctype', '#activeN', '#globals',
               '#freeze', '#sendMsg')
BRANCH, BRANCHES, NO_BRANCH = '@`[_`]', '__', '.BranchSet'
# variables that stand for run-time values in an item
V_INDEX, V_VALUE, V_CHAN, V_MSG, V_RECV, V_PID, V_REST = ('IV:Value', 'AV:Value', 'CV:Value', 'MV:ValueList', 'RV:Value',
                                                         'TI:Int', 'KC:K')
ROLE_ID, ROLE_NUM = "'ROLE", 900000
TOKEN = re.compile(r"('[^\s,()\[\]{}`]+)|(s_\^\d+\(0\)|s_\(0\)|(?<![\w^'.:])0(?![\w(]))")

AUX = '''
mod PROPS-GEN-AUX is
  inc {module} .
  op isVal : Expr -> Bool .
  eq isVal(V:Value) = true .
  eq isVal(E:Expr) = false [owise] .
  op isBasic : K -> Bool .
 ceq isBasic(BS:BasicStmt) = true if not (BS:BasicStmt :: Value) /\\ not (BS:BasicStmt :: Decl) .
  eq isBasic(K:K) = false [owise] .
endm
'''


def parse_arm(arm):
    """Return the settings of an arm as a dict.

    Returns:
        obs: Module that defines the observation, or None if it consists of the generated lists.
        focus: List of focus pids, or None if the observation is MODEL-PLAIN.
        hook: Whether PROMELA-OBS-GEN, the module that binds rules to processes, is included.
        act: Whether the recording semantics is used.
        ksize: Value of propKsize, or None.
        lists: Names of the generated lists in the observation.
        goal_only: Whether the goal is the only other proposition in the observation.

    Raises:
        ValueError: If the arm is unknown.
    """
    hook = not arm.endswith('-nohook')
    a = arm[:-len('-nohook')] if not hook else arm
    std = dict(obs='MODEL-FOCUS', focus=[], hook=False, act=False, ksize=None, lists=[], goal_only=False)
    if a == 'plain':
        return dict(std, obs='MODEL-PLAIN', focus=None)
    if a == 'mt':
        return dict(std, hook=hook)
    if a[:1] == 'f' and a[1:].isdigit():
        return dict(std, focus=[int(c) for c in a[1:]], hook=hook)
    f = re.fullmatch(r'focus(\d+)', a)
    if hook and f:   # the goal, the positions of the focus processes and the role lists of the others
        return dict(std, obs=None, focus=list(range(int(f.group(1)))), ksize=1, goal_only=True,
                    lists=['kFocProps', 'kRoleNFProps', 'kRoleNF2Props', 'kRoleNFAllProps'])
    m = re.fullmatch(r'(execK|act|kpre|kitem|kroleq|krole|khead|klabel)(\d+)', a)
    if hook and a == 'execL':
        return dict(std, obs=None, act=True, ksize=0, lists=['execLProps'])
    if hook and m and m.group(1) == 'execK':
        return dict(std, obs=None, act=True, ksize=int(m.group(2)), lists=['execLProps', 'execKProps'])
    if hook and m and m.group(1) == 'act':
        return dict(std, act=True, ksize=int(m.group(2)))
    if hook and m and m.group(1) == 'kpre':
        return dict(std, obs=None, ksize=int(m.group(2)), lists=['kPreProps'])
    if hook and m:   # the goal and generated lists only
        lists = {'kitem': ['kPreProps'], 'kroleq': ['kRoleProps', 'kRole2Props', 'kRoleAllProps']}.get(m.group(1), ['kRoleProps'])
        return dict(std, obs=None, ksize=int(m.group(2)), lists=lists, goal_only=True)
    raise ValueError(f'unknown arm {arm!r}')


def graph_of(arm):
    """Return the name of the transition system of an arm, "base" or "act-k<propKsize>"."""
    p = parse_arm(arm)
    return f"act-k{p['ksize']}" if p['act'] else 'base'


def props_file(out, bench, arm):
    """Return the path of the lists of an arm."""
    return os.path.join(out, 'models', f'{bench}_{arm}.props.maude')


def wrapper(out, bench, arm, collect=False):
    """Write the module that combines a benchmark with an arm, and return its path.

    Lists that do not exist yet are generated first.

    Args:
        out: Folder of the files.
        bench: Benchmark name.
        arm: Arm name.
        collect: Whether to leave out the generated lists, for the module they are generated from.
    """
    p = parse_arm(arm)
    path, test, goal = bench_gen.bench_info(out, bench, p['act'])
    focus, lists = p['focus'], [] if collect else p['lists']
    L = [f'load {path} .']
    incs = [test] + ([p['obs'] or 'MODEL-FOCUS'] if not lists else [])
    if p['act']:
        L.append(f"mod FOCUS-ACT is\n  inc PROMELA-FOCUS .\n  eq focusIds = {', '.join(map(str, focus)) or 'mt'} .\nendm")
        incs.append('FOCUS-ACT')
    elif focus:
        ids = ''.join(map(str, focus))
        L.append(f"mod FOCUS-{ids} is\n  inc PROMELA-AGCEL .\n  eq focusIds = {', '.join(map(str, focus))} .\nendm")
        incs.append(f'FOCUS-{ids}')
    elif focus is not None:
        incs.append('FOCUS-MT')
    if p['ksize'] is not None:
        L.append(f"mod KSIZE-{p['ksize']} is\n  inc PROMELA-ACTION .\n  eq propKsize = {p['ksize']} .\nendm")
        incs.append(f"KSIZE-{p['ksize']}")
    if p['hook']:
        incs.append('PROMELA-OBS-GEN')
    obs = ''
    if lists:
        props = props_file(out, bench, arm)
        if not os.path.exists(props):   # generated from the program text, in a process of its own
            r = subprocess.run([sys.executable, os.path.abspath(__file__), 'gen', os.path.basename(out), bench, arm],
                               capture_output=True, text=True, env=dict(os.environ, AGCEL_EXT_OUT=os.path.dirname(out)))
            if r.returncode:
                raise RuntimeError(f'props {bench} {arm}: ' + r.stderr[-2000:])
        L.append(f'load {props} .')
        incs.append('ARM-PROPS')
        hand = [goal] if p['goal_only'] else ['pidObs', 'plainProps']
        obs = f"  var S : State .\n  eq obs(S) = < obsUpto(S, {' ; '.join(hand + lists)}) > .\n"
    kind = 'COLLECT' if collect else 'RUN'
    L.append(f'mod {kind}-{bench.upper()}-{arm.upper()} is\n' + ''.join(f'  inc {i} .\n' for i in incs) + obs + 'endm')
    w = os.path.join(out, 'wrappers', f'{bench}_{arm}' + ('.collect' if collect else '') + '.maude')
    bench_gen.write_if_changed(w, '\n'.join(L) + '\n')
    return w


def need_driver():
    """Return the experiment driver that check needs, or exit with a message if it is missing."""
    try:
        import run_extended_exp
    except ModuleNotFoundError as e:
        if e.name != 'run_extended_exp':
            raise
        sys.exit('gen_promela_props.py check needs scripts/run_extended_exp.py: the reference enumeration of the coverage '
                 'check is collect_props() and explore() of that experiment driver, an operations script that is kept in '
                 'local working trees only and is missing here. The gen and sizes commands do not need it.')
    return run_extended_exp


class Unsupported(Exception):
    """Signal a computation that the generator does not cover."""

    pass


def join(items):
    """Return the computation with the given items as a prefix term."""
    if not items: return '.K'
    s = items[-1]
    for x in reversed(items[:-1]):
        s = f'_~>_({x}, {s})'
    return s


def comma(items):
    """Return the expression list with the given items as a prefix term."""
    if not items: return 'nil'
    s = items[-1]
    for x in reversed(items[:-1]):
        s = f'_`,_({x}, {s})'
    return s


class Closure:
    """Compute every computation that a process can reach.

    Args:
        m: Maude module that includes PROPS-GEN-AUX.
        next_pid: The nextPid of the initial configuration, as a term.
        rendezvous: Whether the model has a rendezvous channel.
    """

    def __init__(self, m, next_pid, rendezvous):
        self.m, self.next_pid, self.hs = m, next_pid, rendezvous
        self.cache = {}

    def term(self, s):
        """Return the reduced Maude term of a string."""
        t = self.m.parseTerm(s)
        if t is None:
            raise ValueError('cannot parse: ' + s[:300])
        t.reduce()
        return t

    red = term

    def items(self, t):
        """Return the items of a computation as a tuple of strings."""
        s = str(t.symbol())
        if s == '.K': return ()
        if s == '_~>_': return tuple(x.prettyPrint(0) for x in t.arguments())
        return (t.prettyPrint(0),)

    def is_true(self, s):
        """Return whether a Boolean term reduces to true."""
        return self.red(s).prettyPrint(0) == 'true'

    def args(self, s):
        """Return the arguments of a term as strings."""
        t = self.term(s)
        return [x.prettyPrint(0) for x in t.arguments()]

    def steps(self, k):
        """Return (rule label, next computation) for every rule that acts on the computation k."""
        if not k: return []
        head, rest = k[0], list(k[1:])
        sym = str(self.term(head).symbol())
        out = []
        after = lambda s: self.items(self.red(s))
        if sym in NOT_COVERED:
            raise Unsupported(f'a computation starts with {sym}: process creation and declarations are not covered')
        if sym in LOAD_RULE or self.is_true(f'isBasic({head})'):
            first = f'split({head})' if sym == '_;_' else head
            for b in ('true', 'false'):
                out.append((LOAD_RULE.get(sym, 'load-basic'), after(f'load({b}, {join([first] + rest)})')))
            if sym == 'break' and rest:
                nxt = str(self.term(rest[0]).symbol())
                out.append(('break', tuple(rest[1:])) if nxt == 'do_od' else ('break-prop', (head, *rest[1:])))
            if sym == 'goto_':
                raise Unsupported('goto: the goto map of a proctype is not covered')
        elif sym in (BRANCH, BRANCHES):
            for b in ([head] if sym == BRANCH else self.args(head)):
                bt = self.term(b)
                inner = self.items(list(bt.arguments())[0])
                bs, kl = inner[0], list(inner[1:])
                out.append(('fire', after(join([f'effect({bs}, {self.next_pid})'] + kl + rest))))
                bsym = str(self.term(bs).symbol())
                if self.hs and bsym == '_!_':
                    out.append(('hs-fire', (f'{BRANCH}({join(["#_(true)"] + kl)})', *rest)))
                if self.hs and bsym == '_?_':
                    el = self.args(bs)[1]
                    msg = f'#recvMsg({el}, m({V_MSG}))'
                    out.append(('hs-fire', (f'#toss({V_PID})', msg, *kl)))
                    out.append(('hs-fire', (msg, *kl)))
        elif sym == '#rel':
            out.append(('rel', tuple(rest)))
        elif sym == '#toss':
            if rest and str(self.term(rest[0]).symbol()) == '#rel':
                out.append(('toss2', tuple(rest[1:])))
            elif rest:
                out.append(('toss1', (rest[0], head, *rest[1:])))
        elif sym == '#assign':
            x, i, v = self.args(head)
            if not self.is_true(f'isVal({i})'):
                out.append(('assign-eval-index', (f'#assign({x}, {V_INDEX}, {v})', *rest)))
            elif not self.is_true(f'isVal({v})'):
                out.append(('assign-eval-value', (f'#assign({x}, {i}, {V_VALUE})', *rest)))
            else:
                out += [('assign-store', tuple(rest)), ('assign-chan', tuple(rest))]
        elif sym == '#send':
            c, el = self.args(head)
            if not self.is_true(f'isVal({c})'):
                out.append(('send-eval-chan', (f'#send({V_CHAN}, {el})', *rest)))
            else:
                out.append(('send-push', tuple(rest)))
        elif sym == '#recv':
            c, el = self.args(head)
            if not self.is_true(f'isVal({c})'):
                out.append(('recv-eval-chan', (f'#recv({V_CHAN}, {el})', *rest)))
            else:
                out.append(('recv-pop', (f'#recvMsg({el}, m({V_MSG}))', *rest)))
        elif sym == '#recvMsg':
            el = self.term(self.args(head)[0])
            es = [] if str(el.symbol()) == 'nil' else ([x.prettyPrint(0) for x in el.arguments()]
                                                         if str(el.symbol()) == '_`,_' else [el.prettyPrint(0)])
            if not es:
                out.append(('recvMsg-done', tuple(rest)))
            else:
                e, more = es[0], es[1:]
                nxt = f'#recvMsg({comma(more)}, m({V_MSG}))' if more else '#recvMsg(nil, m(nil))'
                esym = str(self.term(e).symbol())
                if self.is_true(f'isVal({e})'):
                    out.append(('recvMsg-match', (nxt, *rest)))
                elif esym == '_`[_`]':
                    x, i = self.args(e)
                    out.append(('recvMsg-assign', (f'#assign({x}, {i}, {V_RECV})', nxt, *rest)))
                else:
                    out.append(('recvMsg-assign-simple', (f'#assign({e}, #_(0), {V_RECV})', nxt, *rest)))
        return out

    def close(self, k0):
        """Return a dict from every computation reachable from k0 to the rules that act on it."""
        k0 = tuple(k0)
        if k0 in self.cache: return self.cache[k0]
        seen, todo = {}, [k0]
        while todo:
            k = todo.pop()
            if k in seen: continue
            st = self.steps(k)
            seen[k] = sorted({l for l, _ in st})
            todo += [n for _, n in st if n not in seen]
        self.cache[k0] = seen
        return seen

    def prefix(self, k, n):
        """Return the first n items of the computation k in prefix form and in readable form."""
        t = self.red(f'prefix({join(list(k))}, {n})')
        return t.prettyPrint(0), ' '.join(str(t).split())


def processes(m):
    """Return the processes of the initial configuration.

    Returns:
        A dict from pid to computation, the term of nextPid, and whether the model has a
        rendezvous channel.
    """
    t = m.parseTerm('init'); t.reduce()
    procs, npid, hs = {}, None, False
    for cell in list(t.arguments())[0].arguments():
        c = str(cell.symbol())
        if c == 'nextPid':
            npid = list(cell.arguments())[0].prettyPrint(0)
        elif c == 'procs':
            ps = list(cell.arguments())[0]
            for pr in ([ps] if str(ps.symbol()) == 'proc' else list(ps.arguments())):
                d = {str(x.symbol()): list(x.arguments())[0] for x in list(pr.arguments())[0].arguments()}
                procs[int(str(d['pid']))] = d['k']
                hs |= 'hs(' in d['env'].prettyPrint(0)
    return dict(sorted(procs.items())), npid, hs


def tokens(s):
    """Split a term into (kind, text) pairs.

    The kind is "q" for a quoted identifier, "n" for a numeral, and empty for the text between.
    """
    out, pos = [], 0
    for mt in TOKEN.finditer(s):
        out.append(('', s[pos:mt.start()]))
        out.append(('q' if mt.group(1) else 'n', mt.group(0)))
        pos = mt.end()
    out.append(('', s[pos:]))
    return out


def numeral(n):
    """Return the prefix form of a natural number."""
    return '0' if n == 0 else 's_(0)' if n == 1 else f's_^{n}(0)'


def templates(texts):
    """Group processes whose computations differ only in names and numbers.

    Args:
        texts: Dict from pid to the text of its computation.

    Returns:
        One (template, roles) for each group. The template has a role token in every place where
        the processes differ, and roles maps each pid to its own token for every role token.
    """
    shape = {}
    for pid, s in texts.items():
        tk = tokens(s)
        assert ROLE_ID not in s and not any(k == 'n' and len(x) > 9 for k, x in tk), 'a name or number of the model looks like a role'
        shape.setdefault(tuple((k, x if not k else None) for k, x in tk), []).append((pid, tk))
    out = {}
    for group in shape.values():
        n = len(group[0][1])
        varying = [i for i in range(n) if group[0][1][i][0] and len({tk[i][1] for _, tk in group}) > 1]
        for pid, tk in group:
            role, parts = {}, [x for _, x in tk]
            for i in varying:
                kind, x = tk[i]
                if (kind, x) not in role:
                    r = len(role) + 1
                    role[kind, x] = f'{ROLE_ID}{r}' if kind == 'q' else numeral(ROLE_NUM + r)
                parts[i] = role[kind, x]
            out.setdefault(''.join(parts), {})[pid] = {r: x for (_, x), r in role.items()}
    return sorted(out.items())


def instance(item, sub):
    """Return a template item with its role tokens replaced as in the dict sub."""
    return ''.join(sub.get(x, x) if k else x for k, x in tokens(item))


def readable_roles(s):
    """Return a readable item with its role tokens written as <1>, <2> and so on."""
    s = re.sub(r"'ROLE(\d+)", r'<\1>', s)
    return re.sub(r'\b9000(\d\d)\b', lambda mt: f'<{int(mt.group(1))}>', s)


def head_only(c, item):
    """Return an item with a variable for what follows the first statement of each branch."""
    sym = str(c.term(item).symbol())
    if sym not in (BRANCH, BRANCHES):
        return item
    bs = []
    for i, b in enumerate([item] if sym == BRANCH else c.args(item)):
        bt = c.term(b)
        inner = c.items(list(bt.arguments())[0])
        bs.append(f'{BRANCH}(_~>_({inner[0]}, KC{i + 1}:K))')
    s = bs[-1]
    for x in reversed(bs[:-1]):
        s = f'__({x}, {s})'
    return s


def item_block(fn, prop, items, about):
    """Return the lines that define the numbered propositions of a list.

    Args:
        fn: Maude function that relates a number to its item.
        prop: Name of the proposition, for the comments.
        items: Pairs of the prefix form and the readable form of an item.
        about: Comment lines for the head of the block.
    """
    L = [''] + [f'  --- {a}' for a in about]
    for i, (item, show) in enumerate(items, 1):
        L += [f'  --- {prop}({i}): {show}', f'  eq {fn}({i}, {item}) = true .']
    return L


def plist(name, prop, n):
    """Return the lines that define the list called name with prop(1) to prop(n)."""
    return [f'  op {name} : -> PropList .',
            f'  eq {name} = ' + (' ; '.join(f'{prop}({i})' for i in range(1, n + 1)) or 'nil') + ' .']


def generate(m, kind, ksize, focus=()):
    """Return the lists of an arm as a module ARM-PROPS, and a dict that describes them.

    Args:
        m: Maude module of the model.
        kind: First part of an arm name with generated lists, as returned by arm_kind.
        ksize: Number of leading items compared.
        focus: Focus pids of the kind "focus".
    """
    import maude
    with tempfile.NamedTemporaryFile('w', suffix='.maude', delete=False) as f:
        f.write(AUX.format(module=str(m)))
    maude.load(f.name); os.unlink(f.name)
    ma = maude.getModule('PROPS-GEN-AUX')
    procs, npid, hs = processes(ma)
    c = Closure(ma, npid, hs)
    L = ['mod ARM-PROPS is', '  pr MODEL .']
    n = ksize or 0
    texts = {pid: join(list(c.items(kt))) for pid, kt in procs.items()}
    info = dict(provenance='generated', generator='scripts/gen_promela_props.py', kind=kind, ksize=ksize,
                processes=len(procs), rendezvous=hs, next_pid=npid,
                input_sha256=hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest(),
                statements={pid: len(c.items(c.red(f'split({t})'))) if str(c.term(t).symbol()) == '_;_' else 1
                            for pid, t in texts.items()})

    if kind in ('execL', 'execK', 'kpre', 'kitem'):
        comps = {}
        for pid, kt in procs.items():
            for k, labels in c.close(c.items(kt)).items():
                comps.setdefault(k, set()).update(labels)
        info['computations'] = len(comps)
        if kind in ('kpre', 'kitem'):
            items = dict(c.prefix(k, n) for k in comps)
            L += item_block('kItem', 'kAt', sorted(items.items()),
                            ['kAt(i): the computation of some process begins with item i (its first propKsize items).',
                             'A variable in an item stands for a value known only at run time.'])
            L += plist('kPreProps', 'kAt', len(items))
            info['sizes'] = dict(kPreProps=len(items))
        else:
            labels = sorted(r.getLabel() for r in m.getRules() if r.getLabel())
            L += ['', '  --- execP(l, *) for every rule label l of the semantics',
                  '  op execLProps : -> PropList .', '  eq execLProps = ' + ' ; '.join(f'execP({l}, *)' for l in labels) + ' .']
            info.update(sizes=dict(execLProps=len(labels)), labels=labels)
            if kind == 'execK':
                items = dict(c.prefix(k, n) for k, ls in comps.items() if ls)
                items.setdefault('.K', '.K')   # [loose] records an empty computation
                L += item_block('xItem', 'execAt', sorted(items.items()),
                                ['execAt(i): the process that acted last had a computation beginning with item i (its first',
                                 'propKsize items) before the step.'])
                L += plist('execKProps', 'execAt', len(items))
                info['sizes']['execKProps'] = len(items)
    else:
        tpl = templates(texts)
        pos, desc = {}, {}     # position -> {pid: items of that process}, description
        for text, subs in tpl:
            for k, labels in c.close(c.items(c.term(text))).items():
                item, show = c.prefix(k, n)
                if kind == 'klabel':
                    keys = [(l, f'about to apply [{l}]') for l in labels] or [('~', 'no rule acts on the computation')]
                elif kind == 'khead':
                    h = head_only(c, item)
                    keys = [(h, readable_roles(' '.join(str(c.term(h)).split())))]
                else:
                    keys = [(item, readable_roles(show))]
                for key, d in keys:
                    desc[key] = d
                    for pid, sub in subs.items():
                        one = head_only(c, item) if kind == 'khead' else item
                        pos.setdefault(key, {}).setdefault(pid, set()).add(instance(one, sub))
        order = sorted(pos)
        vocab = [f'rSome({j}): {desc[it]}' for j, it in enumerate(order, 1)]
        L += ['', '  --- positions: rItem(j, pid, K) says that K is position j as process pid has it']
        for j, it in enumerate(order, 1):
            L.append(f'  --- {vocab[j - 1]}')
            for pid, insts in sorted(pos[it].items()):
                L += [f'  eq rItem({j}, {pid}, {inst}) = true .' for inst in sorted(insts)]
        if kind == 'focus':
            foc = [f'rFoc({p}, {j})' for p in focus for j in range(1, len(order) + 1)]
            L += ['', '  --- rFoc(p, j): focus process p (pid p, in focusIds) is at position j',
                  '  op kFocProps : -> PropList .', '  eq kFocProps = ' + ' ; '.join(foc) + ' .']
            L += plist('kRoleNFProps', 'rSomeNF', len(order)) + plist('kRoleNF2Props', 'rTwoNF', len(order)) \
                + plist('kRoleNFAllProps', 'rAllNF', len(order))
            info['sizes'] = dict(kFocProps=len(foc), kRoleNFProps=len(order), kRoleNF2Props=len(order), kRoleNFAllProps=len(order))
            info.update(positions=len(order), focus=list(focus))
            vocab = [f'focus pids {", ".join(map(str, focus))}'] + vocab
        else:
            L += plist('kRoleProps', 'rSome', len(order))
            info['sizes'] = dict(kRoleProps=len(order))
        if kind == 'kroleq':
            L += plist('kRole2Props', 'rTwo', len(order)) + plist('kRoleAllProps', 'rAll', len(order))
            info['sizes'].update(kRole2Props=len(order), kRoleAllProps=len(order))
        info.update(templates=len(tpl), processes_per_template=[len(sb) for _, sb in tpl], vocabulary=vocab,
                    vocabulary_sha256=hashlib.sha256('\n'.join(vocab).encode()).hexdigest())
    return '\n'.join(L + ['endm', '']), info


KIND = re.compile(r'(execL)|(execK|kpre|kitem|kroleq|krole|khead|klabel)(\d+)')


def arm_kind(arm):
    """Return the kind and the propKsize of an arm with generated lists."""
    if re.fullmatch(r'focus\d+', arm):
        return 'focus', 1
    mt = KIND.fullmatch(arm)
    if not mt: raise ValueError(f'no generated lists for arm {arm!r}')
    return ('execL', 0) if mt.group(1) else (mt.group(2), int(mt.group(3)))


def write(out, bench, arm):
    """Write the lists of an arm and return the dict that describes them."""
    import maude
    maude.init(advise=False)
    maude.load(wrapper(out, bench, arm, collect=True))
    m = maude.getCurrentModule()
    kind, ksize = arm_kind(arm)
    body, info = generate(m, kind, ksize, parse_arm(arm)['focus'] if kind == 'focus' else ())
    info.update(bench=bench, arm=arm, graph=graph_of(arm))
    head = ['*** GENERATED by scripts/gen_promela_props.py from the program text -- do not edit by hand.',
            f'*** {bench}, arm {arm}: {info["graph"]}, propKsize {ksize}; sizes {info["sizes"]}', '']
    path = props_file(out, bench, arm)
    bench_gen.write_if_changed(path, '\n'.join(head) + body)
    bench_gen.write_if_changed(path + '.json', json.dumps(info))
    return info


CHECK_AUX = '''
mod PROPS-CHECK is
  inc {module} .
  sort PidItem PidItems .  subsort PidItem < PidItems .
  op noItems : -> PidItems [ctor] .
  op __ : PidItems PidItems -> PidItems [ctor assoc comm id: noItems] .
  op at : Int K -> PidItem [ctor] .
  op pidItems : GlobalState -> PidItems .
  op pidAux : KConfig -> PidItems .
  var I : Int . var K : K . vars INNER PR CFG : KConfig .
  eq pidItems([ procs(PR) CFG ]) = pidAux(PR) .
  eq pidAux(proc(pid(I) INNER k(K)) PR) = at(I, prefix(K, propKsize)) pidAux(PR) .
  eq pidAux(PR) = noItems [owise] .
endm
'''


def check(benches, arms, cap):
    """Print the coverage of the lists, and return whether they cover every enumerated computation.

    For role lists it also prints whether the sizes of a family share their vocabulary.
    """
    need_driver()
    ok, vocab = True, {}
    for b in benches:
        for arm in arms:
            r = subprocess.run([sys.executable, __file__, 'check1', b, arm, '--cap', str(cap)], capture_output=True, text=True,
                               env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
            line = [l for l in r.stdout.splitlines() if l.startswith('{')]
            if r.returncode or not line:
                ok = False
                print(f'{b} {arm}: FAILED to run: {(r.stdout + r.stderr)[-800:]}', flush=True); continue
            x = json.loads(line[-1])
            good = x['coverage'] == 1.0
            ok &= good
            print(f"{b} {arm}: sizes {x['sizes']}; reference ({x['reference']}, {x['states']} states"
                  + ('' if x['complete'] else ', NOT exhaustive: stopped at the cap') + f") finds {x['enumerated']}, "
                  f"covered {x['covered']}: coverage {x['coverage']:.3f}" + ('' if good else f" MISSING {x['missing'][:3]}")
                  + f"; generated but never found: {x['unused']}", flush=True)
            if 'vocabulary_sha256' in x:
                fam = b.partition('.')[0].rpartition('-')[0] or b
                vocab.setdefault((fam, arm), []).append((b, x['vocabulary_sha256'], x['sizes'].get('kRoleProps', x.get('positions'))))
    for (fam, arm), vs in sorted(vocab.items()):
        if len(vs) > 1:
            same = len({h for _, h, _ in vs}) == 1
            print(f"{fam} {arm}: vocabulary over {', '.join(b for b, _, _ in vs)}: "
                  + ('byte-identical' if same else 'DIFFERENT (' + ', '.join(f'{b}: {n} positions' for b, _, n in vs) + ')'))
    return ok


def check1(bench, arm, cap):
    """Print the coverage of the lists of one benchmark and arm as JSON."""
    import maude
    drv = need_driver()
    kind, ksize = arm_kind(arm)
    maude.init(advise=False)
    with tempfile.TemporaryDirectory() as work:
        for d in ('models', 'wrappers'): os.makedirs(os.path.join(work, 'gen', d))
        out = os.path.join(work, 'gen')
        info = write(out, bench, arm)
        maude.load(wrapper(out, bench, arm))       # the module a job runs, with the generated lists
        run = maude.getCurrentModule()
        size, used, miss, want = info['sizes'], set(), [], 0
        red = lambda m, s: (lambda t: (t.reduce(), t.prettyPrint(0))[1])(m.parseTerm(s))

        def judge(hit, show):
            nonlocal want
            want += 1
            used.update(hit)
            if not hit: miss.append(' '.join(show.split())[:240])
        if kind in ('execL', 'execK', 'kpre', 'kitem'):
            # the reference enumeration runs in a process of its own
            r = subprocess.run([sys.executable, os.path.join(HERE, 'run_extended_exp.py'), 'props', 'ref', bench, arm,
                                '--cap', str(cap), '--walks', '0'], capture_output=True, text=True,
                               env=dict(os.environ, AGCEL_EXT_OUT=work, PYTHONDONTWRITEBYTECODE='1'))
            line = [l for l in r.stdout.splitlines() if l.startswith('{')]
            if r.returncode or not line:
                sys.exit('collect_props failed: ' + (r.stdout + r.stderr)[-800:])
            ref = json.loads(line[-1])
            reference, states, complete = 'collect_props', ref['states'], ref['complete']
            for prop, show in sorted(ref['items'].items()):
                t = run.parseTerm(prop)
                op, a = str(t.symbol()), [x.prettyPrint(0) for x in t.arguments()]
                if op == 'execP':
                    if kind in ('execL', 'execK'): judge([a[0]] if a[0] in info['labels'] else [], show)
                elif op == 'execKP' and kind == 'execK':
                    judge([i for i in range(1, size['execKProps'] + 1) if red(run, f'xItem({i}, {a[1]})') == 'true'], show)
                elif op == 'kPre' and kind in ('kpre', 'kitem'):
                    judge([i for i in range(1, size['kPreProps'] + 1) if red(run, f'kItem({i}, {a[1]})') == 'true'], show)
            first = 'execKProps' if kind == 'execK' else next(iter(size))
            if kind == 'execK':   # labels and items are two lists: count the unused of both
                used_n = len([u for u in used if isinstance(u, int)])
                unused = (size['execKProps'] - used_n) + (size['execLProps'] - len([u for u in used if not isinstance(u, int)]))
            else:
                unused = size[first] - len(used)
        else:
            # role positions need the pid of each computation: enumerate here
            aux = os.path.join(work, 'check.maude')
            with open(aux, 'w') as f:
                f.write(CHECK_AUX.format(module=str(run)))
            maude.load(aux)
            m = maude.getModule('PROPS-CHECK')
            found = set()

            def note(i, key, t):
                r = m.parseTerm(f'pidItems({key})'); r.reduce()
                if str(r.symbol()) == 'at':
                    found.add(r.prettyPrint(0))
                elif str(r.symbol()) == '__':
                    found.update(x.prettyPrint(0) for x in r.arguments())
            st = drv.explore(m, cap=cap, on_state=note)
            reference, states, complete = 'enumeration with pids', st['states'], st['complete']
            npos = size['kRoleProps'] if 'kRoleProps' in size else info['positions']
            for x in sorted(found):
                t = m.parseTerm(x)
                pid, item = [a.prettyPrint(0) for a in t.arguments()]
                judge([i for i in range(1, npos + 1) if red(m, f'rItem({i}, {pid}, {item})') == 'true'],
                      f'process {pid}: ' + str(list(t.arguments())[1]))
            unused = npos - len(used)
        out_ = dict(bench=bench, arm=arm, sizes=size, enumerated=want, covered=want - len(miss),
                    coverage=(want - len(miss)) / want if want else 1.0, missing=miss, unused=unused,
                    reference=reference, states=states, complete=complete)
        if 'vocabulary_sha256' in info:
            out_['vocabulary_sha256'] = info['vocabulary_sha256']
        if 'positions' in info:
            out_['positions'] = info['positions']
        print(json.dumps(out_))


def sizes(benches, arms):
    """Print the input and the list sizes of every benchmark."""
    for b in benches:
        row = []
        for arm in arms:
            with tempfile.TemporaryDirectory() as work:
                r = subprocess.run([sys.executable, __file__, 'gen', 'sizes', b, arm], capture_output=True, text=True,
                                   env=dict(os.environ, AGCEL_EXT_OUT=work, PYTHONDONTWRITEBYTECODE='1'))
            line = [l for l in r.stdout.splitlines() if l.startswith('{')]
            if r.returncode or not line:
                row.append(f'{arm}: FAILED ({(r.stdout + r.stderr).strip().splitlines()[-1][:200]})'); continue
            x = json.loads(line[-1])
            if not row:
                row.append(f"{x['processes']} processes, statements per process {sorted(set(x['statements'].values()))}, "
                           f"rendezvous {x['rendezvous']}")
            row.append(f"{arm}: " + ', '.join(f'{k} {v}' for k, v in x['sizes'].items()))
        print(f'{b}: ' + ' | '.join(row), flush=True)


def main():
    """Run the command given on the command line."""
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    g = sp.add_parser('gen'); g.add_argument('tag'); g.add_argument('bench'); g.add_argument('arm')
    default_arms = ['execL', 'execK1', 'execK2', 'kpre1', 'kpre2', 'krole1', 'khead1', 'klabel1']
    default_benches = ['dining', 'filter', 'qlock', 'onethirdrule', 'chan', 'bakery', 'dining-3', 'filter-3', 'qlock-3',
                       'onethirdrule-3', 'dining-4', 'qlock-4']
    for name in ('check', 'sizes'):
        c = sp.add_parser(name); c.add_argument('benches', nargs='*', default=default_benches)
        c.add_argument('--arms', nargs='+', default=default_arms)
        c.add_argument('--cap', type=int, default=300000)
    o = sp.add_parser('check1'); o.add_argument('bench'); o.add_argument('arm'); o.add_argument('--cap', type=int, default=300000)
    a = ap.parse_args()
    if a.cmd == 'gen':
        out = os.path.join(OUT, a.tag)
        for d in ('models', 'wrappers'): os.makedirs(os.path.join(out, d), exist_ok=True)
        print(json.dumps(write(out, a.bench, a.arm)))
    elif a.cmd == 'check1':
        check1(a.bench, a.arm, a.cap)
    elif a.cmd == 'sizes':
        sizes(a.benches, a.arms)
    else:
        sys.exit(0 if check(a.benches, a.arms, a.cap) else 1)


if __name__ == '__main__':
    main()
