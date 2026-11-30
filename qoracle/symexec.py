# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Quantag IT Solutions GmbH
"""Turn a function's control flow into one straight-line logic network.

A circuit has no jumps: in superposition, every path runs. So the function is executed on all paths
at once. Each basic block gets an activity predicate (a literal: "execution is here"); a branch splits
the predicate between its two successors; where paths meet, register values are merged with the
predicates (x = p1 & x1 ^ p2 & x2, the predicates being mutually exclusive). Loops are unrolled: the
back edges of the control-flow graph are counted, and copy k of a block is the block after k back
edges. A path that still wants to loop after `bound` back edges sets the `unfinished` literal, which
verification requires to be false for every tested input.
"""
from .xag import FALSE, TRUE
from . import a64, x64

ARCHES = {"aarch64": a64, "x86_64": x64}


class Function:
    """A decoded function: instructions, basic blocks, and its back edges."""

    def __init__(self, code, base, name, memory=(), arch="aarch64"):
        self.memory = list(memory)
        self.arch = ARCHES[arch]
        self.name, self.base, self.end = name, base, base + len(code)
        self.insns = self.arch.decode(code, base)
        for i in self.insns:
            self.arch.check(i)
        self.at = {i.addr: k for k, i in enumerate(self.insns)}
        leaders = {base}
        for k, i in enumerate(self.insns):
            if i.is_branch:
                for t in i.targets:
                    if not base <= t < self.end:
                        raise a64.Unsupported(f"a jump out of the function (a tail call?) {i.where()}")
                    leaders.add(t)
                if k + 1 < len(self.insns):
                    leaders.add(self.insns[k + 1].addr)
        starts = sorted(leaders)
        self.blocks = {}                       # start address -> list of instructions
        for j, s in enumerate(starts):
            stop = starts[j + 1] if j + 1 < len(starts) else self.end
            self.blocks[s] = [i for i in self.insns if s <= i.addr < stop]
        # successors: (target, kind) with kind 'taken' / 'fall'
        self.succ = {}
        for s, body in self.blocks.items():
            last = body[-1]
            nxt = last.addr + last.size
            if last.is_ret:
                self.succ[s] = []
            elif last.uncond:
                self.succ[s] = [(last.targets[0], "taken")]
            elif last.is_branch:
                self.succ[s] = [(last.targets[0], "taken"), (nxt, "fall")]
            else:
                if nxt >= self.end:
                    raise a64.Unsupported(f"the code runs past the end of {name}")
                self.succ[s] = [(nxt, "fall")]
        # back edges: depth-first search from the entry
        self.back, state = set(), {}
        order = []

        def dfs(u):
            state[u] = 1
            for v, kind in self.succ[u]:
                if state.get(v) == 1:
                    self.back.add((u, v, kind))
                elif v not in state:
                    dfs(v)
            state[u] = 2
            order.append(u)
        dfs(base)
        self.reachable = set(state)
        self.topo = order[::-1]                # blocks in an order where every forward edge goes forward

    @property
    def has_loops(self):
        return bool(self.back)


class NoStaticBound(Exception):
    """run(bound=None) gave up: some loop's exit depends on the input (or it runs longer than max_rounds)."""


def run(fn, g, args, bound=0, max_nodes=2_000_000, max_rounds=1024):
    """Execute fn on all paths. args: list of 64-literal words for x0, x1, ... Returns (x0 word at return,
    unfinished literal, number of block copies executed, the executor: ex.oob, ex.rom_bits).

    bound=None: no bound is given; unroll until every path has returned. That ends exactly when every loop's
    exit is decided by constants (the XAG folds the branch to TRUE or FALSE on every path), and then the loops
    have been unrolled as far as any input needs, by construction. ex.rounds is the bound found (the most jumps
    back on a path). Otherwise NoStaticBound, after max_rounds jumps back or max_nodes nodes."""
    arch = fn.arch
    ex = arch.Exec(g, fn.memory)
    regs = [[FALSE] * 64 for _ in range(arch.NREGS)]
    for k, w in enumerate(args):
        regs[arch.ARGS[k]] = list(w)
    init = arch.initial(regs, (FALSE,) * arch.NFLAGS, g) if hasattr(arch, "initial") else arch.State(regs, (FALSE,) * arch.NFLAGS)
    pending = {(fn.base, 0): [(TRUE, init)]}   # (block, copy) -> incoming (predicate, state)
    out = [FALSE] * 64
    done, unfinished, copies = FALSE, FALSE, 0
    static = bound is None
    if static:
        bound = max_rounds
    ex.rounds = 0
    for k in range(bound + 1):
        if static and not pending:
            break                                  # every path has returned
        ex.rounds = k
        for b in fn.topo:
            inc = pending.pop((b, k), None)
            if not inc:
                continue
            copies += 1
            active, st = merge(g, inc)
            if active == FALSE:
                continue
            ex.active = active
            body = fn.blocks[b]
            for ins in body[:-1] if body[-1].is_branch else body:
                ex.step(ins, st)
            last = body[-1]
            if last.is_branch:
                t = ex.branch(last, st)
                if t == "ret":
                    out = [g.XOR(o, g.AND(active, x)) for o, x in zip(out, st.x[arch.RET_REG])]
                    done = g.XOR(done, active)
                    continue
                preds = {"taken": g.AND(active, t), "fall": g.AND(active, t ^ 1)}
            else:
                preds = {"fall": active}
            for v, kind in fn.succ[b]:
                p = preds[kind]
                if p == FALSE:
                    continue
                if (b, v, kind) in fn.back:
                    if k == bound:
                        if static:
                            raise NoStaticBound(f"a loop still runs after {max_rounds} repetitions")
                        unfinished = g.XOR(unfinished, p)       # wants another iteration: bound too small
                        continue
                    key = (v, k + 1)
                else:
                    key = (v, k)
                pending.setdefault(key, []).append((p, st))
            if len(g.kind) > max_nodes:
                if static:
                    raise NoStaticBound(f"the logic network grew beyond {max_nodes} nodes")
                raise a64.Unsupported(f"the logic network grew beyond {max_nodes} nodes (loop bound {bound})")
    return out, unfinished, copies, ex


def merge(g, inc):
    """Join the incoming paths of a block: predicates are mutually exclusive."""
    if len(inc) == 1:
        p, st = inc[0]
        return p, st.copy()
    active = g.XOR_all(p for p, _ in inc)
    states = [s for _, s in inc]
    x = []
    for r in range(len(states[0].x)):
        words = [s.x[r] for s in states]
        if all(wd is words[0] or wd == words[0] for wd in words[1:]):
            x.append(words[0])
            continue
        x.append([lits[0] if all(l == lits[0] for l in lits) else
                  g.XOR_all(g.AND(p, l) for (p, _), l in zip(inc, lits)) for lits in zip(*words)])
    nz = tuple(f[0] if all(v == f[0] for v in f) else g.XOR_all(g.AND(p, v) for (p, _), v in zip(inc, f))
               for f in zip(*(s.nzcv for s in states)))
    out = type(states[0])(x, nz)
    if hasattr(out, "mem"):                       # the stack (x86-64): bytes merged like registers; unwritten is 0
        for a in set().union(*(s.mem for s in states)):
            zero = [FALSE] * len(next(s.mem[a] for s in states if a in s.mem))   # a byte, or a q register
            bs = [s.mem.get(a, zero) for s in states]
            out.mem[a] = bs[0] if all(b == bs[0] for b in bs) else [
                lits[0] if all(l == lits[0] for l in lits) else g.XOR_all(g.AND(p, l) for (p, _), l in zip(inc, lits))
                for lits in zip(*bs)]
    return active, out
