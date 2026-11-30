# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Quantag IT Solutions GmbH
"""qoracle against the AArch64 CPU, and against the x86-64 CPU (parts 2-4 again with --arch x86_64).

  1. Word operations of the logic network, exhaustively on small widths.
  2. Hand-written functions (arithmetic, division by constants and variables, shifts, comparisons,
     branches, loops, bit tricks, lookup tables and switch tables), at -O0..-O3 where the code stays register-only: every oracle is
     simulated on every input and compared with the machine code in the CPU emulator; work qubits
     must return to 0 and inputs must be unchanged.
  3. Random functions: random expressions with every C integer operator, conditionals and loops.
  4. Errors are reported: an index outside a table, writing memory, calls, a loop bound that is too
     small, phase mode with a multi-bit result.
  5. Phase oracles: Grover search with the is_root oracle finds the four square roots of 9 mod 16.
Run: python3 -m tests.test_oracles [random functions]"""
import os, random, subprocess, sys, tempfile, textwrap
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qoracle import build, OracleError
from qoracle.xag import XAG
from qoracle import sim

FUNCTIONS = r"""
int add3(int a, int b) { return (a + 3 * b) ^ (a >> 2); }
unsigned div7(unsigned x) { return x / 7 + (x & 0xf0) + (x << 5); }
int pick(int a, int b, int c) { return a > b ? a - c : b + (c << 2); }
long mixed(long a, int b) { return a * b + (unsigned char)b - (short)a; }
int popcount(int x) { int c = 0; while (x) { c += x & 1; x >>= 1; } return c; }
unsigned rem_or(unsigned a, unsigned b) { return (a % (b + 1)) | (a >> (b & 7)) | ((a & 0xf0) >> 4); }
int either(int a, int b) { return (a == 3 || b < 0) ? -a : ~b; }
int sdiv(int a, int b) { return b ? a / b : 0; }
int smod(int a, int b) { return b ? a % b : 1; }
unsigned gcd(unsigned a, unsigned b) { while (b) { unsigned t = a % b; a = b; b = t; } return a; }
int collatz(int n) { int s = 0; while (n > 1 && s < 20) { n = (n & 1) ? 3 * n + 1 : n / 2; s++; } return s; }
int isqrt(int n) { int r = 0; while ((r + 1) * (r + 1) <= n) r++; return r; }
int is_prime(int n) { if (n < 2) return 0; for (int d = 2; d * d <= n; d++) if (n % d == 0) return 0; return 1; }
unsigned rotl(unsigned x, unsigned k) { k &= 31; return (x << k) | (x >> ((32 - k) & 31)); }
int clamp(int x, int lo, int hi) { return x < lo ? lo : x > hi ? hi : x; }
int absdiff(int a, int b) { return a > b ? a - b : b - a; }
unsigned bitrev8(unsigned x) { unsigned r = 0; for (int i = 0; i < 8; i++) { r = (r << 1) | (x & 1); x >>= 1; } return r; }
int majority(int a, int b, int c) { return (a & b) | (a & c) | (b & c); }
unsigned long mulhi(unsigned long a, unsigned long b) { return (unsigned long)(((unsigned __int128)a * b) >> 64); }
int clz32(unsigned x) { return x ? __builtin_clz(x) : 32; }
int parity(unsigned x) { return __builtin_parity(x); }
int sign(int x) { return (x > 0) - (x < 0); }
int fib(int n) { int a = 0, b = 1; for (int i = 0; i < n; i++) { int t = a + b; a = b; b = t; } return a; }
static const unsigned char SB[16] = {0xC, 5, 6, 0xB, 9, 0, 0xA, 0xD, 3, 0xE, 0xF, 8, 4, 7, 1, 2};
unsigned sbox2(unsigned x) { return SB[x & 15] | SB[(x >> 4) & 15] << 4; }
static const short ST[8] = {-5, 3, -100, 7, 0, 1000, -1, 2};
long short_tab(unsigned x, long y) { return ST[x & 7] * y; }
static const unsigned SQ[8] = {0, 1, 4, 9, 16, 25, 36, 49};
unsigned sq_loop(unsigned x) { unsigned s = 0; while (x) { s += SQ[x & 7]; x >>= 3; } return s; }
int swtab(int x) { switch (x) { case 0: return 11; case 1: return 22; case 2: return 37; case 3: return 41;
                                case 4: return 59; case 5: return 63; default: return -1; } }
static const unsigned long BIG[4] = {0x0123456789abcdefUL, 0xfedcba9876543210UL, 42, 7};
unsigned long big_tab(unsigned x) { return BIG[x & 3] >> (x >> 2); }
"""

# (function, inputs, extra constant arguments placed by position: None = an input)
CASES = [
    ("add3", ["a:5s", "b:5s"]), ("div7", ["x:10"]), ("pick", ["a:4s", "b:4s", "c:4s"]), ("mixed", ["a:6s", "b:6s"]),
    ("popcount", ["x:10"]), ("rem_or", ["a:6", "b:6"]), ("either", ["a:5s", "b:5s"]), ("sdiv", ["a:6s", "b:5s"]),
    ("smod", ["a:6s", "b:5s"]), ("gcd", ["a:6", "b:6"]), ("collatz", ["n:6"]), ("isqrt", ["n:8"]),
    ("is_prime", ["n:8"]), ("rotl", ["x:8", "k:5"]), ("clamp", ["x:6s", "-5", "20"]), ("absdiff", ["a:6s", "b:6s"]),
    ("bitrev8", ["x:8"]), ("majority", ["a:4", "b:4", "c:4"]), ("mulhi", ["a:12", "b:4"]), ("clz32", ["x:12"]),
    ("parity", ["x:12"]), ("sign", ["x:8s"]), ("fib", ["n:4"]),
    ("sbox2", ["x:8"]), ("short_tab", ["x:3", "y:4s"]), ("sq_loop", ["x:9"]), ("swtab", ["x:4s"]), ("big_tab", ["x:6"]),
]


def word_ops():
    import itertools
    w = 5
    M = (1 << w) - 1
    g = XAG()
    A, B = g.inputs("a", w, w), g.inputs("b", w, w)
    outs = dict(add=g.add(A, B)[0], sub=g.sub(A, B)[0], mul=g.mul(A, B), udiv=g.udivmod(A, B)[0],
                urem=g.udivmod(A, B)[1], sdiv=g.sdiv(A, B))
    sx = lambda v: v - (1 << w) if v >> (w - 1) else v

    def ev(l, env, memo):
        n = l >> 1
        if n not in memo:
            k = g.kind[n]
            memo[n] = 0 if k == "const" else env[g.name[n]] if k == "in" else \
                (ev(g.a[n], env, memo) & ev(g.b[n], env, memo)) if k == "and" else (ev(g.a[n], env, memo) ^ ev(g.b[n], env, memo))
        return memo[n] ^ (l & 1)
    n = 0
    for a, b in itertools.product(range(1 << w), repeat=2):
        env = {("a", i): (a >> i) & 1 for i in range(w)}
        env.update({("b", i): (b >> i) & 1 for i in range(w)})
        memo = {}
        want = dict(add=(a + b) & M, sub=(a - b) & M, mul=(a * b) & M, udiv=a // b if b else 0, urem=a % b if b else a,
                    sdiv=(int(sx(a) / sx(b)) if b else 0) & M)
        for k, v in want.items():
            got = sum(ev(x, env, memo) << i for i, x in enumerate(outs[k]))
            assert got == v, (k, a, b, got, v)
            n += 1
    return n


def compile_cases(d, arch="aarch64"):
    src = os.path.join(d, "funcs.c")
    open(src, "w").write(FUNCTIONS)
    stats = dict(oracles=0, inputs=0, skipped=[])
    for opt in ("0", "1", "2", "3", "s"):
        for name, args in CASES:
            try:
                o = build(src, name, args, opt=opt, arch=arch)
            except OracleError as e:
                msg = str(e)
                if opt == "0" and arch == "aarch64" and ("fmov" in msg or "SIMD" in msg):
                    stats["skipped"].append(f"{name} -O0 (SIMD)")     # clang counts bits with vector code
                    continue
                if arch == "x86_64" and "jump table" in msg:
                    stats["skipped"].append(f"{name} -O{opt} (a jump table)")
                    continue
                raise AssertionError(f"{name} -O{opt}: {msg}")
            v = o.report["verification"]
            assert v["work_qubits_clean"] and v["inputs_unchanged"]
            stats["oracles"] += 1
            stats["inputs"] += v["inputs_tested"]
    return stats


OPS = ["+", "-", "*", "&", "|", "^", "<<", ">>", "/", "%", "<", "==", "!="]


def rand_expr(r, vars_, depth):
    if depth == 0 or r.random() < 0.25:
        return r.choice(vars_ + [str(r.randrange(-9, 30)), str(r.randrange(1, 300))])
    op = r.choice(OPS)
    a, b = rand_expr(r, vars_, depth - 1), rand_expr(r, vars_, depth - 1)
    if op in ("<<", ">>"):
        b = f"(({b}) & 7)"
    if op in ("/", "%"):
        b = f"(({b}) | 1)"                       # no division by zero, no INT_MIN / -1 trap in C
        if r.random() < 0.5:
            return f"((unsigned)({a}) {op} (unsigned)({b}))"
    if r.random() < 0.3:
        return f"(({a}) > ({b}) ? ({a}) {op} 1 : ({b}))" if op not in ("<<", ">>", "/", "%") else f"(({a}) {op} ({b}))"
    return f"(({a}) {op} ({b}))"


def random_functions(d, n, seed=11, arch="aarch64"):
    r = random.Random(seed)
    lines, cases = [], []
    for k in range(n):
        nv = r.randrange(1, 4)
        vs = ["a", "b", "c"][:nv]
        body = f"int r = {rand_expr(r, vs, 3)};"
        if r.random() < 0.4:
            body += f" for (int i = 0; i < (a & 3); i++) r = r * 3 + ({rand_expr(r, vs + ['i', 'r'], 2)});"
        body += " return r;"
        lines.append(f"int f{k}({', '.join('int ' + v for v in vs)}) {{ {body} }}")
        cases.append((f"f{k}", [f"{v}:{r.choice([3, 4, 5])}{r.choice(['', 's'])}" for v in vs]))
    src = os.path.join(d, "rand.c")
    open(src, "w").write("\n".join(lines) + "\n")
    count = tables = 0
    for name, args in cases:
        o = build(src, name, args, opt=r.choice(["1", "2"]), arch=arch)
        tables += bool(o.report["rom_bits"])
        assert o.report["verification"]["exhaustive"]
        count += 1
    return count, tables


def errors(d, arch="aarch64"):
    src = os.path.join(d, "bad.c")
    open(src, "w").write(textwrap.dedent("""\
        static const unsigned char t4[4] = {3, 1, 4, 1};
        int g(int);
        int lookup(unsigned x) { return t4[x]; }
        int counter;
        int store(int x) { counter = x; return x; }
        int calls(int x) { return g(x) + 1; }
        int twice(int x) { return 2 * x; }
        int loop(int x) { int s = 0; while (x) { s = s * 3 + (x & 1); x >>= 1; } return s; }
        int wlocal(int x) { volatile int a[4]; a[0] = 1; a[1] = 2; a[x & 3] = 5; return a[1]; }
        """))
    for fn, args, kw, msg in (("lookup", ["x:2"], {}, None), ("lookup", ["x:12"], {}, "table index out of range"),
                              ("store", ["x:4"], {}, "memory write"), ("calls", ["x:4"], {}, "refers to 'g'"),
                              ("twice", ["x:4"], {"mode": "phase"}, "1-bit result"),
                              ("loop", ["x:6"], {"loop_bound": 2}, "loop bound is too small"),
                              ("nothere", ["x:4"], {}, "no function 'nothere'"),
                              ("wlocal", ["x:3"], {}, "depends on the input")):
        try:
            build(src, fn, args, arch=arch, **kw)
            if msg is None:
                continue
        except OracleError as e:
            assert msg in str(e), (fn, str(e))
        else:
            raise AssertionError(f"{fn}: no error")
    return 8


STACK = r"""
static inline __attribute__((always_inline)) int peg(int c, int k) { return (c >> (2 * k)) & 3; }
int mastermind(int secret) {    /* many live values: x86-64 -O1 keeps some in callee-saved registers (push, pop) */
    int black = 0, common = 0;
    for (int k = 0; k < 4; k++) black += peg(0x50, k) == peg(secret, k);
    for (int c = 0; c < 4; c++) {
        int a = 0, b = 0;
        for (int k = 0; k < 4; k++) { a += peg(0x50, k) == c; b += peg(secret, k) == c; }
        common += a < b ? a : b;
    }
    return black * 8 + (common - black) == 9;
}
int spill(int x) {              /* more values live at once than x86-64 has registers */
    int a = x * 3 + 1, b = x ^ 0x55, c = x * x, d = x >> 1, e = a * b, f = c ^ d, h = e + f, i = h * a, j = i ^ b;
    int k = j + c * d, l = k ^ e, m = l * f + h, n = m ^ i ^ a, o = n + j * k, p = o ^ l ^ b;
    return a + b * c + d * e + f * h + i * j + k * l + m * n + o * p;
}
int local(int x) { volatile int a[8] = {5, 3, 8, 1, 9, 2, 7, 4}; return a[x & 7]; }     /* a local array */
int sbox(int x) { const unsigned char s[16] = {12, 5, 6, 11, 9, 0, 10, 13, 3, 14, 15, 8, 4, 7, 1, 2};
                  return s[x & 15] ^ s[(x >> 4) & 15] << 4; }
int lut(int x) { int t[4]; for (int i = 0; i < 4; i++) t[i] = (x >> (2 * i)) & 3; return t[t[0]] * 4 + t[x & 3]; }
"""


def stack(d, arch):
    """Code that keeps values on the stack (callee-saved registers, spills, -O0 frames) and local arrays, read at
    an index computed from x (a quantum ROM over the stack's bytes): verified oracles."""
    src = os.path.join(d, "stack.c")
    open(src, "w").write(STACK)
    used, built = 0, 0
    target = "x86_64-linux-gnu" if arch == "x86_64" else "aarch64-linux-gnu"
    for name, args in (("mastermind", ["secret:8"]), ("spill", ["x:8"]), ("local", ["x:3"]), ("sbox", ["x:8"]),
                       ("lut", ["x:8"])):
        for opt in ("0", "1", "2"):
            asm = subprocess.run(["clang", f"--target={target}", f"-O{opt}", "-S", "-o", "-", src],
                                 capture_output=True, text=True, check=True).stdout
            body = asm.split(f"{name}:", 1)[1].split(".Lfunc_end", 1)[0]
            if "memcpy" in body or ("\tldr\td" in body and arch == "aarch64"):
                continue                                # a call, or a 64-bit SIMD register: other limits
            used += any(t in body for t in ("push", "rsp", "sp]", "sp, #"))
            o = build(src, name, args, opt=opt, arch=arch)
            v = o.report["verification"]
            assert v["work_qubits_clean"] and v["inputs_unchanged"] and v["inputs_tested"] == 1 << int(args[0].split(":")[1])
            built += 1
    assert used >= 5, f"the stack cases no longer use the stack ({used})"
    return built


def reuse(d, arch="aarch64"):
    """Qubit reuse (Circuit's reuse): every function of the compile cases at -O1 and -O2 and every random
    function, as compute and phase oracles: verified like the others (the reused circuit itself, too), the same
    Toffoli count, never more qubits; returns (oracles, qubits without reuse, qubits with)."""
    src = os.path.join(d, "funcs.c")
    open(src, "w").write(FUNCTIONS)
    n = before = after = 0
    jobs = [(src, name, args, opt) for opt in ("1", "2") for name, args in CASES]
    r = random.Random(5)
    lines = []
    for k in range(30):
        vs = ["a", "b", "c"][:r.randrange(1, 4)]
        body = f"int r = {rand_expr(r, vs, 3)};"
        if r.random() < 0.4:
            body += f" for (int i = 0; i < (a & 3); i++) r = r * 3 + ({rand_expr(r, vs + ['i', 'r'], 2)});"
        lines.append(f"int g{k}({', '.join('int ' + v for v in vs)}) {{ {body} return r; }}")
        jobs.append(("rand", f"g{k}", [f"{v}:{r.choice([3, 4])}" for v in vs], "1"))
    rsrc = os.path.join(d, "reuse_rand.c")
    open(rsrc, "w").write("\n".join(lines) + "\n")
    for path, name, args, opt in jobs:
        path = rsrc if path == "rand" else path
        for mode in ("compute", "phase"):
            kw = dict(opt=opt, arch=arch, mode=mode)
            if mode == "phase":
                kw["out_bits"] = 1                    # a phase oracle of the result's lowest bit
            try:
                plain = build(path, name, args, **kw)
            except OracleError:
                continue                              # outside the subset (as in compile_cases)
            o = build(path, name, args, reuse=True, **kw)
            v = o.report["verification"]
            assert v["work_qubits_clean"] and v["inputs_unchanged"] and v["exhaustive"], (name, v)
            assert o.report["toffoli"] == plain.report["toffoli"], name
            assert o.report["qubits"] <= plain.report["qubits"], name
            n += 1
            before += plain.report["qubits"]
            after += o.report["qubits"]
    # the check of the reused circuit catches a broken one: drop one CNOT of the compute part (and its mirror)
    from qoracle import check_reuse, verify as _v
    o = build(src, "popcount", ["x:6"], reuse=True, arch=arch)
    c = o.circuit
    k = next(i for i, g in enumerate(c.compute) if g[0] == "cx")
    c.compute = c.compute[:k] + c.compute[k + 1:]
    c.gates = c.compute + c.gates[len(c.compute) + 1:len(c.gates) - len(c.compute) - 1] + c.compute[::-1]
    vectors, _ = _v.test_inputs([("x", 6, False)], 4096)
    got = [bin(v["x"]).count("1") for v in vectors]
    try:
        check_reuse(c, [("x", 6, False)], vectors, got, len(vectors))
        raise AssertionError("a broken reused circuit passed")
    except OracleError:
        pass
    return n, before, after


BOUNDS = r"""
static const int W[6] = {3, 5, 7, 11, 13, 17};
int counted(int x) { int s = 0; for (int i = 0; i < 6; i++) if (x >> i & 1) s += W[i]; return s == 20; }
int nested(int x) { int s = 0; for (int i = 0; i < 4; i++) for (int j = 0; j <= i; j++) s += (x >> (i + j)) & 1; return s; }
int horner(int x) { int s = 0; for (int i = 0; i < 24; i++) s = s * 3 + ((x >> i) & 1); return s & 0xff; }
int collatz(int x) { int c = 0; x |= 1; while (x != 1 && c < 12) { x = (x & 1) ? 3 * x + 1 : x >> 1; c++; } return c; }
int digits(int x) { int c = 0; do { x /= 10; c++; } while (x); return c; }
int climb(int x) { int c = 0; while (x < 1000) { x += (x & 3) + 5; c++; } return c; }
"""


def bounds(d, arch="aarch64"):
    """Loop bounds derived (every exit decided by constants) or measured (an exit depends on x): a derived bound
    is at least the measured one (the same, and the same circuit, for counted loops; collatz's loop exits on x
    or on a counter, and the counter decides; digits divides x until the logic network folds it to 0); a loop
    whose exit stays symbolic (climb: x < 1000 after any number of steps, as far as the network can tell)
    falls back to measuring; a
    counted loop over 24 input bits builds with a derived bound (no measurement could cover 2^24 inputs). Every
    oracle is verified on every input."""
    src = os.path.join(d, "bounds.c")
    open(src, "w").write(BOUNDS)
    out = []
    for name, args, want in (("counted", ["x:6"], "derived"), ("nested", ["x:7"], "derived"),
                             ("horner", ["x:12"], "derived"), ("collatz", ["x:6"], "derived"),
                             ("digits", ["x:10"], "derived"), ("climb", ["x:10"], "measured")):
        a = build(src, name, args, arch=arch)
        m = build(src, name, args, arch=arch, loop_bound="measure")
        assert a.report["loop_bound_source"].startswith(want), (name, a.report["loop_bound_source"])
        # a derived bound holds for every input; it can exceed what any input needs (collatz's counter cap)
        assert a.report["loop_bound"] >= m.report["loop_bound"], (name, a.report["loop_bound"], m.report["loop_bound"])
        if a.report["loop_bound"] == m.report["loop_bound"]:
            assert a.report["qubits"] == m.report["qubits"] and a.report["toffoli"] == m.report["toffoli"], name
        assert a.report["verification"]["exhaustive"], name
        out.append(f"{name} {a.report['loop_bound']} ({want})")
    w = build(src, "horner", ["x:24"], arch=arch)
    assert w.report["loop_bound_source"].startswith("derived") and not w.report["verification"]["exhaustive"]
    out.append(f"horner over 24 bits: {w.report['loop_bound']} derived, {w.report['qubits']} qubits")
    return out


def grover():
    o = build(os.path.join(ROOT, "examples", "is_root.c"), "is_root", ["x:4"], mode="phase")
    probs = sim.grover(o.circuit, "x", iterations=1)
    good = {3, 5, 11, 13}
    p = sum(v for k, v in probs.items() if k in good)
    assert abs(p - 1.0) < 1e-9, probs
    return o.report, p


def main():
    n_rand = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    print(f"1) word operations: {word_ops()} results exact (5-bit, all pairs)")
    with tempfile.TemporaryDirectory() as d:
        s = compile_cases(d)
        print(f"2) {s['oracles']} oracles from {len(CASES)} functions at -O0/-O1/-O2/-O3/-Os: every one equal to the "
              f"AArch64 CPU on all {s['inputs']} inputs; work qubits clean; (skipped: {', '.join(s['skipped']) or 'none'})")
        ok, tables = random_functions(d, n_rand)
        print(f"3) {ok} random functions: equal to the CPU on all inputs ({tables} of them with lookup tables the compiler made)")
        print(f"4) {errors(d)} error cases reported correctly")
        print(f"4s) AArch64: {stack(d, 'aarch64')} builds that keep values on the stack (STP, LDP, spills, -O0, local "
              "arrays read at x): verified oracles")
        s = compile_cases(d, "x86_64")
        print(f"2x) x86-64: {s['oracles']} oracles from {len(CASES)} functions at -O0..-Os: every one equal to the x86-64 "
              f"CPU on all {s['inputs']} inputs; skipped: {', '.join(s['skipped']) or 'none'}")
        ok, tables = random_functions(d, n_rand, arch="x86_64")
        print(f"3x) x86-64: {ok} random functions equal to the CPU on all inputs ({tables} with lookup tables)")
        print(f"4x) x86-64: {errors(d, 'x86_64')} error cases reported correctly")
        print(f"5x) x86-64: {stack(d, 'x86_64')} builds that keep values on the stack (push, pop, spills, -O0, local "
              "arrays read at x): verified oracles")
    with tempfile.TemporaryDirectory() as d:
        for arch in ("aarch64", "x86_64"):
            n, before, after = reuse(d, arch)
            print(f"6{'x' if arch == 'x86_64' else ''}) qubit reuse ({arch}): {n} compute and phase oracles verified "
                  f"(the reused circuit itself), the same Toffolis, {before} qubits -> {after} "
                  f"({100 * (1 - after / before):.0f}% fewer)")
    with tempfile.TemporaryDirectory() as d:
        for arch in ("aarch64", "x86_64"):
            print(f"7{'x' if arch == 'x86_64' else ''}) loop bounds ({arch}): " + "; ".join(bounds(d, arch)))
    rep, p = grover()
    print(f"5) Grover with the is_root phase oracle ({rep['qubits']} qubits, {rep['toffoli']} Toffoli): "
          f"P(x in {{3, 5, 11, 13}}) = {p:.6f} after 1 iteration")
    print("PASS")


if __name__ == "__main__":
    main()
