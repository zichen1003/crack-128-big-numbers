"""Fast prime factorisation of up to 128 integers below 2^62.

Strategy, cheapest test first:
  * gcd against primorial chunks (product of the primes up to 30000,
    split into ~8kbit chunks built by a sieve at import) strips
    every prime factor <= 30000 in a handful of C-level gcd calls;
  * a deterministic Miller-Rabin test (base sets tiered by size, the
    7-base set proven for < 2^64 at the top) decides primality of
    what is left;
  * perfect squares and cubes are split directly with isqrt / a
    float cube root verified in integers, and 32 Fermat steps catch
    factor pairs that sit close together (a mod-16 quadratic-residue
    prefilter skips the isqrt on most of those steps);
  * anything else is split with Pollard's rho (Brent cycle search,
    gcd batched every 128 steps, the product reduced mod n every
    16 steps), retrying with the next polynomial constant if a run
    collapses to n itself.  Rho work for several numbers at once is
    batched: one Brent walk modulo the product of a group of them
    (~256 total bits) advances every walk simultaneously, since
    residues mod the product reduce to the residues mod each
    factor, and a gcd against the product tells which have split.
Results are cached per distinct input value and sorted ascending.
"""
import os
from math import gcd, isqrt


def _build_tables(limit=30000):
    """Primorial chunks (~8kbit each) and the primes up to 1000."""
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i::i] = b"\x00" * len(sieve[i * i::i])
    chunks = []
    cur = 1
    bits = 0
    small = []
    for p in range(2, limit + 1):
        if sieve[p]:
            if p <= 1000:
                small.append(p)
            cur *= p
            # Sum of bit lengths overestimates the true size by a
            # few percent, hence 8500 for ~8.2kbit chunks.
            bits += p.bit_length()
            if bits >= 8500:
                chunks.append(cur)
                cur = 1
                bits = 0
    if cur > 1:
        chunks.append(cur)
    return chunks, tuple(small)


CHUNKS, SMALL_PRIMES = _build_tables()


def is_prime(n):
    """Deterministic Miller-Rabin for n < 2^62 (tiered base sets)."""
    if n < 2:
        return False
    if n < 4759123141:
        bases = (2, 7, 61)
    elif n < 2152302898747:
        bases = (2, 3, 5, 7, 11)
    elif n < 3474749660383:
        bases = (2, 3, 5, 7, 11, 13)
    elif n < 341550071728321:
        bases = (2, 3, 5, 7, 11, 13, 17)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in bases:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rho(n, c=1):
    """A proper divisor of composite n, via Pollard-Brent."""
    while True:
        y = 2
        r = 1
        q = 1
        g = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = 128 if r - k > 128 else r - k
                i = lim
                while i >= 16:
                    for _ in range(16):
                        y = (y * y + c) % n
                        q *= x - y
                    q %= n
                    i -= 16
                while i:
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    i -= 1
                g = gcd(q, n)
                k += 128
            r <<= 1
            if r > 1 << 24:  # pathological polynomial; restart
                g = n
                break
        if g == n:
            # Backtrack one step at a time to isolate the factor.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1


def batch_rho(ms):
    """Proper divisors of each composite in ms (len >= 2).

    One Brent walk modulo M = product(ms): y mod M reduces to the
    walk's value modulo each m, so a single walk advances all of
    them.  When gcd(q, M) > 1, gcd(q, m) shows which have split;
    split numbers drop out and M shrinks to the rest.
    """
    res = [None] * len(ms)
    remaining = list(range(len(ms)))
    M = 1
    for m in ms:
        M *= m
    c = 1
    y = 2
    r = 1
    q = 1
    while remaining:
        x = y
        for _ in range(r):
            y = (y * y + c) % M
        k = 0
        while k < r and remaining:
            ys = y
            lim = 128 if r - k > 128 else r - k
            for _ in range(lim):
                y = (y * y + c) % M
                q = q * (x - y) % M
            k += 128
            if gcd(q, M) > 1:
                still = []
                for i in remaining:
                    gi = gcd(q, ms[i])
                    if gi == 1:
                        still.append(i)
                    elif gi < ms[i]:
                        res[i] = gi
                    else:
                        # Both factors entered q in this block (or the
                        # walk met itself mod ms[i]): backtrack this
                        # number's own walk through the block.
                        yy = ys % ms[i]
                        xx = x % ms[i]
                        g = 1
                        for _ in range(lim + 2):
                            yy = (yy * yy + c) % ms[i]
                            g = gcd(xx - yy, ms[i])
                            if g > 1:
                                break
                        res[i] = g if 1 < g < ms[i] else rho(ms[i], c + 1)
                remaining = still
                if remaining:
                    M = 1
                    for i in remaining:
                        M *= ms[i]
                    y %= M
                    x %= M
                    q = 1
        r <<= 1
        if r > 1 << 24:
            for i in remaining:
                res[i] = rho(ms[i], c + 1)
            break
    return res


def trial_factor(m, out):
    """Factor m (<= 10^6 here) by trial division with SMALL_PRIMES."""
    for p in SMALL_PRIMES:
        if p * p > m:
            break
        while m % p == 0:
            out.append(p)
            m //= p
    if m > 1:
        out.append(m)


def factor_many(nums):
    """Sorted prime factors (with multiplicity) for each n in nums."""
    # Per number: [output list, stack of (value, mode)] where mode is
    # 0 = full pipeline, 1 = no factor <= 30000 (skip chunk scan),
    # 2 = known composite with factors <= 30000 (skip both scans).
    states = [[[], [(n, 0)]] for n in nums]
    while True:
        pending = []  # (state index, composite needing rho)
        for idx, (out, stack) in enumerate(states):
            while stack:
                m, mode = stack.pop()
                if m == 1:
                    continue
                if mode == 0:
                    g = 1
                    for chunk in CHUNKS:
                        gg = gcd(m, chunk)
                        if gg > 1:
                            g = gg
                            break
                    if g > 1:
                        if g == m:
                            # Squarefree, every prime factor <= 30000
                            # (or m itself is a prime <= 30000).
                            if m <= 1000000:
                                trial_factor(m, out)
                            else:
                                stack.append((m, 2))
                            continue
                        cnt = 0
                        while m % g == 0:
                            m //= g
                            cnt += 1
                        if g <= 1000000:
                            gf = []
                            trial_factor(g, gf)
                            out.extend(gf * cnt)
                        else:
                            stack.extend([(g, 2)] * cnt)
                        stack.append((m, 0))
                        continue
                    mode = 1
                if mode == 1 and is_prime(m):
                    out.append(m)
                    continue
                s = isqrt(m)
                if s * s == m:
                    stack.append((s, 0))
                    stack.append((s, 0))
                    continue
                r = round(m ** (1.0 / 3.0))
                while (r + 1) ** 3 <= m:
                    r += 1
                while r ** 3 > m:
                    r -= 1
                if r > 1 and r * r * r == m:
                    stack.append((r, 0))
                    stack.append((r, 0))
                    stack.append((r, 0))
                    continue
                # A few Fermat steps: catches close factor pairs
                # (like the brief's 1000000007 x 1000000009) at once.
                # Squares mod 16 are only 0, 1, 4, 9, so most steps
                # skip the isqrt entirely.
                a = s + 1
                b2 = a * a - m
                for _ in range(32):
                    if b2 & 15 in (0, 1, 4, 9):
                        b = isqrt(b2)
                        if b * b == b2 and a > b + 1:
                            stack.append((a - b, 1))
                            stack.append((a + b, 1))
                            break
                    b2 += 2 * a + 1
                    a += 1
                else:
                    pending.append((idx, m))
        if not pending:
            break
        # Split the pending composites in batches capped at ~256
        # total bits: the batched walk does arithmetic modulo the
        # group's product, so oversized groups make every step
        # pricier than the parallelism saves.  Measured on 58-bit
        # semiprimes, batches of 4 beat batches of 8 by ~20%, while
        # 40-bit semiprimes batch 6 at a time at no loss vs 8.
        start = 0
        while start < len(pending):
            bits = 0
            end = start
            while end < len(pending) and (
                    end == start
                    or bits + pending[end][1].bit_length() <= 256):
                bits += pending[end][1].bit_length()
                end += 1
            group = pending[start:end]
            start = end
            if len(group) == 1:
                divisors = [rho(group[0][1])]
            else:
                divisors = batch_rho([m for _, m in group])
            for (idx, m), d in zip(group, divisors):
                states[idx][1].append((d, 1))
                states[idx][1].append((m // d, 1))
    result = []
    for out, _ in states:
        out.sort()
        result.append(out)
    return result


def factor(n):
    return factor_many([n])[0]


def solve(data):
    """Answer lines for raw input bytes: N then N integers."""
    toks = data.split()
    if not toks:
        return []
    nums = [int(tok) for tok in toks[1:1 + int(toks[0])]]
    distinct = list(dict.fromkeys(nums))
    cache = {x: " ".join(map(str, f))
             for x, f in zip(distinct, factor_many(distinct))}
    return [cache[x] for x in nums]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            lines = solve(fh.read())
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w") as fh:
            fh.write("\n".join(lines) + "\n")
    else:
        # Local fallback: read N then N integers from stdin, print.
        import sys
        lines = solve(sys.stdin.buffer.read())
        if lines:
            sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
