"""Audit an adaptive selector for M(13) using only CPU and small boundary sets."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import check_free_13_windows as w
from window_priority_13 import Volume


def transitions(pairs, excluded):
    """Absolute cells on the two sides of each edge t -> t+1."""
    edges = []
    for (i, j), (a, b) in zip(pairs, pairs[1:] + [(pairs[0][0]+w.N, pairs[0][1]+w.N)]):
        if not i < a < j-1 < b-1 or a % w.N in excluded:
            raise ValueError("the windows must overlap and their ends must increase")
        left = tuple(w.hole(x) for x in range(i+1, a+1) if x % w.N not in excluded)
        right = tuple(w.hole(x) for x in range(j, b))
        edges.append((left, right))
    return edges


@dataclass(frozen=True)
class Selector:
    # Low bits: B_t, A_t, B_{t+1}, A_{t+1}, ... High bits: A_{t-1}.
    chain: tuple
    left: tuple
    reject_bits: int

    @property
    def left_bits(self):
        return ((1 << len(self.left))-1) << len(self.chain)

    def tag(self, q, phase):
        """Use absolute phases of designated passes only."""
        return sum(1 << bit for bit, x in enumerate(self.chain+self.left)
                   if (x-phase) % q in (0, w.GAP[q]))

    def reject(self, hits, possible=None):
        """hits is a lower bound, possible an upper bound on the final tag.

        With one argument the seven phases MUST all be fixed. With two,
        unknown cells are treated as hit for A and free for B.
        """
        if hits & self.left_bits == self.left_bits:
            return True
        if possible is not None:
            hits |= possible & self.reject_bits
        first_missing = (hits+1) & ~hits
        return bool(first_missing & self.reject_bits)


def selector(edges, t, bits=8, reverse=False):
    """Truncate the chain at any cell, even inside a group."""
    def edge(u):
        shift, index = divmod(u, len(edges))
        a, b = edges[index]
        if shift:
            a = tuple(x+shift*w.PERIOD for x in a)
            b = tuple(x+shift*w.PERIOD for x in b)
        return (b, a) if reverse else (a, b)

    left = edge(t if reverse else t-1)[0]
    if not left or len(left) > bits:
        raise ValueError("insufficient bits for the mandatory group")
    chain, reject = (), 0
    u = t-1 if reverse else t
    while len(chain)+len(left) < bits:
        a, b = edge(u)
        chain += b[:bits-len(left)-len(chain)]
        part = a[:bits-len(left)-len(chain)]
        reject |= ((1 << len(part))-1) << len(chain)
        chain += part
        u += -1 if reverse else 1
    return Selector(chain, left, reject)


def count(rule, volume):
    """Return survivors and the subset still undecided at the bit limit.

    For each nonempty subset of cells which meets the left group, add the
    signed count avoiding that subset. The last selected chain bit determines
    the bucket. Prefix sums then count vectors missing at least one left cell
    but covering every cell of a chain prefix.
    """
    hist = [0]*(len(rule.chain)+1)
    terms = [((), -1)]
    for x in rule.left:
        terms += [(s+(x,), -sign) for s, sign in terms]
    terms = terms[1:]
    hist[0] = sum(sign*volume.avoid(s) for s, sign in terms)
    for k, x in enumerate(rule.chain, 1):
        more = [(s+(x,), -sign) for s, sign in terms]
        hist[k] = sum(sign*volume.avoid(s) for s, sign in more)
        terms += more
    survivors = hist[0] + sum(diff for bit, diff in enumerate(hist[1:])
                              if rule.reject_bits & (1 << bit))
    unresolved = sum(hist)
    if not 0 <= unresolved <= survivors <= hist[0] or any(x > 0 for x in hist[1:]):
        raise ValueError("invalid first-miss counts")
    return survivors, unresolved


def evaluate(pairs, excluded, bits, reverse=False, periods=w.EARLY):
    volume = Volume(periods)
    edges = transitions(pairs, excluded)
    for t, (i, j) in enumerate(pairs):
        rule = selector(edges, t, bits, reverse)
        yield i, j, rule, *count(rule, volume)


def before_last(rule, volume, last):
    """Pure node rejection with one full domain left, without filtering its slots.

    An unassigned pass can optimistically hit each reachable chain A. It
    cannot force any hit (at most two choices hit a given cell). The singleton
    left restriction, if present, is already enforced in all seven domains.
    """
    domain = w.POOL[last]
    if len(rule.left) == 1:
        domain = domain - w.forbidden(last, rule.left)
    if len(domain) <= 2:
        raise ValueError("the last pass could force a hit")
    chain, reject = (), 0
    for bit, x in enumerate(rule.chain):
        if rule.reject_bits & (1 << bit):
            if domain & w.forbidden(last, (x,)):
                continue
            reject |= 1 << len(chain)
        chain += (x,)
    # Trailing B cells alone cannot cause a rejection.
    reduced = Selector(chain[:reject.bit_length()], rule.left, reject)
    return len(domain)*count(reduced, volume)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--cpu", type=Path, help="verify prior CPU decisions against this binary")
    parser.add_argument("--bits", type=int, choices=range(7, 13), default=8)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--last", type=int, choices=w.EARLY,
                        help="compare node rejection with filtering the last pass's domain")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    original = w.base.PivotProblem(675)
    excluded = w.prior_exclusions(original, args.prior, args.cpu)
    pairs = w.minimal(675, excluded)
    w.audit([w.Window(i, j, False, False) for i, j in pairs], 675, excluded)
    rows = list(evaluate(pairs, excluded, args.bits, args.reverse))
    total = sum(row[3] for row in rows)
    undecided = sum(row[4] for row in rows)
    print(f"{len(excluded)} exclusions, {len(rows)} windows, {args.bits} bits.")
    print(f"Seven-pass volume: {total:,}. Unresolved: {undecided:,}.")
    print(f"Full-chain volume in [{total-undecided:,}, {total:,}]. "
          f"Further reduction at most {100*undecided/total:.4f}%.")
    if args.last:
        volume = Volume(tuple(q for q in w.EARLY if q != args.last))
        before = sum(before_last(row[2], volume, args.last) for row in rows)
        print(f"Only {args.last} unassigned: {before:,} before slot filtering, "
              f"{total:,} afterwards ({100*(1-total/before):.3f}% fewer).")
    if args.csv:
        if args.prior and args.prior.resolve() == args.csv.resolve():
            parser.error("cannot overwrite the input ledger")
        with args.csv.open("x", encoding="ascii", newline="") as file:
            table = csv.writer(file, lineterminator="\n")
            table.writerow(["i", "j", "cells_low_to_high", "mandatory_mask",
                            "reject_mask", "seven_pass_volume", "unresolved"])
            for i, j, rule, cost, tail in rows:
                table.writerow([i, j, " ".join(map(str, rule.chain+rule.left)),
                                rule.left_bits, rule.reject_bits, cost, tail])


if __name__ == "__main__":
    main()
