"""Offline difficulty scoring for Countdown problems (CPU only).

For every problem in a split this script counts the number of *distinct* equations
that reach the target using every given number exactly once (the same rule as
evaluation/countdown.py: validate_equation requires all numbers to be used).
It also finds the operation level of the problem: the hardest operation that its
*simplest* solution needs (0 = + and - only, 1 = needs *, 2 = needs /, 3 = unsolvable).
Problems are put into difficulty buckets by (count of numbers, operation level).

Why operation level and not solution count: on the train split most problems have exactly
one solution (about 96% with 3 numbers, 72% with 4), so the count barely varies. On the 50
eval prompts, "solvable with + and - only" correlates +0.66 with SFT success and +0.70 with
RLOO success, vs about -0.2 for solution count; 4-number problems that need / are solved
about 1% (SFT) and 6% (RLOO) of the time.

Distinct means equal up to commutativity and associativity:
    a+b == b+a,   (a+b)+c == a+(b+c),   a-(b-c) == a-b+c,   a/(b/c) == a*c/b
This works by putting every expression in a canonical form: a sum is a sorted multiset
of signed terms, and a product is a sorted multiset of factors with exponent +1 or -1.
Equal numbers (e.g. two 5s) are treated as interchangeable.

Intermediate values are exact fractions, so 6/(1-3/4) counts (the eval uses Python
floats and accepts non-integer intermediates too). Division by zero is skipped.

Output (JSON), aligned with the row order of load_dataset(dataset_name, split=split):
    {
      "meta": {dataset_name, split, num_examples, first_prompt_sha1, ...},
      "bucket_names": ["n3_addsub", "n3_mul", "n3_div", "n4_addsub", "n4_mul", "n4_div"],
      "num_numbers":   [3, 4, ...],     # per row
      "num_solutions": [1, 2, ...],     # per row (distinct solutions)
      "op_level":      [0, 2, ...],     # per row, see OP_LEVEL_NAMES
      "bucket":        [0, 5, ...],     # per row, index into bucket_names
    }

Usage:
    python curriculum/score_difficulty.py                       # train split, defaults
    python curriculum/score_difficulty.py --max_examples 2000   # quick check
    python curriculum/score_difficulty.py --self_test           # solver sanity checks only
"""

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from fractions import Fraction
from multiprocessing import Pool

import numpy as np

# ---------------------------------------------------------------------------
# Canonical expressions
#
# An expression is (key, kind, parts, value):
#   key   : canonical string, equal for equivalent expressions
#   kind  : 'leaf', 'sum' or 'prod'
#   parts : for a sum, a tuple of (sign, key) terms; for a product, a tuple of
#           (exp, key) factors; for a leaf, None
#   value : exact Fraction
# ---------------------------------------------------------------------------


def _leaf(n):
    return (str(n), 'leaf', None, Fraction(n))


def _sum_terms(expr, sign):
    """Signed terms of expr as part of a sum; flattens nested sums."""
    key, kind, parts, _ = expr
    if kind == 'sum':
        return [(s * sign, k) for s, k in parts]
    return [(sign, key)]


def _prod_factors(expr, exp):
    """Factors of expr as part of a product; flattens nested products."""
    key, kind, parts, _ = expr
    if kind == 'prod':
        return [(e * exp, k) for e, k in parts]
    return [(exp, key)]


def _make_sum(terms, value):
    terms = tuple(sorted(terms, key=lambda t: (t[1], t[0])))
    key = '(' + ''.join(('+' if s > 0 else '-') + k for s, k in terms) + ')'
    return (key, 'sum', terms, value)


def _make_prod(factors, value):
    factors = tuple(sorted(factors, key=lambda f: (f[1], f[0])))
    key = '[' + ''.join(('*' if e > 0 else '/') + k for e, k in factors) + ']'
    return (key, 'prod', factors, value)


def _combine(a, b):
    """All canonical expressions from one binary op on a and b (both orders)."""
    va, vb = a[3], b[3]
    out = [
        _make_sum(_sum_terms(a, 1) + _sum_terms(b, 1), va + vb),
        _make_sum(_sum_terms(a, 1) + _sum_terms(b, -1), va - vb),
        _make_sum(_sum_terms(b, 1) + _sum_terms(a, -1), vb - va),
        _make_prod(_prod_factors(a, 1) + _prod_factors(b, 1), va * vb),
    ]
    if vb != 0:
        out.append(_make_prod(_prod_factors(a, 1) + _prod_factors(b, -1), va / vb))
    if va != 0:
        out.append(_make_prod(_prod_factors(b, 1) + _prod_factors(a, -1), vb / va))
    return out


def _submask_pairs(mask):
    """Unordered splits of mask into two nonempty disjoint submasks."""
    seen = set()
    sub = (mask - 1) & mask
    while sub:
        other = mask ^ sub
        pair = (min(sub, other), max(sub, other))
        if pair not in seen:
            seen.add(pair)
            yield pair
        sub = (sub - 1) & mask


def count_solutions(numbers, target, return_solutions=False):
    """Number of distinct equations using every number once that equal target."""
    n = len(numbers)
    full = (1 << n) - 1
    target = Fraction(target)

    # exprs[mask]: canonical key -> expression, for every proper submask.
    exprs = {}
    for i, x in enumerate(numbers):
        e = _leaf(x)
        exprs[1 << i] = {e[0]: e}

    for mask in sorted(range(1, full), key=lambda m: bin(m).count('1')):
        if mask in exprs:
            continue
        table = {}
        for s1, s2 in _submask_pairs(mask):
            for a in exprs[s1].values():
                for b in exprs[s2].values():
                    for e in _combine(a, b):
                        table.setdefault(e[0], e)
        exprs[mask] = table

    # Top level: only keep expressions that hit the target.
    solutions = set()
    for s1, s2 in _submask_pairs(full):
        for a in exprs[s1].values():
            for b in exprs[s2].values():
                for e in _combine(a, b):
                    if e[3] == target:
                        solutions.add(e[0])
    if n == 1:
        solutions = {k for k, e in exprs[1].items() if e[3] == target}

    if return_solutions:
        return len(solutions), sorted(solutions)
    return len(solutions)


OP_LEVEL_NAMES = ['addsub', 'mul', 'div', 'unsolvable']


def op_level(solutions):
    """Hardest operation needed by the simplest solution (canonical keys).

    In a canonical key, '[' marks a product and '/' a division (numbers are
    non-negative integers, so neither appears inside a leaf).
    0 = + and - only, 1 = needs *, 2 = needs /, 3 = no solution.
    """
    if not solutions:
        return 3
    return min(0 if '[' not in k else (1 if '/' not in k else 2) for k in solutions)


def _score_one(args):
    numbers, target = args
    num_solutions, solutions = count_solutions([int(x) for x in numbers], int(target),
                                               return_solutions=True)
    return num_solutions, op_level(solutions)


# ---------------------------------------------------------------------------
# Bucketing
# ---------------------------------------------------------------------------


def assign_buckets(num_numbers, op_levels):
    """Buckets = (count of numbers) x (operation level), ordered easy to hard within n.

    Only combinations that occur get a bucket (so 'unsolvable' appears only if
    some problem has no solution).
    """
    keys = sorted(set(zip(num_numbers, op_levels)))
    bucket_names = [f"n{n}_{OP_LEVEL_NAMES[lvl]}" for n, lvl in keys]
    index = {k: i for i, k in enumerate(keys)}
    bucket = [index[k] for k in zip(num_numbers, op_levels)]
    return bucket, bucket_names


# ---------------------------------------------------------------------------
# Self test
# ---------------------------------------------------------------------------


def self_test():
    # Only one way to make 3 from [1, 2] once order is ignored: 1+2.
    assert count_solutions([1, 2], 3) == 1
    # a+b+c in any order/grouping is one solution; 2*4-1 is the other.
    n, sols = count_solutions([1, 2, 4], 7, return_solutions=True)
    assert sols == ['(+1+2+4)', '(-1+[*2*4])'], sols
    # 2*3 and 2+... : [2,3] -> 6 only via 2*3.
    assert count_solutions([2, 3], 6) == 1
    # a-(b-c) and a-b+c are the same.
    n, sols = count_solutions([10, 4, 3], 9, return_solutions=True)
    assert n == 1, sols  # 10-4+3
    # Equal numbers are interchangeable: 5+5 once.
    assert count_solutions([5, 5], 10) == 1
    # Non-integer intermediate: 6/(1-3/4) = 24.
    assert count_solutions([6, 1, 3, 4], 24) >= 1
    # Unsolvable.
    assert count_solutions([1, 1, 1], 100) == 0
    # Distinct solutions are counted: [2,2,4] -> 8 via 2+2+4 and 2*2+4.
    n, sols = count_solutions([2, 2, 4], 8, return_solutions=True)
    assert n >= 2, sols
    # Operation levels.
    assert op_level(count_solutions([1, 2, 4], 7, return_solutions=True)[1]) == 0  # 1+2+4
    assert op_level(count_solutions([2, 3], 6, return_solutions=True)[1]) == 1     # 2*3
    assert op_level(count_solutions([6, 1, 3, 4], 24, return_solutions=True)[1]) == 2  # only 6/(1-3/4)
    assert op_level(count_solutions([2, 3, 4], 10, return_solutions=True)[1]) == 1  # 2*3+4
    assert op_level(count_solutions([8, 2], 4, return_solutions=True)[1]) == 2     # 8/2
    assert op_level([]) == 3
    print("self test passed;", "[2,2,4]->8 solutions:", sols)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset_name', default='asingh15/countdown_tasks_3to4')
    parser.add_argument('--split', default='train')
    parser.add_argument('--max_examples', type=int, default=None, help='score only the first N rows')
    parser.add_argument('--num_proc', type=int, default=os.cpu_count())
    parser.add_argument('--output', default=None,
                        help='default: curriculum/difficulty_<split>.json')
    parser.add_argument('--self_test', action='store_true')
    args = parser.parse_args()

    self_test()
    if args.self_test:
        return

    from datasets import load_dataset

    ds = load_dataset(args.dataset_name, split=args.split)
    if args.max_examples is not None:
        ds = ds.select(range(min(args.max_examples, len(ds))))
    ground_truth = ds['ground_truth']
    jobs = [(gt['numbers'], gt['target']) for gt in ground_truth]
    num_numbers = [len(nums) for nums, _ in jobs]
    print(f"Scoring {len(jobs)} problems from {args.dataset_name}:{args.split} "
          f"with {args.num_proc} processes; count of numbers: {dict(Counter(num_numbers))}")

    t0 = time.time()
    with Pool(args.num_proc) as pool:
        scored = pool.map(_score_one, jobs, chunksize=256)
    print(f"Done in {time.time() - t0:.1f}s")
    num_solutions = [c for c, _ in scored]
    op_levels = [lvl for _, lvl in scored]

    bucket, bucket_names = assign_buckets(num_numbers, op_levels)

    num_unsolvable = sum(c == 0 for c in num_solutions)
    print(f"Unsolvable problems (0 solutions): {num_unsolvable}")
    for n in sorted(set(num_numbers)):
        c = np.array([s for s, k in zip(num_solutions, num_numbers) if k == n])
        print(f"n={n}: solutions min {c.min()}, median {int(np.median(c))}, "
              f"mean {c.mean():.1f}, max {c.max()}")
    sizes = Counter(bucket)
    print("Buckets (easy to hard within each count of numbers):")
    for i, name in enumerate(bucket_names):
        print(f"  {i:2d} {name:20s} {sizes[i]:8d}  ({sizes[i] / len(bucket):.1%})")

    output = args.output or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         f"difficulty_{args.split}.json")
    result = {
        'meta': {
            'dataset_name': args.dataset_name,
            'split': args.split,
            'num_examples': len(jobs),
            'max_examples': args.max_examples,
            'first_prompt_sha1': hashlib.sha1(ds[0]['prompt'].encode()).hexdigest(),
            'op_level_names': OP_LEVEL_NAMES,
            'num_unsolvable': num_unsolvable,
            'equivalence': 'commutativity + associativity of +,- and *,/; equal numbers interchangeable',
        },
        'bucket_names': bucket_names,
        'num_numbers': num_numbers,
        'num_solutions': [int(c) for c in num_solutions],
        'op_level': op_levels,
        'bucket': bucket,
    }
    with open(output, 'w') as f:
        json.dump(result, f)
    print(f"Wrote {output}")


if __name__ == '__main__':
    main()
