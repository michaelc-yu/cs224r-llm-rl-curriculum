"""Pick a fixed random set of Countdown training-split problems to use as a larger test set.

The official test split has only 50 problems, which gives pass@1 intervals of about
+-5 points. This script draws N problems from the 490k-problem train split (seeded, so the
set is fixed), drops any problem identical to a test-split problem (same target and
numbers), and writes their row indices to a JSON file that countdown_eval.py reads with
--split train --indices_file.

Overlap with training: an RLOO run of 100 steps x 128 prompts sees 12,800 of the 490k
train problems (about 2.6%), so about 13 of 500 held-out problems were trained on by any
one run. The unseeded runs did not record which prompts they drew, so these cannot be
removed exactly.

    python evaluation/make_heldout_set.py            # writes evaluation/heldout500.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset_name", default="asingh15/countdown_tasks_3to4")
    parser.add_argument("--num_examples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(here / "heldout500.json"))
    args = parser.parse_args()

    train = load_dataset(args.dataset_name, split="train")
    test = load_dataset(args.dataset_name, split="test")
    key = lambda target, nums: (int(target), tuple(sorted(int(x) for x in nums)))  # noqa: E731
    test_keys = {key(t, n) for t, n in zip(test["target"], test["nums"])}

    rng = np.random.default_rng(args.seed)
    chosen = []
    for i in rng.permutation(len(train)):
        row = train[int(i)]
        if key(row["target"], row["nums"]) in test_keys:
            continue
        chosen.append(int(i))
        if len(chosen) == args.num_examples:
            break
    chosen.sort()
    with open(args.out, "w") as f:
        json.dump({"dataset_name": args.dataset_name, "split": "train", "seed": args.seed,
                   "excluded": "problems identical to a test-split problem",
                   "indices": chosen}, f, indent=0)
    print(f"wrote {len(chosen)} indices to {args.out}")


if __name__ == "__main__":
    main()
