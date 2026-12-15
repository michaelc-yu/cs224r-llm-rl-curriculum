"""Curriculum prompt sampler for RLOO on Countdown.

Uses the difficulty buckets from curriculum/score_difficulty.py
(count of numbers x operation level) to decide which prompts to train on each step.

Modes
-----
adaptive  Keep a running success rate p_b per bucket (an EMA over the steps where the
          bucket was sampled) and sample buckets with weight p_b * (1 - p_b). That weight
          peaks at p = 0.5 and is zero at 0 or 1: it is proportional to the variance of a
          single sample's success, so it favors buckets where a group of samples is
          likely to give a learning signal.
fixed     Non-adaptive easy-to-hard ablation: the same buckets, ordered by a fixed
          difficulty ranking, with a window that moves from the easiest bucket to the
          hardest over training. It ignores the policy's success rates.
uniform   Every bucket gets the same share (sanity check; not the same as the baseline,
          which samples buckets in proportion to their size).

All modes mix in an exploration floor: every bucket gets at least `floor` of the batch
in expectation, so hard buckets keep being measured (and can be noticed when they
become learnable) and easy ones are not forgotten.

Success means reward == 1.0 (a correct equation). Mean reward is not used because the
0.1 format score would blur the success rate.

Usage (inside the training loop):
    sampler = CurriculumSampler('curriculum/difficulty_train.json', mode='adaptive',
                                num_training_steps=100)
    sampler.check_dataset(train_dataset)          # rows must line up with the JSON
    for step in range(num_training_steps):
        idx = sampler.sample(batch_size, step)    # dataset row indices
        ... generate group_size responses per prompt, compute rewards ...
        sampler.update(idx, rewards)              # rewards: [batch][group_size]
        wandb.log(sampler.metrics(), step=step)
"""

import hashlib
import json
from collections import defaultdict

import numpy as np

# Easy-to-hard order for the fixed schedule, ranked by SFT success on the 50 eval
# prompts (0.44, 0.43, 0.30, 0.16, 0.14, 0.01). Only used in mode='fixed'.
DEFAULT_EASY_TO_HARD = ['n3_addsub', 'n4_addsub', 'n3_div', 'n3_mul', 'n4_mul', 'n4_div']

SUCCESS_REWARD = 1.0


class CurriculumSampler:
    def __init__(
        self,
        difficulty_path,
        mode='adaptive',
        num_training_steps=100,
        ema_alpha=0.25,
        floor=0.05,
        init_p=0.5,
        fixed_order=None,
        fixed_width=1.0,
        seed=0,
    ):
        """
        Args:
            difficulty_path: JSON written by score_difficulty.py.
            mode: 'adaptive', 'fixed' or 'uniform'.
            num_training_steps: used by the fixed schedule to place its window.
            ema_alpha: EMA weight on the newest batch's success rate (adaptive).
            floor: minimum expected share of the batch per bucket; must be < 1 / num_buckets.
            init_p: starting success estimate per bucket, a float or {bucket_name: p}
                (e.g. from a calibration run with the SFT model).
            fixed_order: easy-to-hard bucket names for mode='fixed'.
            fixed_width: std of the fixed schedule's window, in buckets.
            seed: RNG seed for bucket and prompt draws.
        """
        if mode not in ('adaptive', 'fixed', 'uniform'):
            raise ValueError(f"unknown curriculum mode {mode!r}")
        with open(difficulty_path) as f:
            data = json.load(f)
        self.meta = data['meta']
        self.bucket_names = data['bucket_names']
        self.row_bucket = np.asarray(data['bucket'], dtype=np.int64)
        self.num_buckets = len(self.bucket_names)
        if not 0 <= floor * self.num_buckets < 1:
            raise ValueError(f"floor {floor} too large for {self.num_buckets} buckets")

        self.mode = mode
        self.num_training_steps = num_training_steps
        self.ema_alpha = ema_alpha
        self.floor = floor
        self.fixed_width = fixed_width
        self.rng = np.random.default_rng(seed)

        if isinstance(init_p, dict):
            self.p = np.array([init_p[name] for name in self.bucket_names], dtype=np.float64)
        else:
            self.p = np.full(self.num_buckets, float(init_p))

        order = fixed_order or DEFAULT_EASY_TO_HARD
        missing = set(self.bucket_names) - set(order)
        if mode == 'fixed' and missing:
            raise ValueError(f"fixed_order is missing buckets {sorted(missing)}")
        self.rank = np.array([order.index(n) if n in order else len(order)
                              for n in self.bucket_names], dtype=np.float64)

        # Each bucket's rows in a shuffled order; walk through it so prompts are not
        # repeated within a bucket until it has been used up, then reshuffle.
        self._rows = [np.flatnonzero(self.row_bucket == b) for b in range(self.num_buckets)]
        self._perm = [self.rng.permutation(r) for r in self._rows]
        self._pos = [0] * self.num_buckets

        self._last = {}  # metrics from the latest sample() / update()

    # ------------------------------------------------------------------ checks

    def check_dataset(self, dataset):
        """Raise if `dataset` rows do not line up with the difficulty file.

        `dataset` needs __len__ and __getitem__(i)['prompt'] (RLOODataset or a
        HF Dataset both work).
        """
        n = self.meta['num_examples']
        if self.meta.get('max_examples') is None and len(dataset) != n:
            raise ValueError(f"difficulty file has {n} rows but dataset has {len(dataset)}")
        if len(dataset) < len(self.row_bucket):
            raise ValueError("dataset is smaller than the difficulty file")
        sha = hashlib.sha1(dataset[0]['prompt'].encode()).hexdigest()
        if sha != self.meta['first_prompt_sha1']:
            raise ValueError("first prompt does not match the difficulty file; "
                             "was it built from the same dataset and split?")

    # ---------------------------------------------------------------- sampling

    def bucket_probs(self, step):
        """Share of the batch each bucket gets in expectation at this step."""
        if self.mode == 'adaptive':
            w = self.p * (1.0 - self.p)
        elif self.mode == 'fixed':
            # Window center moves from the easiest rank (0) to the hardest.
            frac = step / max(self.num_training_steps - 1, 1)
            center = frac * (self.rank.max())
            w = np.exp(-0.5 * ((self.rank - center) / self.fixed_width) ** 2)
        else:
            w = np.ones(self.num_buckets)
        if w.sum() <= 0:  # every bucket at p = 0 or 1
            w = np.ones(self.num_buckets)
        w = w / w.sum()
        return self.floor + (1.0 - self.floor * self.num_buckets) * w

    def _take(self, b, k):
        out = []
        while k > 0:
            perm, pos = self._perm[b], self._pos[b]
            n = min(k, len(perm) - pos)
            out.append(perm[pos:pos + n])
            self._pos[b] += n
            k -= n
            if self._pos[b] == len(perm):
                self._perm[b] = self.rng.permutation(self._rows[b])
                self._pos[b] = 0
        return np.concatenate(out) if out else np.empty(0, dtype=np.int64)

    def sample(self, batch_size, step):
        """Dataset row indices for one training step."""
        probs = self.bucket_probs(step)
        counts = self.rng.multinomial(batch_size, probs)
        idx = np.concatenate([self._take(b, k) for b, k in enumerate(counts) if k > 0])
        self.rng.shuffle(idx)
        self._last = {'probs': probs, 'counts': counts}
        return idx.tolist()

    # ----------------------------------------------------------------- updates

    def update(self, indices, rewards):
        """Update per-bucket success estimates from one step's rewards.

        Args:
            indices: the row indices returned by sample(), in the same order as rewards.
            rewards: per prompt, the rewards of its group of responses.
        """
        assert len(indices) == len(rewards)
        succ = defaultdict(list)          # bucket -> per-sample success (0/1)
        zero_signal = defaultdict(list)   # bucket -> per-group "all rewards equal"
        for i, group in zip(indices, rewards):
            b = int(self.row_bucket[i])
            r = np.asarray(group, dtype=np.float64).reshape(-1)
            succ[b].extend((np.abs(r - SUCCESS_REWARD) < 1e-6).astype(np.float64))
            zero_signal[b].append(float(r.std() == 0))

        batch_rate = np.full(self.num_buckets, np.nan)
        batch_zero = np.full(self.num_buckets, np.nan)
        for b, s in succ.items():
            batch_rate[b] = np.mean(s)
            batch_zero[b] = np.mean(zero_signal[b])
            # Only buckets sampled this step are updated; others keep their estimate.
            self.p[b] = (1.0 - self.ema_alpha) * self.p[b] + self.ema_alpha * batch_rate[b]
        self._last.update({'batch_rate': batch_rate, 'batch_zero': batch_zero})

    # ----------------------------------------------------------------- logging

    def metrics(self, prefix='curriculum/'):
        """Flat dict for wandb: EMA estimate, batch share, batch success per bucket."""
        out = {}
        for b, name in enumerate(self.bucket_names):
            out[f'{prefix}p_ema/{name}'] = float(self.p[b])
            if 'probs' in self._last:
                out[f'{prefix}prob/{name}'] = float(self._last['probs'][b])
                out[f'{prefix}count/{name}'] = int(self._last['counts'][b])
            if 'batch_rate' in self._last and not np.isnan(self._last['batch_rate'][b]):
                out[f'{prefix}batch_success/{name}'] = float(self._last['batch_rate'][b])
                out[f'{prefix}batch_zero_signal/{name}'] = float(self._last['batch_zero'][b])
        return out

    def state_dict(self):
        return {'p': self.p.tolist(), 'rng': self.rng.bit_generator.state}

    def load_state_dict(self, state):
        self.p = np.asarray(state['p'], dtype=np.float64)
        self.rng.bit_generator.state = state['rng']


# --------------------------------------------------------------------------- demo


def _simulate(difficulty_path, mode, steps=100, batch_size=128, group_size=8, seed=0):
    """Fake policy whose per-bucket success rises when that bucket is trained on."""
    s = CurriculumSampler(difficulty_path, mode=mode, num_training_steps=steps, seed=seed)
    rng = np.random.default_rng(seed + 1)
    # Rough SFT starting success per bucket, from the eval prompts.
    true_p = {'n3_addsub': 0.44, 'n3_mul': 0.16, 'n3_div': 0.30,
              'n4_addsub': 0.43, 'n4_mul': 0.14, 'n4_div': 0.01}
    tp = np.array([true_p.get(n, 0.3) for n in s.bucket_names])
    zero = []
    for step in range(steps):
        idx = s.sample(batch_size, step)
        b = s.row_bucket[idx]
        rewards = [np.where(rng.random(group_size) < tp[bb], 1.0, 0.1) for bb in b]
        s.update(idx, rewards)
        zero.append(np.mean([r.std() == 0 for r in rewards]))
        # Learning: each sampled bucket moves toward 1 a little.
        for bb, c in zip(*np.unique(b, return_counts=True)):
            tp[bb] += 0.0004 * c * (1 - tp[bb])
    print(f"{mode:9s} zero-signal frac first10 {np.mean(zero[:10]):.2f} last10 {np.mean(zero[-10:]):.2f} | "
          + ' '.join(f"{n}:{p:.2f}/{q:.2f}" for n, p, q in zip(s.bucket_names, s.p, s.bucket_probs(steps - 1))))


if __name__ == '__main__':
    import argparse
    import os

    parser = argparse.ArgumentParser(description='Simulate the sampler on a fake policy.')
    parser.add_argument('--difficulty_path', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'difficulty_train.json'))
    args = parser.parse_args()
    print("per bucket: estimated p / share of batch at the last step")
    for m in ('uniform', 'fixed', 'adaptive'):
        _simulate(args.difficulty_path, m)
