"""Reduce masked padding without changing tokens, and restore original row order."""
import numpy as np


def plan_batches(feed, policy):
    size = feed['attention_mask'].shape[0]
    if policy == 'fixed512':
        return [(list(range(size)), feed)]
    if policy != 'buckets':
        raise ValueError('unknown padding policy')
    lengths = feed['attention_mask'].sum(axis=1)
    groups = {32: [], 128: [], 512: []}
    for i, length in enumerate(lengths):
        bucket = next(b for b in groups if length <= b)
        groups[bucket].append(i)
    return [(ids, {k: v[ids, :bucket] for k, v in feed.items()})
            for bucket, ids in groups.items() if ids]


def restore_vectors(parts, size):
    result = np.empty((size, parts[0][1].shape[1]), dtype=np.float32)
    for ids, vectors in parts:
        result[ids] = vectors
    return result
