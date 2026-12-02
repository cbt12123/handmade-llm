"""Paired, alternating policy measurements on identical tokens and FP16 engine."""
import time
import numpy as np
from common import TEXTS, encode_inputs, compare, require_parity, retrieval, save
from check_services import infer
from padding import plan_batches, restore_vectors


def run(jobs):
    return restore_vectors([(ids, infer('bge_fp16', feed)) for ids, feed in jobs],
                           sum(len(ids) for ids, _ in jobs))


def main():
    workloads = {'short': TEXTS, 'mixed': [
        '向量检索如何部署？', '如何理解梯度？', 'Python列表是什么？', 'CUDA线程如何工作？',
        *['部署模型时应检查输入长度、批处理与向量精度。' * n for n in [3, 4, 5, 5]],
        *['向量检索需要保留文档来源，优化推理时不能改变输入的有效token。' * n for n in [7, 8, 9, 10]],
    ]}
    report = {'route': 'bge_fp16', 'warmup_each': 5, 'rounds': 30,
              'timing': 'serial HTTP plus policy execution/row restoration; tokenizer and planning excluded',
              'order': 'alternate fixed512/buckets first each round; shared GPU; no capacity claim',
              'workloads': {}}
    for name, texts in workloads.items():
        feed = encode_inputs(texts, 512)
        plans = {p: plan_batches(feed, p) for p in ['fixed512', 'buckets']}
        reference = infer('bge_fp32', feed)
        actual = {p: run(jobs) for p, jobs in plans.items()}
        quality = {p: compare(reference, v) for p, v in actual.items()}
        for q in quality.values():
            require_parity(q)
        cross = compare(actual['fixed512'], actual['buckets']); require_parity(cross)
        for _ in range(5):
            for jobs in plans.values():
                run(jobs)
        samples = {p: [] for p in plans}
        for i in range(30):
            for policy in list(plans)[::1 if i % 2 == 0 else -1]:
                start = time.perf_counter(); run(plans[policy])
                samples[policy].append((time.perf_counter()-start)*1000)
        rows = {}
        for policy, jobs in plans.items():
            times = samples[policy]
            rows[policy] = {'jobs': [{'rows': ids, 'shape': list(x['input_ids'].shape)} for ids, x in jobs],
                            'padded_tokens': sum(x['input_ids'].size for _, x in jobs),
                            'milliseconds': times, 'p50_ms': float(np.median(times)),
                            'p95_ms': float(np.percentile(times, 95)),
                            'texts_per_second': len(texts)*1000/float(np.mean(times)), 'parity': quality[policy]}
            if name == 'short':
                rows[policy]['retrieval'] = retrieval(actual[policy])
        report['workloads'][name] = {'texts': texts, 'token_lengths': feed['attention_mask'].sum(axis=1).tolist(),
                                     'effective_tokens': int(feed['attention_mask'].sum()),
                                     'cross_policy_parity': cross, 'policies': rows}
        save('padding-optimization.json', report)
        print(name, {p: {k: rows[p][k] for k in ['padded_tokens','p50_ms','p95_ms']} for p in rows}, flush=True)


if __name__ == '__main__':
    main()
