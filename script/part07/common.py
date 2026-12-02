"""Chapter 36: shared, explicit embedding contract (no server dependencies)."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/part07'
MODEL = ROOT / 'models/bge-base-zh-v1.5'
NAMES = ['input_ids', 'attention_mask', 'token_type_ids']
INSTRUCTION = '为这个句子生成表示以用于检索相关文章：'

@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

def encode_inputs(texts, length=None):
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError('texts must be a nonempty list of nonempty strings')
    return dict(tokenizer()(texts, padding='max_length' if length else True,
                           truncation=True, max_length=length or 512,
                           return_tensors='np'))

def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def compare(reference, actual):
    a, b = np.asarray(reference, dtype=np.float32), np.asarray(actual, dtype=np.float32)
    if a.shape != b.shape or not np.isfinite(b).all():
        raise ValueError('invalid output shape or nonfinite embedding')
    return {'max_abs_error': float(np.max(np.abs(a-b))),
            'min_cosine': float(np.min(np.sum(a*b, axis=1) /
                             (np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)))),
            'max_norm_error': float(np.max(np.abs(np.linalg.norm(b,axis=1)-1)))}

def require_parity(metric, min_cosine=0.999, max_abs_error=0.01, max_norm_error=0.001):
    if (metric['min_cosine'] < min_cosine or metric['max_abs_error'] > max_abs_error
            or metric['max_norm_error'] > max_norm_error):
        raise ValueError(f'embedding contract failed: {metric}')

PASSAGES = ['Python列表可以保存多个元素，通过索引访问，也可以用for循环遍历。',
            '梯度下降根据损失函数的梯度更新模型参数，学习率控制每次更新的步长。',
            'KV缓存复用历史token的键和值，减少自回归生成过程中的重复计算。',
            'CUDA线程组成线程块，块内线程可以通过共享内存复用数据。',
            'Agent通过工具调用、任务状态与规则完成多步骤任务。',
            'HTTP服务接收请求并返回响应，部署时需要设置超时与输入限制。']
QUERIES = ['怎么遍历列表？','学习率影响什么？','生成时为什么保存过去的键和值？',
           'GPU线程如何共享数据？','怎样让助手分步骤调用工具？','模型怎样通过网络接口提供服务？']
TEXTS = PASSAGES + [INSTRUCTION+q for q in QUERIES]

def retrieval(vectors):
    scores = vectors[len(PASSAGES):] @ vectors[:len(PASSAGES)].T
    top = scores.argmax(axis=1).tolist()
    return {'top1': top, 'expected': list(range(len(QUERIES))),
            'accuracy': sum(i==j for i,j in enumerate(top))/len(top),
            'note': 'six hand-written educational probes, not a public retrieval benchmark'}
