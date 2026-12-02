"""Insert measured padding results, preserving the full experiment and limitations."""
import hashlib
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root/'outputs/part07'
report = json.loads((out/'padding-optimization.json').read_text(encoding='utf-8'))
lines = ['### 分桶优化的实测对照', '',
         '以下数据来自同一次补充实验；两组策略各预热5次，交替顺序测30轮。'
         '每行时间是完成整个12条文本集合的耗时，不是单条延迟。短文本与混合集合分别比较，不与前一次服务实验跨运行相除。', '',
         '| 负载 | 策略 | 各请求B×S | 补齐后token位置数 | 整批P50/ms | 整批P95/ms | 文本/秒 |',
         '|---|---|---|---:|---:|---:|---:|']
for name, item in report['workloads'].items():
    label = '短文本' if name == 'short' else '长短混合'
    for policy, row in item['policies'].items():
        shape = '、'.join('×'.join(map(str, job['shape'])) for job in row['jobs'])
        lines.append(f"| {label} | {policy} | {shape} | {row['padded_tokens']} | "
                     f"{row['p50_ms']:.2f} | {row['p95_ms']:.2f} | {row['texts_per_second']:.1f} |")
lines.append('')
for name, item in report['workloads'].items():
    a, b = item['policies']['fixed512'], item['policies']['buckets']
    label = '短文本' if name == 'short' else '长短混合'
    lines += [f"{label}有效token长度为`{item['token_lengths']}`，有效token总数{item['effective_tokens']}。"
              f"分桶后补齐位置减少{(1-b['padded_tokens']/a['padded_tokens'])*100:.1f}%，"
              f"本次整批P50比值为{a['p50_ms']/b['p50_ms']:.2f}倍（fixed512/buckets）。"
              f"两策略输出最小余弦为{item['cross_policy_parity']['min_cosine']:.8f}，"
              f"最大绝对差为{item['cross_policy_parity']['max_abs_error']:.6f}。", '']
    if name == 'short':
        assert a['retrieval']['accuracy'] == b['retrieval']['accuracy'] == 1
        lines += ['短文本两种策略均保留六问Top-1的6/6结果。', '']
lines += ['所有策略还分别通过同批FP32参考的方向、绝对误差与范数门槛。'
          '这只是共享GPU上的两种固定教学负载，不是生产流量分布；'
          '没有测到的参数范围、分桶边界搜索和多实例收益不作外推。'
          '原始样本、有效长度与每个桶的原始行号见[分桶优化报告](../outputs/part07/padding-optimization.json)。', '']
begin='[//]: # (BEGIN_PADDING_OPTIMIZATION)'; end='[//]: # (END_PADDING_OPTIMIZATION)'
block=begin+'\n\n'+'\n'.join(lines)+'\n'+end+'\n\n'
chapter=root/'第七部分-扩展应用与探索/36-Embedding模型的服务化部署与推理优化.md'
s=chapter.read_text(encoding='utf-8')
if begin in s:
    s=re.sub(re.escape(begin)+r'.*?'+re.escape(end)+r'\s*',lambda _:block,s,flags=re.S)
else:
    s=s.replace('分桶也有代价：',block+'分桶也有代价：')
chapter.write_text(s,encoding='utf-8')
manifest=out/'chapter-evidence-manifest.json'
m=json.loads(manifest.read_text())
m['padding-optimization.json']=hashlib.sha256((out/'padding-optimization.json').read_bytes()).hexdigest()
manifest.write_text(json.dumps(m,indent=2)+'\n')
print('Measured padding results inserted.')
