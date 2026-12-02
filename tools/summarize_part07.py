"""Render only completed, measured reports into chapter 36; never invent missing results."""
from pathlib import Path
import json,re,hashlib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/part07'
def load(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
service=load('service-validation.json')
baseline=load('batching-baseline.json');dynamic=load('batching-dynamic.json')
auto=load('batching-auto-default.json')
retrieval=load('course-retrieval.json');env=load('environment.json')
if not env.get('tf_gpu_confirmed'):
    raise ValueError('Do not describe TF Serving as GPU-verified without device evidence')
builds={name:load(name+'-build.json') for name in ['bge_fp32','bge_fp16']}
for name in ['gateway-validation-bge_fp16.json','gateway-validation-tf.json']:load(name)
grpc=load('grpc-validation.json');tf_grpc=load('tf-grpc-validation.json')
lines=['### 实际服务、精度与性能','',
       '本次使用RTX 4060 Ti 16GB，在WSL2 Docker中完成两套GPU服务调用。'
       '转换端使用CPU TensorFlow，TF Serving端是否使用GPU依据实际设备日志核验。'
       '实验共享GPU，以下数据用于复现和观察趋势，不作为独占硬件的容量承诺。','',
       '| 服务/配置 | 最大绝对误差 | 最小余弦 | 最大范数误差 | 六问Top-1 |',
       '|---|---:|---:|---:|---:|']
for name in ['bge_fp32','bge_fp16','tf']:
    d=service[name];m=d['parity']
    lines.append(f"| {name} | {m['max_abs_error']:.3g} | {m['min_cosine']:.8f} | {m['max_norm_error']:.3g} | {sum(a==b for a,b in zip(d['retrieval']['top1'],d['retrieval']['expected']))}/6 |")
lines+=['','所有服务还通过四组动态形状与padding不变性检查；数值门槛同时约束方向、绝对误差与归一化。'
        '两种文本网关都通过有效请求和10类非法输入回归；Triton与TF Serving的gRPC接口也通过同源向量对照。'
        '默认FP16配置的范数误差高于FP32：输出类型为FP32，不代表归一化中间运算一定采用完整FP32精度。'
        '本章允许0.001范数误差；要求更严格时应另行验证关键层精度约束或输出端再次归一化。','',
        '| 配置 | B×S | HTTP P50/ms | HTTP P95/ms | 吞吐/文本每秒 |',
        '|---|---|---:|---:|---:|']
for name in ['bge_fp32','bge_fp16','tf']:
    for row in service[name]['serial_http']:
        lines.append(f"| {name} | {row['batch']}×{row['length']} | {row['p50_ms']:.2f} | {row['p95_ms']:.2f} | {row['texts_per_second']:.1f} |")
lines+=['','这些样本提前完成分词，每组5次预热、30次串行HTTP请求，包含JSON编码、连接与服务执行、响应解析。'
        '不要把它们写成GPU kernel耗时，也不要把batch=8的每请求耗时理解为每条文本耗时。','',
        '| TensorRT配置 | engine/MB | 构建秒数 | 激活/MB | 权重/MB |', '|---|---:|---:|---:|---:|']
for name,data in builds.items():
    text=(OUT/('build-'+name.removeprefix('bge_')+'.log')).read_text(encoding='utf-8')
    activation=int(re.findall(r'Total Activation Memory: (\d+) bytes',text)[-1])
    weights=int(re.findall(r'Total Weights Memory: (\d+) bytes',text)[-1])
    lines.append(f"| {name} | {data['engine_bytes']/1e6:.2f} | {data['build_seconds']:.1f} | {activation/1e6:.2f} | {weights/1e6:.2f} |")
lines+=['','构建环境TensorRT版本为`'+builds['bge_fp16']['tensorrt']+'`。'
        'FP32构建未关闭TF32；MB使用十进制。激活和权重是构建器日志中的内存报告，不能当作整个服务的常驻显存。'
        '精度改变还会影响算子选择与融合，因此激活内存不一定只按位宽减半。'
        '构建镜像继承服务镜像，仅补充匹配的Python绑定；两者原生TensorRT库一致。构建秒数仅计build_serialized_network，不含镜像解包和ONNX读取。','',
        '### 动态批处理的实际执行计数','',
        '下面对比同一FP16 engine的三种调度配置。每组使用64次请求、并发8、B=1、S=128；计时窗口外另用12条不同文本核验并发结果。','',
        '| 配置 | 请求数/并发 | 服务执行次数 | 平均有效batch | 吞吐/文本每秒 | P95/ms |',
        '|---|---|---:|---:|---:|---:|']
for d in [auto,baseline,dynamic]:
    lines.append(f"| {d['label']} | {d['requests']}/{d['concurrency']} | {d['server_counter_delta']['execution_count']} | {d['effective_batch']:.2f} | {d['texts_per_second']:.1f} | {d['p95_ms']:.2f} |")
lines+=['','显式动态配置首选batch为4/8，最大等待1000微秒。'
        '有效batch由服务器新增inference count除以execution count得到，不是根据吞吐反推。'
        '短样本和共享GPU会影响结果，吞吐提高不代表所有请求的尾延迟都会降低。','',
        '首次未关闭自动补全时，磁盘配置虽然没有dynamic_batching，后端却自动补成preferred batch=32、等待0微秒。'
        '因此auto_default已经发生机会性合批，不能称作“批处理关闭”的基线。随后用--disable-auto-complete-config重建服务，'
        'baseline的64次请求对应64次执行，才得到真正对照。生效配置保存在config-auto-default.json、config-baseline.json与config-dynamic.json中。'
        '本次短采样中手工参数没有超过默认自动合批，不能把添加参数直接等同于优化成功；正式选择应按负载与延迟目标重复测量。'
        '每组计时后还对12条不同文本做并发回归，避免相同文本掩盖结果错序。','',
        '### 原生执行日志与检索输出','']
for name in ['fp32','fp16']:
    path=OUT/f'trtexec-{name}.txt'
    text=path.read_text(encoding='utf-8',errors='replace')
    selected=[line for line in text.splitlines() if 'GPU Compute Time:' in line and 'Total GPU Compute Time:' not in line]
    if not selected:raise ValueError('Missing real trtexec timing: '+str(path))
    lines += ['`'+name+'`，原生TensorRT工具、B=8、S=128，输入来自同一tokenizer：','', '```text',selected[-1],'```','']
lines+=['原生工具与PyTorch CUDA事件、HTTP请求的测量边界不同，不把不同口径直接相除当成加速比。'
        '完整原始样本和工具日志随本章报告保留。','',
        f"课程检索示例查询：**{retrieval['query']}**。教学索引包含{retrieval['chunks']}个片段，范围仅为第1、9、13、16、29章，并非整本课程。",'']
for i,result in enumerate(retrieval['top3'],1):
    lines += [f"{i}. `{result['source']}`，相似度{result['score']:.4f}。",'',
              '```text',result['text'][:180].replace('\n',' '),'```','']
lines+=['分数用于本次候选片段排序，不是答案正确的概率；输出是课程原文，不是生成式回答。','',
        '部署版本、镜像摘要见[环境报告](../outputs/part07/environment.json)，'
        '逐条服务样本见[服务报告](../outputs/part07/service-validation.json)，'
        '动态批处理见[优化报告](../outputs/part07/batching-dynamic.json)，'
        '关键启动日志见[服务日志摘录](../outputs/part07/service-evidence.txt)。','']
chapter=ROOT/'第七部分-扩展应用与探索/36-Embedding模型的服务化部署与推理优化.md'
s=chapter.read_text(encoding='utf-8')
begin='[//]: # (BEGIN_MEASURED_SERVICES)';end='[//]: # (END_MEASURED_SERVICES)'
s=s.replace('<!-- BEGIN_MEASURED_SERVICES -->',begin).replace('<!-- END_MEASURED_SERVICES -->',end)
block=begin+'\n\n'+'\n'.join(lines)+'\n'+end+'\n\n'
if begin in s:s=re.sub(re.escape(begin)+r'.*?'+re.escape(end)+r'\s*',lambda _:block,s,flags=re.S)
else:s=s.replace('## 自己完成一次验收',block+'## 自己完成一次验收')
chapter.write_text(s,encoding='utf-8')
sources=['service-validation.json','batching-baseline.json','batching-dynamic.json','course-retrieval.json','environment.json',
         'batching-auto-default.json','bge_fp32-build.json','bge_fp16-build.json','trtexec-fp32.txt','trtexec-fp16.txt',
         'grpc-validation.json','tf-grpc-validation.json','model-manifest.json']
(OUT/'chapter-evidence-manifest.json').write_text(json.dumps({n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in sources},indent=2)+'\n')
print('Chapter service measurements updated from real reports.')
