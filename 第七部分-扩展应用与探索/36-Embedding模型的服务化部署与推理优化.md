# 第36章 Embedding模型的服务化部署与推理优化

这一章完成一个完整专题：把同一个中文Embedding模型变成可调用服务，用它检索课程资料，再检验转换和优化有没有改变结果。我们走两条路线：PyTorch → ONNX → TensorRT → Triton Inference Server，以及同源PyTorch权重 → TensorFlow → SavedModel → TensorFlow Serving。

两条路线共享模型权重、文本处理规则和评价输入。读者可以先完成一条，再通过另一条理解执行引擎与服务框架各自负责什么。完整脚本和环境入口见[部署附件](../assets/part07/README.md)。本章不是用生成模型回答问题，也不训练新的Embedding模型。

![BGE两条部署路线与共同验收指标](../images/part07-embedding-routes.png)

## 从一句问题到一组向量

假设你问“生成时为什么保存过去的键和值？”，资料中写的是“KV缓存复用历史token的键和值”。关键词不完全一致，但两句话讨论同一件事。Embedding模型把文本转换为固定长度向量，让我们可以比较问题与资料的相关程度。

流程分成两段。离线阶段把资料切成片段，生成向量并保存片段来源；在线阶段只对新问题生成向量，再计算它与资料向量的相似度。Embedding服务负责文本或token到向量，检索应用负责切片、索引、排序和来源展示。两者不要混为一个模型功能。

本章使用`BAAI/bge-base-zh-v1.5`，原始PyTorch权重约409 MB。下载文件大小、运行显存和TensorRT engine大小是三个不同指标：运行还需要中间激活、执行工作区和框架内存；engine包含针对硬件构建的执行信息。不要根据409 MB推断服务只消耗409 MB显存。

模型不是自回归生成器：它一次编码整段输入，不逐token生成答案，也没有本章需要维护的生成式KV缓存。对这一类编码器，序列长度、padding和批处理特别影响工作量。

## 先固定正确的输入输出约定

BGE的分词输出包括`input_ids`、`attention_mask`、`token_type_ids`，形状都为`[B,S]`。B是batch内的文本数，S是补齐后的token长度。`attention_mask`中的0表示补齐位置。长度按token计算，不按汉字数计算。

句向量取编码器最后一层第一个token的表示，即CLS池化，然后做L2归一化。本模型输出维度为768，所以最终输出是`[B,768]`，不是`[B,S,768]`。不同模型的池化方式不同；不要把E5的平均池化直接复制到BGE。

```python
hidden = encoder(**inputs).last_hidden_state
sentence = hidden[:, 0, :]
embedding = torch.nn.functional.normalize(sentence.float(), p=2, dim=-1)
```

归一化是把每个向量除以自己的长度。两个归一化向量的点积就是余弦相似度。例如`[3,4]`归一化后是`[0.6,0.8]`；它与自己点积为1，与`[1,0]`点积为0.6。向量维度虽然增加到768，计算规则仍然一样。

中文检索查询按模型约定添加指令“为这个句子生成表示以用于检索相关文章：”，资料片段不加指令。这个步骤属于应用契约，应在所有后端保持一致。前缀不能在客户端和服务端各添加一次，也不能因为部署后接口改变就漏掉。

本章把分词留在CPU，把编码器、CLS池化、归一化包装为统一的导出模块。这样GPU端直接返回句向量，避免把整份token表示拷回CPU后再处理。TF Serving入口使用INT32，TensorRT入口使用与导出ONNX一致的INT64；客户端显式转换，不能只改JSON里的类型标签。

边界规则同样重要：原始文本接口拒绝空列表和空白文本；超过512 token的文本明确截断，资料切片时优先避免截断；模型张量接口只接受形状相同的三组输入。原始文本不为空并不意味着任意手工构造的token张量都有效。

## 环境与可复现产物

本章实际在Windows上的WSL2 Ubuntu与Docker中运行，GPU为RTX 4060 Ti 16GB。编辑仍可使用Windows VS Code。宿主机无需安装两套互相影响的TensorFlow与TensorRT包，转换与服务分别使用容器。

模型只有几百MB，不代表部署环境也只有几百MB。GPU服务镜像包含CUDA、框架与执行库，需要额外的下载和磁盘空间；首次解包与模型恢复也不属于稳态推理耗时。

按职责分为开发、构建和服务环境：开发容器负责PyTorch、ONNX与TensorFlow导出；构建镜像继承Triton服务镜像，补充同版本TensorRT Python绑定；Triton与TF Serving分别加载engine和SavedModel。engine必须在目标兼容环境中构建，不把本机生成物当作可移植模型格式。

模型固定到具体HF revision，而不是每次运行追随`main`。下载清单记录每个文件的字节数和SHA256。只下载一种权重格式，避免把仓库中重复的权重副本也算成模型大小。模型下载、engine构建和服务启动时间各自记录，不混入稳定推理延迟。

实验产物分两层：`outputs/part07/build/`放ONNX、engine、SavedModel和参考数组；其余小型JSON报告与日志记录实际版本、形状、核验和耗时。大产物不随网页发布，读者按脚本重新生成。

## 建立PyTorch基线，再导出ONNX

先加载`eval()`状态的模型，用`inference_mode()`关闭梯度。相同输入重复运行应得到稳定向量。保存一组输入张量和参考向量，后面的比较必须使用这份输入，而不是重新切词后假设结果相同。

```bash
python3 script/part07/export_onnx.py
```

脚本将模型编码、CLS选择、FP32归一化作为同一个模块导出。ONNX输入的batch和sequence轴设为动态，输出只把batch轴设为动态。这里的“动态”表示计算图允许变化，还不等于TensorRT会接受任意形状。

```python
dynamic_axes = {
    "input_ids": {0: "batch", 1: "sequence"},
    "attention_mask": {0: "batch", 1: "sequence"},
    "token_type_ids": {0: "batch", 1: "sequence"},
    "embeddings": {0: "batch"},
}
```

本章PyTorch包装使用便于导出的eager attention，GPU基线也保留这一实现；它不是对所有PyTorch优化配置的穷尽比较。

先用ONNX Runtime运行导出文件，比较最大绝对误差、向量余弦相似度和归一化误差，再检查多组batch与长度。只运行ONNX checker能证明图结构合法，不能证明它与原模型语义相同。

ONNX中如果出现当前TensorRT不支持的算子，先定位导出版本与具体算子，使用明确的attention实现或修正导出包装。不要把整个模型悄悄切回PyTorch，却仍把报告写成TensorRT推理。

## 路线一：构建TensorRT engine

ONNX是用于交换模型的计算图格式，TensorRT根据目标GPU、精度和形状范围选择实现并构建执行计划。Triton Inference Server随后加载该计划。TensorRT本身不负责HTTP请求、模型版本目录或业务检索。

先构建FP32配置作为对照，再开启FP16。实际运行时发现基础Triton镜像没有Python构建绑定，因此使用配套Dockerfile添加10.13.2.6版本的shim与bindings，保留服务端原生TensorRT库。不要根据镜像支持TensorRT推理，就假定Python构建接口也已安装。默认FP32配置可能仍允许TF32，因此实验报告必须说明TF32是否关闭；“FP32 engine”指构建配置，不保证所有乘法内部都使用完整FP32尾数。

动态输入需要optimization profile。示例三组形状分别是`min=(1,8)`、`opt=(8,128)`、`max=(32,512)`。三个输入都使用同一范围。min和max规定支持边界，opt告诉构建器重点优化哪一类输入；它不是在线batch大小的固定值。

```python
profile.set_shape("input_ids", (1, 8), (8, 128), (32, 512))
```

为另外两个输入也设置profile。最大形状允许构建器考虑更大的激活和工作区，并不代表任意16GB GPU在同时运行其他模型时都有足够内存处理它。先小形状验证，再逐步扩展边界。

第一版使用一个profile方便教学，后续可针对短查询和长文档分别构建profile或模型。分桶能减少无意义补齐，但会增加调度和配置复杂度，必须通过实际请求分布决定是否值得。

FP16优化后，矩阵计算和存储可能更便宜，但归约、归一化等部分可能产生数值偏差。发现NaN、向量范数异常或排序变化时，要检查具体层与精度，而不是盲目放宽所有误差阈值。INT8留作探索：需要代表性校准或量化方案，并重新测量检索质量。

构建脚本会把engine写进Triton模型仓库，目录名与配置中的模型名一致，每个数值子目录代表一个版本：

```text
triton_models/
  bge_fp32/
    config.pbtxt
    1/model.plan
  bge_fp16/
    config.pbtxt
    1/model.plan
```

配置`max_batch_size: 32`时，输入`dims: [-1]`表示不包含batch轴的sequence维度；实际请求仍发送`[B,S]`。不要再写成`dims: [-1,-1]`，否则相当于额外增加了一维。

## 用Triton Inference Server提供服务

这里的Triton Inference Server与第31章的Triton编程语言不是同一个工具。前者加载模型并调度请求，后者用于编写GPU kernel。本章不要求重写BERT的所有算子。

服务启动后先访问就绪接口，再检查具体模型是否就绪。进程存在不等于engine加载成功。加载日志应显示模型名、版本与READY状态；客户端再发送推理请求，核验输出维度与数值。

```bash
curl --fail http://127.0.0.1:18500/v2/health/ready
curl --fail http://127.0.0.1:18500/v2/models/bge_fp16/ready
```

HTTP请求描述输入名、类型、形状和数据。实际项目可以使用二进制协议或gRPC减少JSON序列化成本；教学起步使用JSON便于查看。比较性能时，JSON编码、网络、排队和输出解析都算HTTP请求耗时，不能称作纯GPU时间。

动态批处理会在有限等待时间内组合兼容请求。对普通稠密输入，不同请求的sequence长度不一致时不能假定会自动拼成同一batch。先约定固定桶长，例如32、128、512，再按桶请求；或者由应用层做小批量补齐。ragged batching需要模型和配置专门配合，不是打开开关就能用于本章的普通BERT图。

调大实例数量可能增加并行能力，也可能争抢GPU和放大显存，不能默认实例越多越好。优化应记录并发数、batch、桶长、排队延迟和有效合批情况，在P95延迟约束下比较吞吐。

## 路线二：把同源权重转成TensorFlow

TensorFlow Serving主要加载SavedModel，不直接把TensorRT plan作为模型入口。我们从同一个BGE PyTorch检查点构建TensorFlow BERT，而不是把两条路线强行首尾连接。

```python
model = TFBertModel.from_pretrained(
    model_directory, from_pt=True, local_files_only=True
)
```

`from_pt`不是任意PyTorch程序的通用翻译器：它依赖已有的TensorFlow架构实现与权重映射。本章模型是BERT架构，使用对应的TFBertModel；换成其他Embedding架构时必须重新确认支持范围。

转换日志中的权重提示需要逐项判断。没有使用的分类头与缺失的编码器参数不是一回事。是否正确，最终仍以相同输入的输出核验为准。环境固定在支持TF BERT的Transformers与兼容Keras版本；不能把任意最新版包组合当作已经验证的环境。

导出时创建一个`tf.Module`，把BERT、CLS池化和归一化全部放入`tf.function`。签名使用三个命名的`TensorSpec([None,None], tf.int32)`，返回`{"embeddings": ...}`。签名是服务的输入输出契约，不只是保存文件时的附属信息。

先比较内存中的TF模型和PyTorch参考，再保存并重新加载SavedModel做第二次核验。第二次检查能发现签名导出错误、追踪错误或保存对象与实际调用对象不一致等问题。

```text
tf_models/
  bge/
    1/
      saved_model.pb
      variables/
```

这里的`1`也是模型版本，但它属于TF Serving的模型管理约定，与Triton目录里的版本号各自独立。改变文件夹名称不等于改变模型参数。

## 用TensorFlow Serving加载与调用

容器启动时指定模型根目录、模型名和REST端口。先查看模型状态，再通过`/v1/models/bge:predict`发送请求。请求中的`signature_name`对应导出时的`serving_default`。

```json
{
  "signature_name": "serving_default",
  "inputs": {
    "input_ids": [[101, 872, 1962, 102]],
    "attention_mask": [[1, 1, 1, 1]],
    "token_type_ids": [[0, 0, 0, 0]]
  }
}
```

上面的token只是说明张量结构；正式实验必须使用tokenizer生成的输入，不能靠手写词表ID评价模型效果。三组张量的batch与sequence应一致。多输出和单输出签名的JSON响应形式可能不同，客户端按实际响应解析。

需要区分CPU转换与GPU服务：为了降低转换环境依赖，TF导出可以在CPU完成；服务是否真的使用GPU，必须依据TF Serving启动日志中的GPU设备与运行证据判断。安装了GPU标签的镜像，不等于每次运算都在GPU执行。

TF Serving的线程池、batching配置和GPU内存设置也会影响结果。两套服务器不是只换一个URL就能在默认设置下做严格公平的速度排名。先给出可复现设置，再解释比较范围。

## 正确性、性能与应用效果分别验收

数值一致性使用同一份token数组，对照PyTorch参考。向量余弦相似度衡量方向接近程度，最大绝对误差定位单元素偏差，范数误差确认归一化未丢失。不同指标互相补充，任何一个都不能单独证明检索质量完全保持。服务回归默认同时要求最小余弦不低于0.999、最大绝对误差不超过0.01、最大范数误差不超过0.001；ONNX与TensorFlow转换使用更严格的门槛。

检索探针包含六条手写资料与对应问题，检查Top-1是否符合预期。这是教学回归用例，不是公开检索基准，也不能据此宣布模型在中文检索任务上达到某个准确率。更正式的评价需要独立语料、标注相关性和足够多的查询。

还要检查padding不变性：同一文本补齐到32和128 token后，向量应接近。服务形状检查覆盖短文本、batch>1与512长度。构建支持范围不代表所有边界都已经测过，报告列出的形状才是本次实际覆盖范围。

性能采用预热后采样，保存每次原始耗时，再计算P50和P95。batch=8的每请求耗时不是单条文本耗时；吞吐使用`文本数/总耗时`。分别比较短查询、小批文档与长文本，避免用一种形状的结果概括所有负载。

本章HTTP测量从客户端发起请求前开始，到结果解析完成结束；输入已提前分词，因此它包含序列化与服务执行，但不包含分词。应用层完整文本接口还应单独测量分词与截断。GPU执行时间另用TensorRT工具或CUDA事件记录，不用HTTP时间推算。

实验机器可能同时运行其他GPU服务。共享GPU时，速度记录只能作为本机演示数据；需要严格对比时，应在经授权的独占窗口交替测量不同后端，并记录GPU占用、功耗状态、版本与全部原始样本。我们不为得到漂亮加速比而停止其他应用。

## 接入课程检索与交付

应用读取课程Markdown，保留来源路径与片段序号，先生成资料向量。查询时加指令、生成查询向量、计算点积并显示Top-K资料。返回的是相关原文片段，不是大模型生成答案；没有证据时不添加模型不存在的结论。

索引中必须记录模型revision、池化方式、归一化规则、切片规则和后端版本。切换后端且通过误差核验后可以评估是否复用索引；更换模型或输入规则时则应重新生成资料向量。不要混用不同模型产生的768维向量，因为相同维数不代表相同语义空间。

交付不止一份engine：还包括固定版本、构建命令、启动命令、就绪检查、服务客户端、正确性报告、性能样本与适用边界。模型不可用时返回明确错误；不要把随机向量或零向量当作服务正常响应。

## 实测记录与阅读入口

本次模型转换使用PyTorch 2.11.0+cu129、Transformers 4.44.2、ONNX Runtime 1.20.1、TensorFlow CPU 2.16.2与tf-keras 2.16.0。CPU导出不等于GPU服务，服务结果另列。

| 核验 | 最大绝对误差 | 最小向量余弦 | 结果 |
|---|---:|---:|---|
| PyTorch → ONNX Runtime | $`6.85 \times 10^{-7}`$ | 0.99999988 | 通过 |
| PyTorch → TensorFlow | $`2.09 \times 10^{-7}`$ | 1.00000000 | 通过 |
| TensorFlow → SavedModel重载 | 0 | 1.00000000 | 通过 |

参考输入共12条，输出形状`[12,768]`；ONNX另检查`(1,8)`、`(2,32)`、`(4,128)`、`(1,512)`四组形状。六条教学探针在两类导出模型中均命中预期资料。误差中的余弦可能因浮点舍入略高于1，不代表相似度定义改变。

实际TF转换日志包含：

```text
Some weights of the PyTorch model were not used ... ['embeddings.position_ids']
All the weights of TFBertModel were initialized from the PyTorch model.
```

这里未使用的是位置ID缓冲区，不能仅凭通用提示文字判定成功或失败；本章用相同输入的数值对照确认结果。原始小型报告保留在`outputs/part07/`。复现时以[环境与运行指南](../assets/part07/README.md)为入口。没有执行成功的项目明确标记为未验证，不用示例数字代替运行证据。

[//]: # (BEGIN_MEASURED_SERVICES)

### 实际服务、精度与性能

本次使用RTX 4060 Ti 16GB，在WSL2 Docker中完成两套GPU服务调用。转换端使用CPU TensorFlow，TF Serving端是否使用GPU依据实际设备日志核验。实验共享GPU，以下数据用于复现和观察趋势，不作为独占硬件的容量承诺。

| 服务/配置 | 最大绝对误差 | 最小余弦 | 最大范数误差 | 六问Top-1 |
|---|---:|---:|---:|---:|
| bge_fp32 | 0.000175 | 0.99999970 | 5.96e-08 | 6/6 |
| bge_fp16 | 0.000722 | 0.99999231 | 0.000519 | 6/6 |
| tf | 4.54e-05 | 0.99999994 | 1.19e-07 | 6/6 |

所有服务还通过四组动态形状与padding不变性检查；数值门槛同时约束方向、绝对误差与归一化。两种文本网关都通过有效请求和10类非法输入回归；Triton与TF Serving的gRPC接口也通过同源向量对照。默认FP16配置的范数误差高于FP32：输出类型为FP32，不代表归一化中间运算一定采用完整FP32精度。本章允许0.001范数误差；要求更严格时应另行验证关键层精度约束或输出端再次归一化。

| 配置 | B×S | HTTP P50/ms | HTTP P95/ms | 吞吐/文本每秒 |
|---|---|---:|---:|---:|
| bge_fp32 | 1×32 | 5.65 | 6.29 | 177.1 |
| bge_fp32 | 8×128 | 15.24 | 16.12 | 525.0 |
| bge_fp32 | 1×512 | 9.64 | 10.75 | 102.4 |
| bge_fp16 | 1×32 | 3.33 | 3.95 | 295.0 |
| bge_fp16 | 8×128 | 7.88 | 8.73 | 1008.7 |
| bge_fp16 | 1×512 | 5.15 | 5.75 | 196.5 |
| tf | 1×32 | 36.29 | 40.57 | 27.2 |
| tf | 8×128 | 53.15 | 58.27 | 149.1 |
| tf | 1×512 | 43.36 | 45.25 | 23.1 |

这些样本提前完成分词，每组5次预热、30次串行HTTP请求，包含JSON编码、连接与服务执行、响应解析。不要把它们写成GPU kernel耗时，也不要把batch=8的每请求耗时理解为每条文本耗时。

| TensorRT配置 | engine/MB | 构建秒数 | 激活/MB | 权重/MB |
|---|---:|---:|---:|---:|
| bge_fp32 | 408.60 | 12.1 | 1459.68 | 406.71 |
| bge_fp16 | 207.46 | 31.6 | 151.87 | 203.36 |

构建环境TensorRT版本为`10.13.2.6`。FP32构建未关闭TF32；MB使用十进制。激活和权重是构建器日志中的内存报告，不能当作整个服务的常驻显存。精度改变还会影响算子选择与融合，因此激活内存不一定只按位宽减半。构建镜像继承服务镜像，仅补充匹配的Python绑定；两者原生TensorRT库一致。构建秒数仅计build_serialized_network，不含镜像解包和ONNX读取。

### 动态批处理的实际执行计数

下面对比同一FP16 engine的三种调度配置。每组使用64次请求、并发8、B=1、S=128；计时窗口外另用12条不同文本核验并发结果。

| 配置 | 请求数/并发 | 服务执行次数 | 平均有效batch | 吞吐/文本每秒 | P95/ms |
|---|---|---:|---:|---:|---:|
| auto_default | 64/8 | 33 | 1.94 | 604.9 | 16.23 |
| baseline | 64/8 | 64 | 1.00 | 256.7 | 33.88 |
| dynamic | 64/8 | 26 | 2.46 | 536.9 | 20.08 |

显式动态配置首选batch为4/8，最大等待1000微秒。有效batch由服务器新增inference count除以execution count得到，不是根据吞吐反推。短样本和共享GPU会影响结果，吞吐提高不代表所有请求的尾延迟都会降低。

首次未关闭自动补全时，磁盘配置虽然没有dynamic_batching，后端却自动补成preferred batch=32、等待0微秒。因此auto_default已经发生机会性合批，不能称作“批处理关闭”的基线。随后用--disable-auto-complete-config重建服务，baseline的64次请求对应64次执行，才得到真正对照。生效配置保存在config-auto-default.json、config-baseline.json与config-dynamic.json中。本次短采样中手工参数没有超过默认自动合批，不能把添加参数直接等同于优化成功；正式选择应按负载与延迟目标重复测量。每组计时后还对12条不同文本做并发回归，避免相同文本掩盖结果错序。

### 原生执行日志与检索输出

`fp32`，原生TensorRT工具、B=8、S=128，输入来自同一tokenizer：

```text
[12/02/2026-02:22:50] [I] GPU Compute Time: min = 9.79352 ms, max = 11.273 ms, mean = 10.2758 ms, median = 10.2164 ms, percentile(90%) = 10.8137 ms, percentile(95%) = 10.9814 ms, percentile(99%) = 11.273 ms
```

`fp16`，原生TensorRT工具、B=8、S=128，输入来自同一tokenizer：

```text
[12/02/2026-02:22:51] [I] GPU Compute Time: min = 3.33107 ms, max = 4.138 ms, mean = 3.48044 ms, median = 3.36537 ms, percentile(90%) = 4.02945 ms, percentile(95%) = 4.11093 ms, percentile(99%) = 4.138 ms
```

原生工具与PyTorch CUDA事件、HTTP请求的测量边界不同，不把不同口径直接相除当成加速比。完整原始样本和工具日志随本章报告保留。

课程检索示例查询：**生成时为什么要使用KV缓存？**。教学索引包含155个片段，范围仅为第1、9、13、16、29章，并非整本课程。

1. `第三部分-机器学习与深度学习/13-注意力与Transformer.md`，相似度0.5090。

```text
交叉注意力中，Q来自当前目标序列，K与V来自源序列或另一信息源，因此查询长度与被读取长度可以不同。生成模型的KV cache缓存过去Key/Value以减少重复计算，后面部署部分再讲。
```

2. `第四部分-大模型与部署/16-生成策略与KV缓存.md`，相似度0.5082。

```text
它避免重复计算旧位置的投影、前馈网络等，并复用旧KV。但新Query仍读取越来越长的历史。因此缓存不会让任意长上下文的每一步都具有相同成本，也不会消除注意力对历史数据的访问。
```

3. `第四部分-大模型与部署/16-生成策略与KV缓存.md`，相似度0.4698。

```text
**Prefill**处理完整输入提示，生成各层初始KV Cache，并计算第一个新增token的分布。**Decode**通常每次只输入一个新token，用旧缓存产生下一项。
```

分数用于本次候选片段排序，不是答案正确的概率；输出是课程原文，不是生成式回答。

部署版本、镜像摘要见[环境报告](../outputs/part07/environment.json)，逐条服务样本见[服务报告](../outputs/part07/service-validation.json)，动态批处理见[优化报告](../outputs/part07/batching-dynamic.json)，关键启动日志见[服务日志摘录](../outputs/part07/service-evidence.txt)。

[//]: # (END_MEASURED_SERVICES)

## 自己完成一次验收

在同一模型与输入约定下，分别调用两套服务；检查输出为`[B,768]`且无NaN；比较向量误差、padding影响与检索结果。改变batch或文本长度，解释为什么吞吐和单次延迟可能朝不同方向变化。最后说明：换一张GPU时哪些文件可以复制，哪些engine需要重新构建，哪些性能结论必须重新测量。

参考资料：[BGE官方模型卡](https://huggingface.co/BAAI/bge-base-zh-v1.5)、[Triton后端机制](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/backend/README.html)、[TensorFlow SavedModel](https://www.tensorflow.org/guide/saved_model/)。具体环境版本以本章实际报告为准。
