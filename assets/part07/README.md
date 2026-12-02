# 第36章环境、源码与复现入口

同源模型：`BAAI/bge-base-zh-v1.5`，revision `f03589ceff5aac7111bd60cfc7d497ca17ecac65`。本目录不包含权重、ONNX、TensorRT engine或SavedModel。运行命令使用WSL Bash，从课程根目录执行；实际机器根目录为`/mnt/g/project/handmade/handmade-llm-normal`，读者改成自己的路径。

## 文件与职责

| 文件 | 职责 |
|---|---|
| [common.py](../../script/part07/common.py) | 模型目录、tokenizer、查询指令、数值指标与教学检索探针 |
| [download_model.py](../../script/part07/download_model.py) | 下载固定版本并记录哈希 |
| [export_onnx.py](../../script/part07/export_onnx.py) | PyTorch基线、ONNX导出、动态形状核验 |
| [build_trt.py](../../script/part07/build_trt.py) | 在服务端相同TensorRT环境构建engine和模型配置 |
| [export_tensorflow.py](../../script/part07/export_tensorflow.py) | 同源TF权重转换、SavedModel导出与重载核验 |
| [check_services.py](../../script/part07/check_services.py) | 两类HTTP协议、输出核验和原始延迟样本 |
| [retrieve_course.py](../../script/part07/retrieve_course.py) | 真实课程片段索引、查询与来源展示 |

## 准备开发容器

可用[Dockerfile.dev](Dockerfile.dev)构建一个CPU转换环境。这里不要求GPU版PyTorch，真正的GPU服务由另外两个容器承担。实际实验复用本机已有训练镜像并在独立容器中安装固定依赖，基础镜像不同；完整版本以实验报告为准。

```bash
docker build -f assets/part07/Dockerfile.dev -t ch36-dev:local .
docker run -d --name ch36-dev --network host \
  -v "$PWD":/workspace -w /workspace ch36-dev:local
docker exec ch36-dev python3 script/part07/download_model.py
docker exec ch36-dev python3 script/part07/export_onnx.py
docker exec ch36-dev python3 script/part07/export_tensorflow.py
```

开发脚本需要Python 3.12、PyTorch 2.11、Transformers 4.44.2、TensorFlow CPU 2.16.2、tf-keras 2.16.0、ONNX 1.17、ORT 1.20.1、NumPy 1.26.4。GPU服务另使用Triton与TF Serving镜像；不要在开发容器中混装TensorRT来构建另一个版本的engine。

## TensorRT构建与Triton服务

基础服务镜像提供TensorRT 10.13.2.6的本地库和trtexec，但没有Python构建绑定。[Dockerfile.trt](Dockerfile.trt)继承相同服务镜像，只安装匹配的shim和bindings，使用`--no-deps`保留原生SDK库。首次直接在基础镜像运行构建脚本会报`ModuleNotFoundError: tensorrt`，这属于构建依赖缺失，不是模型转换失败。

```bash
docker pull nvcr.io/nvidia/tritonserver:25.08-py3
docker build -f assets/part07/Dockerfile.trt -t ch36-trt-build:local .
docker run --rm --gpus all --shm-size=1g \
  -v "$PWD":/workspace -w /workspace \
  ch36-trt-build:local \
  python3 script/part07/build_trt.py
docker run --rm --gpus all --shm-size=1g \
  -v "$PWD":/workspace -w /workspace \
  ch36-trt-build:local \
  python3 script/part07/build_trt.py --fp16
docker run -d --name ch36-triton --gpus all --shm-size=1g \
  -p 127.0.0.1:18500:8000 -p 127.0.0.1:18502:8002 -p 127.0.0.1:18504:8001 \
  -v "$PWD/outputs/part07/build/triton_models":/models:ro \
  nvcr.io/nvidia/tritonserver:25.08-py3 \
  tritonserver --model-repository=/models --disable-auto-complete-config
curl --fail http://127.0.0.1:18500/v2/models/bge_fp16/ready
```

本章用`--disable-auto-complete-config`关闭后端自动补全，确保缺少`dynamic_batching`配置时得到真正的非合批基线。只看磁盘上的配置文件不够，还应检查`/v2/models/bge_fp16/config`返回的生效配置。探索时可在`config.pbtxt`中添加以下配置，重启本章服务并重新测量；不要覆盖基线报告。

```text
dynamic_batching {
  preferred_batch_size: [ 4, 8 ]
  max_queue_delay_microseconds: 1000
}
```

请求需要兼容的sequence长度；本配置不会自动把不同长度补齐。实例数与最大batch受显存限制。只有在实际压测与服务器统计表明发生合批后，才能把变化解释为动态批处理收益。

## TensorFlow Serving

```bash
docker pull tensorflow/serving:2.15.1-gpu
docker run -d --name ch36-tf --gpus all \
  -p 127.0.0.1:18501:8501 -p 127.0.0.1:18505:8500 \
  -v "$PWD/outputs/part07/build/tf_models/bge":/models/bge:ro \
  -e MODEL_NAME=bge tensorflow/serving:2.15.1-gpu --per_process_gpu_memory_fraction=0.20
curl --fail http://127.0.0.1:18501/v1/models/bge
docker exec ch36-dev python3 script/part07/check_services.py
docker exec ch36-dev python3 script/part07/retrieve_course.py \
  --route bge_fp16 --query '生成时为什么要使用KV缓存？'
```

SavedModel生产者与消费者版本不同不应默认兼容。脚本必须完成重载与实际HTTP请求核验后才算本机验证通过；如果读者环境出现缺失算子，应优先对齐TF Serving与导出端版本。服务的GPU显存配置需避免与其他模型争用，不应默认让TensorFlow占满整张卡。

## 核验与测量范围

`check_services.py`对固定输入执行PyTorch参考对照、四组动态形状检查、padding不变性检查、六条手写检索探针，以及每组5次预热、30次串行HTTP计时。计时不包含分词，包含JSON与HTTP往返和结果解析；不是纯GPU延迟，也不是并发容量测试。手写六问不代表公开基准成绩。

日志和JSON保存在`outputs/part07/`；大生成物在其`build/`子目录。复现完成后，只停止自己启动的容器：

```bash
docker stop ch36-triton ch36-tf ch36-dev
```

容器名存在时先检查是否属于本章旧实验，不删除不认识的容器。课程文件中不保存下载令牌，不对外开放本机测试端口。


## 原始文本接口

可选的[本地网关](../../script/part07/gateway.py)统一两种后端的原始文本接口。默认按32、128、512 token分桶，保留原始顺序；用--padding-policy fixed512回到旧的统一512策略。两者最多截断到512，不更改有效token。

```bash
docker exec ch36-dev python3 script/part07/gateway.py --route bge_fp16
# 另开终端
curl --fail http://127.0.0.1:18503/embed -H "Content-Type: application/json" \
  -d '{"texts":["如何理解KV缓存？"],"kind":"query"}'
```

网关只监听本机，接收1～32条非空文本，限制请求体1MB。`kind=query`添加查询指令，`kind=passage`不添加。后端故障返回502，不生成替代向量。

并发实验使用[batching_experiment.py](../../script/part07/batching_experiment.py)。修改动态批处理配置前后分别使用`--label baseline`与`--label dynamic`运行，记录64次请求、并发8、长度128与服务器执行计数。


## GPU执行基线

[benchmark_torch.py](../../script/part07/benchmark_torch.py)需要GPU版PyTorch；CPU版开发Dockerfile不能执行此项。实际实验使用已有CUDA版训练镜像的独立容器，按CUDA事件记录FP32与FP16样本。HTTP服务计时与CUDA事件计时分开报告。


## 两种gRPC客户端

TF Serving的[客户端](../../script/part07/check_tf_grpc.py)使用开发环境中的TensorFlow与`tensorflow-serving-api==2.15.1`；后者只安装接口定义，使用`--no-deps`避免重复安装另一份TensorFlow。

```bash
docker exec ch36-dev python3 script/part07/check_tf_grpc.py
```

Triton 2.60客户端要求protobuf 5，而本章TensorFlow开发环境需要protobuf 4，因此放入单独的venv，不能直接升级开发环境的全局protobuf：

```bash
docker exec ch36-dev python3 -m venv --system-site-packages /opt/ch36-grpc
docker exec ch36-dev /opt/ch36-grpc/bin/pip install 'tritonclient[grpc]==2.60.0'
docker exec ch36-dev /opt/ch36-grpc/bin/python script/part07/check_grpc.py
```

HTTP客户端是主线，gRPC客户端补充核验同一输出。TF gRPC采样预构造请求并复用通道；HTTP采样每次编码JSON并创建请求连接，不能把两组耗时差都归因于模型计算或传输协议。实际TF容器未发布宿主机gRPC端口时，可用`--url <容器IP>:8500`在Docker宿主网络内调用；上面的新启动命令同时发布了本机18505端口。

## 优化实验复现

正文新增了FP16、长度分桶、动态合批三条逐步优化路线。分桶不是仅供阅读的伪代码，网关默认执行padding.py的分组与行序恢复。

```bash
docker exec ch36-dev python3 script/part07/test_padding.py
docker exec ch36-dev python3 script/part07/optimize_padding.py
docker exec ch36-dev python3 script/part07/verify_gateway.py --route bge_fp16
```

对照脚本使用同一批token、同一个FP16 engine，策略交替顺序各测30轮；计时不含分词与计划构建。完整报告见[分桶优化报告](../../outputs/part07/padding-optimization.json)，其中包含实际形状、原始行号、原始耗时和相同输入的精度核验。短文本集合保留六问检索Top-1检查。
