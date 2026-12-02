# 第七部分：扩展应用与探索

这一部分按完整工程专题组织。每章围绕一个可复现的应用展开，连接模型原理、部署、优化与交付；不同专题不要求依次学习。后续应用从第37章继续增加，不把同一个部署专题拆成多个独立章节。

| 章 | 专题 | 产出 |
|---|---|---|
| [36 Embedding模型的服务化部署与推理优化](36-Embedding模型的服务化部署与推理优化.md) | 同一个BGE模型经过TensorRT/Triton与TensorFlow Serving两条路线部署 | 转换核验、服务调用、课程检索与原始实验记录 |

前置知识：第10章的PyTorch，第13章的Transformer，第18章的HTTP，以及第33章的性能测量。第六部分的Triton是GPU算子语言，本部分的Triton Inference Server是模型推理服务器。

源码位于[script/part07](../script/part07/common.py)，环境和运行入口见[部署附件](../assets/part07/README.md)。权重、ONNX、SavedModel与engine属于本机生成物，不放入网站附件。PDF中原有的学习附录、练习与附件顺延为第八部分，源文件路径保持不变，已有链接仍然有效。
