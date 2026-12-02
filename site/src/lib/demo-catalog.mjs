export const demos=[
  {chapter:3,type:'broadcast',id:'broadcast-playground',before:'3.8 ',title:'广播：谁和谁相加',description:'数组不用真的复制多份，也能沿长度为 1 的轴重复参与运算。选择形状后，单步查看输出格使用的两个输入。这里仅演示加法与最多二维的数组。'},
  {chapter:5,type:'matrix',id:'matrix-playground',before:'5.5 ',title:'矩阵怎样改变网格与向量',description:'改变 2×2 矩阵的四个数，观察整个平面网格和向量一起变化。列向量约定下，输出是 Av；浅色是原网格，绿色是变换后网格。'},
  {chapter:6,type:'probability',id:'probability-playground',before:'6.3 ',title:'理论概率与实际抽样频率',description:'把每次独立试验视为一次成功或失败。修改成功概率，再增加抽样次数。频率可能靠近，也可能暂时远离概率；大样本不会保证每一步都更接近。'},
  {chapter:9,type:'gradient',id:'gradient-playground',before:'9.5 ',title:'亲自走几步梯度下降',description:'这里单独使用可以手算的损失 L(w)=(w−1)²，梯度是 2(w−1)。调整学习率，观察每次参数更新和损失变化；它不是完整神经网络的训练结果。'},
  {chapter:11,type:'pool',id:'pool-playground',before:'11.0.4 ',title:'最大池化：留下谁，梯度回到谁',description:'固定 4×4 输入、2×2 窗口、步幅 2、不补边。先逐格做前向，再看四个输出各自收到的梯度如何返回原输入。并列最大值沿行优先选择第一个，与本章实现一致。'},
  {chapter:13,type:'attention',id:'attention-playground',before:'13.4 ',title:'从一个 Query 算出注意力输出',description:'用三个位置和二维向量，逐步计算 QKᵀ/√2、Softmax 和加权求和。Q、K、V 是人为设置的数值，不是训练模型提取的词向量；权重也不等于因果解释。'},
  {chapter:16,type:'cache',id:'cache-playground',before:'16.7 ',title:'KV Cache：哪些重算，哪些复用',description:'逐步观察一个因果解码器的 prefill 与 decode。用“每层投影得到多少个 token 的 K/V”作教学计数，不把计数当作 FLOPs、耗时或真实加速倍数。'},
  {chapter:26,type:'agent',id:'agent-playground',before:'26.7 ',title:'单步跟踪课程学习助手',description:'这是预先编排的确定性流程示意，不连接真实模型、检索服务或工具。选择课程问题或越界请求，查看 Rules、Skills、Knowledge 怎样参与，以及哪些步骤应停止。'},
  {chapter:30,type:'gpu',id:'reduction-playground',before:'30.3 ',title:'线程分工与逐级归约',description:'用 8 个数展示线程分工、4→2→1 的配对求和和各轮中间值。这是逻辑归约树，教学映射不是 warp shuffle 的实际指令布局，也不测量 GPU 性能。'}
];
