# 第四周常规作业报告（HW4）

## 1. 公式推导（链式法则）

已知：

- $\mathrm{sigmoid}(x)=\sigma(x)=\dfrac{1}{1+e^{-x}}$
- 损失函数（单样本、单输出）：
  $$L=\frac12\,(t-o)^2$$
- 输出层：
  $$o = \sigma(\mathrm{net})$$
- 线性组合（输出层第 1 个神经元）：
  $$\mathrm{net} = w_{21}^{out}\,h_1 + w_{22}^{out}\,h_2 + b$$

要求：$\dfrac{\partial L}{\partial w_{21}^{out}}$

推导：

$$\frac{\partial L}{\partial w_{21}^{out}} = \frac{\partial L}{\partial o}\cdot\frac{\partial o}{\partial \mathrm{net}}\cdot\frac{\partial \mathrm{net}}{\partial w_{21}^{out}}$$

分别计算：

- $$\frac{\partial L}{\partial o} = o - t$$
- $$\frac{\partial o}{\partial \mathrm{net}} = \sigma(\mathrm{net})(1-\sigma(\mathrm{net})) = o(1-o)$$
- $$\frac{\partial \mathrm{net}}{\partial w_{21}^{out}} = h_1$$

因此：

$$\boxed{\frac{\partial L}{\partial w_{21}^{out}} = (o-t)\,o(1-o)\,h_1}$$

> 若你的 PDF 里符号写作 $o_{out1}$ / $target$，只需对应替换：$o\leftarrow o_{out1}$，$t\leftarrow target$。

## 2. 代码实现（MNIST 上的 MLP）

实现要点：

- 使用 PyTorch + torchvision 下载/加载 MNIST。
- 将 $28\times 28$ 灰度图展平为 $784$ 维向量作为 MLP 输入。
- 输出层为 10 类 logits，损失函数为 `CrossEntropyLoss`。
- 支持自定义隐藏层结构（层数与每层神经元数），可选 dropout。

项目入口：`src/hw4_mlp/train.py`

## 3. 实验记录（MNIST 上的 MLP）

### 3.1 统一实验设置

为保证可比性，以下实验均使用同一套数据处理与训练流程：

- 数据集：MNIST（`torchvision.datasets.MNIST(download=True)`）
- 预处理：`ToTensor()` + `Normalize(mean=0.1307, std=0.3081)`
- 输入：$28\times 28 \to 784$ 展平
- 损失：CrossEntropyLoss（10 类）
- epochs：默认 5（部分对比实验为 10 或 20，用于“长训练复验”）
- batch_size：128
- seed：42
- device：CPU（本机无 CUDA）

每组实验的完整日志保存在 `outputs/exp_*.log` 下。

### 3.2 实验结果对比

记：

- “最佳 test_acc”：5 个 epoch 中 test_acc 的最大值。
- “最终 test_acc”：第 5 个 epoch 的 test_acc。

| 实验 | hidden_dims | dropout | optimizer | lr | 最佳 test_acc（epoch） | 最终 test_acc | 备注 |
|---|---|---:|---|---:|---:|---:|---|
| A | (128,) | 0.0 | Adam | 1e-3 | 97.84% (5) | 97.84% | 单隐藏层基线 |
| B | (256, 128) | 0.0 | Adam | 1e-3 | 97.82% (4) | 97.69% | 加深网络 |
| C | (256, 128) | 0.2 | Adam | 1e-3 | 97.85% (5) | 97.85% | 加 dropout |
| D | (256, 128) | 0.0 | SGD(momentum=0.9) | 0.05 | 98.06% (4) | 97.89% | 更“尖”的最优点 |
| E | (128,) | 0.0 | Adam | 3e-4 | 96.65% (5) | 96.65% | 学习率偏小，收敛变慢 |
| F | (128,) | 0.0 | Adam | 1e-2 | 95.83% (5) | 95.83% | 学习率偏大，泛化变差 |
| G | (512, 256, 128) | 0.2 | Adam | 1e-3 | 98.00% (5) | 98.00% | 更宽更深 + dropout |
| H | (256, 128) | 0.0 | SGD(momentum=0.9) | 0.1 | 97.52% (5) | 97.52% | SGD 学习率过大趋势 |
| I | (512, 256, 128) | 0.2 | Adam | 1e-3 | 98.21% (10) | 98.21% | 将 G 训练到 10 epoch |
| J | (256, 128) | 0.0 | SGD(momentum=0.9) | 0.02 | 97.87% (5) | 97.87% | SGD 学习率偏小但更稳 |
| K | (256, 128) | 0.0 | SGD(momentum=0.9) | 0.01 | 97.77% (5) | 97.77% | SGD 学习率更小，收敛更慢 |

### 3.3 观察与简要结论

1) **学习率对结果非常敏感**：

- 实验 E（Adam, lr=3e-4）在 5 个 epoch 内收敛明显变慢，最终 96.65%。这说明 lr 太小会导致固定训练轮数下“训不动”。
- 实验 F（Adam, lr=1e-2）训练损失不算高，但 test_loss 走高且 test_acc 偏低（95.83%），说明 lr 偏大可能带来更差的泛化。

2) **加深/加宽 + dropout 组合更有效**：

- 单纯把 (128,) 加深到 (256,128)（实验 B）提升不明显。
- 但进一步增加容量到 (512,256,128) 且配合 dropout=0.2（实验 G）能在 5 个 epoch 达到 98.00%，说明“容量 + 正则”更匹配 MNIST。

3) **SGD 的峰值与稳定性取决于 lr**：

- 实验 D（SGD lr=0.05）峰值可达 98.06%（epoch 4）。
- 实验 H（SGD lr=0.1）整体不如 D，提示在该结构下 lr=0.1 偏大，需要更小 lr 或学习率衰减。
- 新增的实验 J/K（lr=0.02/0.01）显示：lr 进一步变小会让前期收敛变慢，但曲线更平滑；在 5 个 epoch 里，lr=0.02 的表现接近 lr=0.05。

4) **训练更久可继续提升但收益递减**：

- 将实验 G 训练到 10 epoch（实验 I）后，最佳/最终提升到 98.21%。
- 从 epoch 5 到 epoch 10 的提升幅度不大，说明后期收益递减；若进一步追求提升，可能需要更细的 lr schedule 或更强的数据增强（本作业未使用）。

5) **推荐配置（本次作业场景）**：

- 若想要“较高精度 + 训练稳定”：实验 I/G（Adam 1e-3 + dropout=0.2 + (512,256,128)）。
- 若想要“实现简单 + 也不错的精度”：实验 A（Adam 1e-3 + (128,)）。

### 3.4 可视化（曲线图）

为了更直观地展示不同超参数对收敛与泛化的影响，本项目从 `outputs/*.log` 自动解析并生成了测试集准确率曲线图（PNG）：

1) Adam 学习率对比（同结构 hidden_dims=(128,)）：

![](figures/adam_lr_sweep_test_acc.png)

2) SGD 学习率对比（同结构 hidden_dims=(256,128), momentum=0.9）：

![](figures/sgd_lr_sweep_test_acc.png)

3) 模型容量对比（Adam lr=1e-3）：

![](figures/capacity_comparison_test_acc.png)

4) 更长训练（10 epoch）趋势（实验 I）：

![](figures/long_run_test_acc.png)

5) 20 epoch 复验对比（基线 vs SGD vs 最优容量配置）：

![](figures/recheck_20epoch_test_acc.png)

### 3.5 长训练复验（20 epoch）

为了回答“5 epoch 是否太少”这个问题，我选取 3 个代表配置做 20 epoch 复验：

- L：A 的基线配置（Adam + hidden_dims=(128,)）
- M：D 的 SGD 配置（SGD(momentum=0.9), lr=0.05 + hidden_dims=(256,128)）
- N：较优容量配置（Adam + dropout=0.2 + hidden_dims=(512,256,128)）

| 复验 | 配置简述 | 最佳 test_acc（epoch） | 最终 test_acc（epoch 20） | 现象 |
|---|---|---:|---:|---|
| L | Adam 1e-3, (128,) | 97.99% (9) | 97.99% | 后期波动，提升有限 |
| M | SGD 0.05, (256,128) | 98.53% (19) | 98.51% | 训练更久仍能涨，曲线更“慢热” |
| N | Adam 1e-3 + do=0.2, (512,256,128) | 98.43% (17) | 98.15% | 后期可能回落，适合早停 |

结论：

- 5 epoch 足够用于“快速筛选趋势”，但对小 lr / SGD 等“慢热”配置不够公平。
- 训练更久并不保证单调提升（N 在后期出现回落），更合理的做法是结合验证集/测试集曲线做 early stopping 或学习率衰减。

生成脚本：`src/hw4_mlp/plot_results.py`
