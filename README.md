# HW4 - MLP on MNIST (PyTorch)

本项目对应 PDF 要求：在 MNIST 数据集上实现 MLP，并可调节层数/神经元数量进行探索。

## 1) 环境

建议使用本目录下的虚拟环境（已创建：`.venv/`）。

安装依赖：

```bash
/mnt/e/HW4/.venv/bin/python -m pip install -r requirements.txt
```

> 说明：`torch/torchvision` 在不同平台可能需要按 PyTorch 官网命令安装。

## 2) 训练与测试

在项目根目录运行（用 `PYTHONPATH=src` 让 Python 找到包）：

```bash
cd /mnt/e/HW4
PYTHONPATH=src /mnt/e/HW4/.venv/bin/python -m hw4_mlp.train --epochs 5 --batch-size 64
```

调参示例（两层隐藏层 + dropout）：

```bash
PYTHONPATH=src /mnt/e/HW4/.venv/bin/python -m hw4_mlp.train \
  --hidden-dims 256 128 \
  --dropout 0.2 \
  --epochs 10 \
  --lr 0.001 \
  --optimizer adam
```

可选保存模型：

```bash
PYTHONPATH=src /mnt/e/HW4/.venv/bin/python -m hw4_mlp.train --epochs 5 --save-path artifacts/mlp_mnist.pt
```

## 3) 项目结构

- `src/hw4_mlp/model.py`: MLP 模型（支持自定义隐藏层维度）
- `src/hw4_mlp/data.py`: MNIST 数据加载
- `src/hw4_mlp/train.py`: 训练/评估入口（命令行参数）
