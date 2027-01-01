<p align="center">
  <a href="./README.md">English</a> |
  <a href="./README.ko.md">한국어</a> |
  <a href="./README.ja.md">日本語</a> |
  <strong>简体中文</strong> |
  <a href="./README.es.md">Español</a> |
  <a href="./README.de.md">Deutsch</a> |
  <a href="./README.fr.md">Français</a>
</p>

# TorchClinic

[打开 ResNet-18 CPU 报告](https://homesweetlove.github.io/torchclinic.html) · [示例源码](examples/quickstart.py)

TorchClinic 对 PyTorch 模型进行基于测量的诊断。

它会告诉你时间和内存花在**哪里**、**为什么**、这一判断有多可靠，以及
**下一步可以尝试什么**。每条发现都会标明证据等级；证据不足的内容会标为
*needs verification*。

> **[v0.1.0 · 首个公开发布](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0)**。此前以 *ModelDoctor* 为名开发。三轮
> 实验（EXP-000 至 EXP-017）在一台 NVIDIA GB10
> （统一内存）上运行；第 2、3 轮在冻结代码后预先注册。全部
> 结果，包括**未**得到支持的假设，见
> [docs/technical_report.md](docs/technical_report.md)。简要如下：
>
> * 在八种真实架构（ResNet-50、ConvNeXt-T、MobileNetV3、EfficientNet、
>   Swin-T、ViT-B/16、Transformer、UNet）上，瓶颈检测器找出了占用运行时间
>   ≥ 10 % 的注入问题中的 90 %，197 个无害问题一个也没有误报，并且对每个检出项
>   的类型判断全部正确。按 FLOPs 或参数量排序则
>   一个也找不到。
> * 瓶颈类型（compute / memory / copy / transfer / overhead）在物理上
>   不含糊的合成瓶颈中，99 % 判断正确。
> * 以工具自身实测试验为依据的建议，在 148/150 例中有效。仅靠规则给出的
>   建议在 activation checkpointing 和数据搬运上可靠，但
>   gradient-clipping 规则触发过于频繁。
> * 已知弱点：固定的 10 % 阈值会在小型网络中过度标记块；
>   挂上 hook 会关闭 PyTorch 的融合 Transformer 路径，因此该路径不会被分析；
>   activation hook 的开销为 1.9–6.4x。其他硬件上的结果尚未验证。

![EXP-011 中比较的瓶颈检测方法](results/figures/exp011_mmbd_vs_baselines.png)

[实验方案与局限](docs/technical_report.md) · [全部图](results/figures/)

## 测量内容

| 方面 | 你会得到什么 |
|---|---|
| 结构 | 各模块的参数（自身/总计、可训练、共享）、FLOPs 与 MACs（算子普查，`2 FLOPs = 1 MAC`）、执行顺序、数据流边、重复块，以及明确列出的不支持算子 |
| 时间 | 各模块的 forward（可选 backward）时间，**exclusive 与 inclusive**，多次迭代上的 P50/P95/P99/CV。使用每次迭代同步一次的 CUDA 事件，并同时记录 host（调度）时间 |
| 内存 | 参数、梯度、优化器状态、保存的激活、推理与训练峰值、跨迭代增长、批次大小缩放。会检测并标注统一内存设备（例如 GB10）。每个值标记为 *measured*、*estimated* 或 *unavailable* |
| 利用率 | 通过多批次统计判定死亡、恒定和冗余的神经元/通道。在经设计效应校正的有效样本量上使用 rule of three；数据过少或相关时返回 *insufficient evidence* |
| 训练稳定性 | 梯度爆炸/消失、NaN/Inf、异常更新比、损失尖峰、停滞。固定阈值 **以及** 自适应 robust baseline |
| 诊断 | 带自助法置信区间的瓶颈位置，以及相对于*实测*设备峰值的瓶颈类型（compute / memory / copy / transfer / overhead） |
| 建议 | 问题、原因、证据、措施、预期效果、风险、证据等级和验证标记。按帕累托前沿排序，不使用加权分数。what-if 试验（AMP、channels_last、batch×2）在深拷贝上运行 |
| 报告 | JSON、CSV，以及一份自包含的 HTML 文件（内联 SVG，无需网络访问） |

四种分析算法见
[docs/algorithms.md](docs/algorithms.md)：

* Multi-Metric Bottleneck Detection (MMBD)
* Compute Efficiency Analysis (CEA)
* Diagnostic Confidence Estimation (DCE)
* Optimization Priority Ranking (OPR)

## 安装

```bash
git clone https://github.com/homesweetlove/torchclinic.git && cd torchclinic   # clone first
python -m pip install -e ".[examples]"  # includes torchvision for the ResNet-18 example and CLI
pip install -e ".[monitor]"      # + psutil / NVML resource sampling
pip install -e ".[dev]"          # + tests, lint, build
```

要求：Python ≥ 3.10 和 PyTorch ≥ 2.2。CUDA 为可选；在 CPU 上
使用 host 计时器。

对于不使用 torchvision 的模型，最小安装为 `python -m pip install -e .`。

### 在 GPU 主机上验证 CUDA

在已安装开发依赖和启用 CUDA 的 PyTorch 后，从仓库根目录运行以下命令。它会检查端到端诊断、LSTM backward 阶段和设备间传输。当 CUDA 不可用时，该命令会报告错误。

```sh
python -m pytest -q -m cuda --require-cuda
```

## 快速开始

运行 CPU 示例，并在浏览器中打开 `reports/resnet18/report.html`。[CI](https://github.com/homesweetlove/torchclinic/actions/workflows/ci.yml) 中的 `resnet18-cpu-example` 产物包含相同的报告格式。此示例使用随机权重和输入。耗时取决于主机。

```bash
python examples/quickstart.py --device cpu --out reports/resnet18
```

### Python API

```python
import torch, torchvision
from torchclinic import Doctor, AnalysisConfig

model = torchvision.models.resnet18()
x = torch.randn(8, 3, 224, 224)

doctor = Doctor(model, AnalysisConfig(mode="standard", iterations=50))
result = doctor.analyze(x, extra_batches=[torch.randn(8, 3, 224, 224) for _ in range(8)])

result.summary()            # console summary
result.recommendations()    # prioritised, evidence-annotated
result.export_all("report") # report.json / report.csv / report.html
```

`analyze` 会让模型保持分析前的原样：权重、train/eval 模式、
`requires_grad`、`.grad` 和 hook 都会恢复。每个分析阶段相互
隔离，因此若某一阶段失败，会记录在 `result["errors"]` 中，其余
报告仍会生成。

训练监控：

```python
with doctor.monitor_training(loss):
    loss.backward()
    optimizer.step()
...
doctor.training_report().recommendations()
```

数据集：

```python
result = doctor.analyze_dataset(dataloader, max_batches=50)
```

## CLI

```bash
torchclinic analyze --model torchvision:resnet18 --input-shape 8,3,224,224 --out reports/r18
torchclinic analyze --model mypkg.models:build --weights w.pt --input-shape 4,128 --input-dtype long --mode detailed
torchclinic env
```

`--weights` 通过 `torch.load(..., weights_only=True)` 加载。

## 测量说明与限制

* 模块时间来自 forward hook。模块边界之外完成的工作计入父模块的 *exclusive* 时间。自定义 CUDA 扩展和已编译图对 FLOP 普查不透明，会列在 `unsupported_ops` 下。
* hook 开销会被测量并报告（`result["hook_overhead"]`）；见 EXP-008。
* 挂上 forward hook 会在 eval 模式下关闭 `nn.TransformerEncoderLayer` 的 PyTorch 融合快速路径，因此对这些模型，被分析的是未融合路径。
* 训练监视器给出的梯度爆炸建议保守到会过度触发（EXP-017）；请将其视为提示，并用一次短试验确认。
* 在统一内存设备上，“GPU memory”与 host 内存共享同一池。TorchClinic 报告分配器统计并标注内存模型，不声称存在单独的专用内存预算。
* 证据等级**不是概率**。它们概括的是发现在重抽样下的稳定性（DCE）。
* 仅凭利用率低，绝不会报告为“不必要”。剪枝建议带有风险和 *needs verification* 标记。

## 复现实验

见 [REPRODUCIBILITY.md](REPRODUCIBILITY.md) 和 [EXPERIMENTS.md](EXPERIMENTS.md)。
所有主要实验都在 GNU Screen 会话 `pm`
（`scripts/start_screen.sh`）中运行。每次运行都会保存自己的代码快照、命令、
配置、环境、原始数据、资源轨迹和终端日志。

### 原始数据
全部实验（EXP-000 至 EXP-017，42 MB，CC BY 4.0）的原始测量值附在
[v0.1.0 发布](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0) 中，文件名为
`torchclinic-rawdata-20261215.tar.gz`。要从它们重建每一张表：
```bash
python -m pip install -e ".[experiments]"
tar xzf torchclinic-rawdata-20261215.tar.gz --strip-components=1
python -m experiments.analysis.make_results
python -m experiments.analysis.make_results_v2
python -m experiments.analysis.make_results_v3
```
原始文件中的机器路径和账户名已做脱敏；见压缩包内的 `DATA_README.md`。

## 相关工具

与 PyTorch Profiler、torchinfo、THOP、fvcore、DeepSpeed FLOPs profiler、ptflops、
Torch-Pruning、TensorBoard 和 Nsight 的比较，见 [docs/related_work.md](docs/related_work.md)。

## 许可证

MIT。见 [LICENSE](LICENSE)。
