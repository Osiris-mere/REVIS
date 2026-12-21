# REVIS 在 Qwen2.5-VL-3B 上的复现与自适应干预

[下载 PDF](REVIS.pdf) · [下载 Word](REVIS.docx) · [校准及评估明细](medium.csv)
多模态学习课程项目。研究在回答物体存在性问题时，能否用正交化视觉方向修正语言先验，并只对高风险位置加强干预。已完成 NF4 量化模型的 POPE 子集评估。自适应门控使召回率从 78% 升至 82%，误报由 13 增至 19。详见[中文报告](REPORT.md)、[指标明细](medium.csv)及[先导实验](PILOT.md)。用 python verify_medium.py 结果包路径 可重新核验并生成 medium.csv。

## 来源与改动

基于 antgroup 的 [REVIS: Sparse Latent Steering to Mitigate Object Hallucination in Large Vision-Language Models](https://github.com/antgroup/Revis/tree/75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc)，保留原仓库贡献者 jinlin.wjl、谨林署名及 [Apache-2.0 原文](LICENSE.txt)。reference/ 包含原 README 和未经修改的 steering_utils/llm_layers.py。data/ 为上游两份原始标注。图片、模型和外部数据遵循各自许可。

课程实现 revis.py 继承原视觉钩子，改写 vector_calculator.py 的视觉路径，增加连续增益和 3B 输入处理。experiment.py 实现独立的校准、评估及消融流程。未移植其他模型、CHAIR 或语言干预支路。

## 环境与快速验证

使用 Python 3.12。按机器选择 PyTorch 2.6 对应的 CUDA 或 CPU wheel。下列第一条 pip 命令用于 CPU，GPU 可改为 cu124 索引并确认驱动兼容。请在项目根目录运行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
python smoke.py
```

单测离线运行。smoke.py 只下载 Qwen 的配置和处理器，用随机小模型跑通全流程，亦可传本地处理器目录。正式运行会加载预训练权重，优先用单张 CUDA 卡和 BF16，缺少 BF16 支持时用 FP16，CPU 用 FP32。上游 3584 维向量不能用于 2048 维的 3B。

## 数据与正式运行

使用 [POPE](https://github.com/RUCAIBox/POPE) 的 output/coco 下三份逐行 JSON。每行含 image、text、label 和 question_id。设置 COCO 指向 [COCO 2014](https://cocodataset.org/) 的 train2014、val2014 两个目录的父目录。可用 --download 从官方服务器按需补齐图片，下载中断后重跑即可。不要把下载目录放入版本控制。

```bash
export POPE="$PWD/../POPE"
export COCO="$PWD/../coco"
git clone https://github.com/RUCAIBox/POPE "$POPE"
git -C "$POPE" checkout 08d957b917e5a378a2f99d35b6293c536a66298b
python audit.py "$POPE/output/coco"
./run.sh --download --prepare-only
OUT=runs/full ./run.sh
```

小规模试跑可执行以下命令。--limit 取每份文件前 N 题，只用于调试。--model 支持本地完整权重目录。每次运行使用新 OUT，避免覆盖已有证据。

```bash
OUT=runs/pilot ./run.sh --download --samples 8 --cal 12 --limit 6 --layers 12 24 --taus 0 0.2
python experiment.py --help
```

默认随机种子 42，提取 100 条，校准 120 题。逐层搜索 12、18、24、30 层与阈值 −0.05、0、0.05、0.2 的组合。层号从零开始，对应 hidden_states[i+1]，排除最后经归一化的输出。每个问题单独执行前向计算，全量测试含 72000 次前向，建议先试跑。若出现缺图、退化方向或无效标签，程序会停止。

| 文件 | 用途 |
|---|---|
| config.json、vectors.pt | 参数、提取图片 ID、各层原始与正交方向 |
| cal_*.jsonl、selection.json | 校准预测、各组合分数和选定配置 |
| 分组名_方法名.jsonl | 原始问题、标签、预测和 Yes 减 No 的 logit 差 |
| metrics.json | 每组各方法的混淆矩阵、准确率、精确率、召回率、F1、肯定比例及干预位置比例 |

## 复核数值实验

```bash
git clone https://github.com/antgroup/Revis ../revis-source
git -C ../revis-source checkout 75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc
python probe.py ../revis-source/vector/qwen2.5vl_none_image.pt
```

probe.py 使用官方向量和人工控制的余弦相似度检查干预强度。报告中与问答性能分开记录。

## Windows / RTX 4060 低显存实验

在装好 requirements.txt 和 CUDA 版 PyTorch 的虚拟环境中执行以下命令。

```powershell
python -m pip install accelerate==1.6.0 bitsandbytes==0.46.1
python -X utf8 gpu.py pilot
```

启动器下载固定版本 POPE 标注及所需图片，缓存到 runs/cache。pilot 使用 8 条向量样本、12 题校准、每组前 6 题测试。medium 每组前 300 题，full 使用全部问题。可加 --prepare-only 仅准备数据。每次生成独立时间戳目录，成功后将 JSON 和 JSONL 打包到 runs 下。模型从 Hugging Face 下载，首次需完整原始权重的磁盘空间。

此路径使用 NF4 双重量化，保留视觉编码器和输出头精度，所有对照组使用一致的加载方式。量化会影响结果，请单独报告。CPU 测试不验证显存峰值或 CUDA 内核。
