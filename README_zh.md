# CGDL-IMVC

[English](README.md) | [中文](README_zh.md)

**Credibility-Guided Dual-Level Learning for Incomplete Multi-View Classification**

Wenxin Zhang, Qingbei Guo, Tianhong Zhang — University of Jinan

## 项目简介
可信度引导的双层学习框架，通过特征级可信度估计、样本级与视图级可靠先验、教师学生对齐及动态融合实现多视图分类。

![论文图2：整体架构](assets/architecture.png)

## 发布范围
当前仅整理已有的完整视图训练代码和包含余弦贪心匹配的模型。原训练文件引用了未提供的 `model_woSim.py`，本版改为导入实际提供的 `model.py`；历史实验是否使用完全相同的组合尚未确认。缺失视图生成、均值填补、消融及绘图脚本未提供，不声称完整复现论文。

## 安装与运行
建议单 GPU（论文使用 RTX 3090）。依赖版本未锁定为原实验环境。数据格式见 [数据说明](dataset/README.md)。
```bash
pip install -r requirements.txt
python train.py --dataset Scene15 --features-root ./dataset
python train.py --dataset Animal --features-root ./dataset
python train.py --dataset LandUse_21 --features-root ./dataset
python train.py --dataset Caltech101_20 --features-root ./dataset
```

原代码采用十次分层随机 80/20 划分、种子42、最终轮准确率均值及总体标准差。数据集预设覆盖部分命令行超参数。保留原始全数据 MinMax 缩放（划分前），不将其描述为仅训练集拟合。

## 论文结果
以下为论文 Table 1 原始准确率（%），并非本发布包重新运行的结果。

| Dataset | η=0 | η=0.1 | η=0.5 |
|---|---:|---:|---:|
| Scene15 | 84.06 ± 1.09 | 81.36 ± 1.15 | 67.18 ± 1.65 |
| Animal | 88.99 ± 0.53 | 84.92 ± 0.38 | 70.62 ± 0.74 |
| LandUse_21 | 82.00 ± 1.21 | 75.71 ± 2.27 | 57.24 ± 2.11 |
| Caltech101_20 | 96.11 ± 0.41 | 95.69 ± 0.63 | 89.79 ± 0.82 |

![论文图1：可信度分析](assets/credibility_analysis.png)

![论文图3：缺失率对比](assets/missing_rate_comparison.png)

![论文图4：消融](assets/ablation_study.png)

![论文图5：可信度筛选消融](assets/credibility_ablation.png)

详见 [实验对应说明](PAPER_EXPERIMENTS.md)。图片来自论文终稿，公开前需确认出版协议。许可证尚待作者确认。
