# 面向生成式人工智能时代虚假信息治理的轻量多模态图文不一致检测

本项目为本科毕业设计实验代码库，研究在冻结预训练视觉语言模型特征之上构建轻量双线性低秩打分器，在单阈值误伤率约束（95% 置信度分层保形风险控制）与成本预算下优化最坏组漏放率，并系统检验正则化、最坏组分布鲁棒优化、约束替代损失训练、留一造假策略泛化、条件边界、人工智能改写配文迁移与推理效率。

## 仓库内容说明

- `src/`：核心算法模块（低秩双线性打分器、连通分量零泄漏切分、分层保形风险控制校准、矩阵范数与最坏组分布鲁棒优化训练器、约束替代损失、配文聚类配对统计检验）
- `scripts/`：特征提取、全套基线、少样本提示对照、推理延迟显存基准、保形校准、正则对照、约束训练、双口径帕累托前沿绘图与四项拓展实验脚本
- `configs/`：全部实验配置文件（无硬编码超参）
- `tests/`：核心模块与边界条件的单元测试（共 38 项）
- `data/results/`：原创实验的汇总统计指标与可视化结果图（不含任何原始新闻图文或第三方标注）
- `data/splits/`：零泄漏连通分量校准切分布尔掩码

## 数据获取与版权声明

为严格遵守数据集许可协议与版权规范，**本仓库不包含也不二次分发以下任何受版权保护或第三方所有的数据与文献文件**：

1. **VisualNews 原始图片与新闻元数据**：请向官方渠道申请获取（VisualNews 官网），将元数据文件放置于本地 `data/visualnews_metadata/{train,val,test}.json`。
2. **NewsCLIPpings 配对标注与官方图像特征**：请从官方仓库（`https://github.com/g-luo/news_clippings`）获取，分别放置于本地 `data/newsclippings/merged_balanced/{train,val,test}.json` 与 `data/embeddings/clip_image_embeddings/clip_image_embeddings_{train,val,test}.pkl`。
3. **预训练视觉语言模型权重与文本特征缓存**：离线提取文本特征后存放在本地 `data/features/text/`，模型缓存存放在 `data/hf_cache/`。
4. **改写配文与中文外部验证集**：因包含原始新闻配文对照字段，仅在本地 `data/aigc_rewrite/` 保留，不随公开仓库分发；可通过 `scripts/run_aigc_rewrite_zh.py` 复现评估流程。
5. **参考文献原文与个人论文文档**：所有参考文献原文、个人开题报告、演示文稿、本地实验记录与规划文档及历史归档均已列入 `.gitignore`，不纳入版本库。

## 环境配置与单元测试

安装依赖：

```powershell
pip install -r requirements.txt
```

运行全部单元测试（共 38 项）：

```powershell
python -m unittest discover -s tests -t . -v
```

运行 95% 置信度保形风险控制蒙特卡洛验证：

```powershell
python scripts/verify_crc_calibration.py
```
