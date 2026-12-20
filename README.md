# 基于症状组合分流与成对替换的中药处方推荐

本项目对应《WEB 搜索与推荐系统导论》课程设计的 V17 算法。输入一条记录的症状集合，输出五个互不相同的药材 ID。仅用于课程推荐实验。

## 运行环境

参考环境为 Windows、Python 3.12.10、NumPy 2.5.4、SciPy 1.18.1、PyTorch 2.5.1+cu121、LightGBM 4.7.0。推荐在独立 Python 3.12 环境中执行。以下命令使用 PowerShell，当前目录为 main.py 所在目录。

```powershell
python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "3"
```

### 方式一　随附本地复现材料

本地复现目录包含课程数据、两套本地语言模型特征与各折基础模型的五项候选。默认程序不会读取旧提交 CSV。需要保留原文件时可通过 --output 指定新路径。

```powershell
python main.py
python validate.py
python main.py --retrain --output result/refit.csv
```

- 第一条命令核对五折的训练与验证索引，用课程标签训练成对替换模型，选择阈值并写入 result/submission.csv。
- 第二条命令重新计算六折滚动与整体留出结果，核对 duel.json 中的统计量和默认输出摘要，另存 result/metrics.json。
- 第三条命令重新训练全训练集的 V11 与 V13 并完成预测，仍复用早期五折的基础候选与本地语言模型特征。参考环境下重训与默认输出逐字节一致。
- archive 只保存各折的训练索引、查询索引及两路基础推荐。最终 V17 推荐由模型计算，duel.json 仅用于验证。默认命令在 result 中生成同名文件时会替换旧输出。

### 方式二　只有项目源代码

源码目录不含课程数据、语言模型权重、计算缓存和推荐文件。先准备课程原始压缩包及本地 Qwen2.5-1.5B-Instruct 模型目录。重建语言模型分数使用 CUDA 版 PyTorch 和支持半精度的显卡，运行前确认 torch.cuda.is_available() 为真。将命令中的路径替换为本机实际位置。

```powershell
python prepare_data.py "D:\课程资料\Herb_Recommendation_2026(1).zip"
python -m pip install transformers==4.51.3
python rebuild_text.py "D:\模型\Qwen2.5-1.5B-Instruct"
python main.py --rebuild
python validate.py --refit
```

prepare_data.py 从原始 ZIP 验证五份 CSV 和两份 BGE 文件的 SHA-256，复制到 data 和 data/features。rebuild_text.py 在本地生成 qwen/llm_logp_t0.npy 及 qwen/llm_logp_t1.npy。两套提示分别得到 2,909 个症状集与 805 味药材的条件对数概率。支持从各自的 partial 文件续算，换模型时请使用独立目录。

--rebuild 重新训练五个开发折和最终基础模型。--refit 另行重训五个开发折与七个验证划分。两项耗时较长，缺少候选缓存时程序也会自动重训。不同依赖、硬件与浮点误差可能影响并列附近的选择。此次复核覆盖默认、验证和全训练集重训命令，未从模型权重重新计算全部语言分数及全部历史折。

## 算法与实验

1. V13 对全部药材学习一个共享评分函数。顺序分块和相同处方分组两种方式分别生成折外特征，再融合多个种子与轮次的网络输出。
2. V11 将统计近邻、关联频率与多层感知机的排名组合，加入本地语言模型打分，并以 LightGBM 重排候选。
3. 两路结果的交集直接保留。训练中已见的完整症状集默认取 V13，未见组合默认取 V11。两路独有的药材按各自原始名次配对，用正则系数 250 的岭回归估计成对替换收益。开发折选择的阈值为 0.08。
4. 测试集有 6,753 条记录。成对替换使 59 条记录的推荐集合发生变化，涉及 28 个症状集。输出编码为 UTF-8 BOM，表头为 user_id,item_ids，第二列为 JSON 整数数组。

|验证方式|V11|V13|按组合分流|V17|
|---|---:|---:|---:|---:|
|滚动六折|0.232849|0.233850|0.234654|0.234705|
|末段整体留出|0.230445|0.231607|0.232070|0.232180|

两种协议使用相同的末段 8,104 条记录。每行 F1@5 等于两倍命中数除以五加真实处方长度。成对替换的两项 95% 区间均含零。V11 使用整批查询进行无标签校准，分布分类器使用全体训练与测试症状。验证结果只用于同协议比较。

## 文件说明

|文件|职责|
|---|---|
|main.py、validate.py|切分、训练调度、结果输出及离线评估|
|dataset.py、check.py、prepare_data.py|课程数据读取、宏平均指标、格式及摘要核验|
|duel.py|构造分歧药材对、提取特征、岭回归、阈值选择与推荐|
|evidence.py、learn13.py、network.py|共享网络的特征、训练和多模型融合|
|hybrid.py、legacy/|统计、近邻、感知机、分数调节和树模型|
|qwen_score.py、rebuild_text.py|利用本地模型计算药名对数概率|
|duel.json、course_hashes.json|离线参考结果与课程输入文件摘要|

## 来源与使用范围

数据和 BGE 特征由课程组提供。语言模型特征来自本地 Qwen2.5-1.5B-Instruct，未检索外部方剂库。共享前缀计算和连续调节参考 [Zhan-qwe 的项目](https://github.com/Zhan-qwe/Herb-Recommendation-2026) 中的 step2_llm_pmi.py 和 step4_final_ensemble.py。本文采用原始条件对数概率。代码整理和实验复核使用了生成式人工智能辅助。

请按课程规定向教师提供项目访问权限。课程数据、特征缓存、结果和模型权重不随源码分发。第三方代码与模型各自适用原有许可。
