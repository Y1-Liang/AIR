# 选层、实现与计分依据

## 从论文和原仓库定位参数

本项目对应《Look Carefully》论文表 1–3 中 LLaVA-1.5-7B 的 AIR 行。原仓库相对路径以下均从 `MemVR/` 起算。主实验可通过[数据准备脚本](docs/DATA.md)独立运行。

|任务|可追溯的依据|本次如何验证|
|---|---|---|
|CHAIR|表 5 每隔 2 层扫描，26–32 对应历史 `playground/data/eval/chair/answers/llava-v1.5-7b/ours_26_31.jsonl`。历史文件重计得 18.4 / 5.6763|固定表 1 的 64 个新 token，比较 16、18、20、22、24、26、28、30 到 31，并测试网格、混合比例、阈值和末层注入。没有把 `AIR/scripts/chair.sh` 的 5–16、512 当作目标配置|
|POPE COCO|`AIR/scripts/pope.sh` 用 10–25，另有历史 `ours_st10_end21.jsonl`|两组都跑 9,000 题，使用 10–25|
|POPE A-OKVQA、GQA|各自 `playground/data/eval/pope/<dataset>/answers/llava-v1.5-7b/ours_20_31.jsonl` 的 6 个指标能按论文精度重计|各跑 9,000 题，按 20–31 重跑。与对应历史回答逐字相同的分别为 8,995、8,988 条|
|MME|`eval_scripts/llava/mme_ours.sh` 给出 22–31、0.11、0.75|比较 10–18 和 21、22、23、24、25 到 31|
|MMBench|`eval_scripts/llava/mmbench_ours.sh` 给出 24–31、0.16、0.85|比较 20–31、24–31 和两种提示阶段掩码|

历史答案只用于追溯文件名、核对计分和另行比对文本。`generate.py` 只编码系统模板、图像和问题正文，标签保留在输出行供计分核验。每个候选均用相同配置跑完该数据集，选择时计算各项与论文表格数值的平均绝对误差。CHAIR 用两项，POPE 每个数据集用三个分组的六项，MME 用 Hall、存在、计数、位置、颜色、认知，MMBench 用循环准确率。仅比较本轮已完成的候选，不拼接不同配置的逐题答案。该过程使用测试集目标分数，属于事后校准，无法据此声称找回了作者全部原始参数或验证了泛化增益。表中论文数值已四舍五入。

## 实现

- 使用 Hugging Face 版 LLaVA-1.5-7B，FP16，贪心解码，单束。视觉层取倒数第二层，去掉 CLS。35 个前缀 token 后接 576 个视觉 token。CHAIR、POPE 用 user 模板和中心裁剪，其他任务用 human 模板和方形补边。只合并等长输入，不填充文本。同一批次中相同图片及相同提示的贪心结果允许复用。
- 按 `AIR/air/utils.py` 切为 2×3 个局部视图并恢复到原尺寸。每个视图及全图保留与平均向量余弦最相近的 100 个 token。熵权温度均为 0.5，按最优传输相似度最高值选一块。`air12` 用 3×4 做对照。论文附录的 12 块及正文距离阈值描述与该代码路径有差异。
- 依照 `AIR/air/attn_adapter.py`，增强系数 1.15，抑制系数 0.95。文本查询在图像键上的偏置是 `ln(1.15) × sigmoid(6 × max(cos, 0))`，前缀键上加 `ln(0.95)`。`multair` 是原 `AttnAdapter.py` 注释中的乘法对照。
- 层号从 0 开始，门控和偏置使用严格开区间 `lo < i < hi`。例如参数 26、31 会检查 27–30，候选注入目标为 28–31。每个生成步用最后一个位置的归一化 Top-10 熵，在首次超过阈值时对下一层 MLP 混合。原 `AIR/air/memvr.py` 中 `range(31)` 未设置第 31 层混合比例。默认跳过该层的实际注入，`--include-last` 可打开。输出中的 `first_injection` 和 `triggers` 记录门控，包含命中但被跳过的末层。
- `legacy` 模拟旧版自定义注意力收到空掩码的情况，仅改动指定层对已知图像和提示的预填充，允许提示内双向注意。后续解码逐 token 进行，没有提前放入答案。其他层仍保持因果注意力。`causal` 始终保留因果约束。我们根据[旧版 LLaMA 的掩码处理](https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/models/llama/modeling_llama.py#L970-L976)、[SDPA 掩码分支](https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/modeling_attn_mask_utils.py#L248-L258)及原自定义层的条件判断提出这个解释。文本吻合度支持这一假设，作者运行环境仍未确认。
- CHAIR 使用固定 500 张 COCO val2014 的图像清单和对应实例、参考描述。提示为 `Please describe this image in detail.`。按原 `AIR/llava/eval/cal_chair.py` 的词表与 NLTK 流程计分，按出现幻觉的描述数和物体词数分别计算 CHAIRs 和 CHAIRi。额外 BLEU-1 至 4 仅供诊断，原脚本已移除 BLEU，不能直接对应表 1 的单列 BLEU。
- POPE 原 COCO 合并文件缺随机组 90 行，本包从带标签的源文件重建九组完整输入。每组 3,000 题，正负各半。题面保留简答提示，再追加 ` Please just answer yes or no.`。本轮 27,000 条预测均为单个 Yes 或 No。按首句去逗号，含 No、no 或 not 判否，正类为 yes。A-OKVQA 和 GQA 的首步均没有触发 MLP 注入，所以这两组的输出不能用于反推出唯一的混合比例，0.21 和 0.85 沿用脚本。
- MME 每图两题，按回答前四字符找 yes 或 no，其余计错。每类得分为 100 ×（单题正确率 + 两题全对比例）。Hall 为存在、计数、位置、颜色之和，认知为四个认知子项之和。MMBench 使用 [20230712 dev](https://download.openmmlab.com/mmclassification/datasets/mmbench/mmbench_dev_20230712.tsv)，4,377 行按题号模 1,000,000 分成 1,176 组，所有轮换答案都正确才算通过，严格匹配选项字母。未提交在线评测。
- 本地证据包另附 [LLaVA-Bench in the Wild](https://huggingface.co/datasets/liuhaotian/llava-bench-in-the-wild) 的 60 个 AIR 回答，原运行分为 5 片。可用 `bash run.sh wild` 单卡重跑，批次不同可能影响文本。该附加任务沿用独立设定，未调参，也未进行 GPT-4V 外部评分。

## 来源说明

`air_utils.py`、`vcd_add_noise.py` 来自本地 MemVR/AIR 源码，进行了格式和注释调整。`scoring/score_chair.py` 是针对固定验证集的评测移植。保留原仓库 Apache 2.0 LICENSE。NLTK 的 WordNet、英文 punkt_tab 和词性标注模型需要另行准备。模型、COCO、POPE、[GQA](https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip)、MME、MMBench 和 LLaVA-Bench 数据各自适用原使用条款。
