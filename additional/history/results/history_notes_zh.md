# 历史归档重评分说明

本目录只重评分 `MemVR/playground/data/eval` 中的历史回答，不加载模型、不进行新推理，也不修改归档。指标由 `AIR-repro/evaluate.py` 统一计算。

- 归档根目录：`additional/history/answers.zip`
- 运行时间（本机）：`2026-12-23T21:35:39`
- 成功评分行数：39；未评分/不完整/错误文件：2
- CHAIR 运行时采用 NLTK 的 `NLTK_DATA`；BLEU-1…4 是本地诊断，论文 Table 1 的单列 BLEU 口径未公开，不能把任一阶直接当作论文 BLEU。
- CHAIR 重复归档文件按首个完整 500 图像段（或首出现）评分，并在 inventory 中保留原始行数与丢弃行数。

## 关键结果（完整指标见 historical_scores.csv）

- Table 1 AIR：Qwen `ours_64.jsonl` CHAIRs/CHAIRi=18.6/5.939；GLM=11.6/5.271。
- Table 3 MME AIR：Qwen `ours_8.jsonl`=636.7/185/145/126.7/180/352.1；GLM `ours.jsonl`=703.3/200/173.3/151.7/178.3/479.6。
- Table 3 MMBench AIR circular：Qwen=59.354（论文 60.0），GLM=80.612（论文 81.3）。

## 核对结论

- Table 1 的 CHAIRs/CHAIRi：Qwen 五个主方法按一位小数均对上论文；GLM 的 Vanilla、MemVR、VAF、AIR 对上，VCD 的历史首段为 15.0/6.5，而论文为 14.8/6.5。
- Table 3 的 MME：Qwen 论文 AIR 行与 `ours_8.jsonl` 完整匹配（636.7 / 185 / 145 / 126.7 / 180 / 352.1），不是同目录的旧 `ours.jsonl`；GLM `ours.jsonl` 与论文 AIR 行匹配。
- Table 3 的 MMBench：严格 `evaluate.py` circular 评分比论文列低约 0.4–0.8 个百分点（例如 Qwen AIR 59.354 vs 60.0、GLM AIR 80.612 vs 81.3），保留为历史答案与口径差异，不做新推理。

## 限制

- `Qwen-VL-Chat/ours_1631_64.jsonl` 只有 319 行；`Qwen-VL-Chat/MME/visaug_8.jsonl` 只有 9 行，已列入 inventory 但未评分。
- Qwen CHAIR `visaug_64` 含 111 个重复行；GLM CHAIR `memvr_64` 和 `VCD_64` 分别含多段重复行，脚本明确选首个完整段，不能把这些拼接文件当作独立实验次数。
- `ours_314_64` 等文件作为 AIR 的历史层选择单独保留；Qwen MME 以精确匹配论文指标的 `ours_8.jsonl` 填入 AIR 对照列，GLM MME 使用 `ours.jsonl`，其他变体不强行匹配论文主行。
