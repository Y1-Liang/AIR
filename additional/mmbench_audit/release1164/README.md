# MMBench 英文开发集版本核对

**按 20230712 版提示生成回答，再按 v1.0 的编号及标签打分，可以复算出论文附录表 11 中 Qwen 和 GLM 的全部十个 Overall 分数。** 这是对两版数据的离线交叉评分。旧版的输入仍然用于推理，不能将它称为在新版图片和提示上重新生成的预测。

[OpenCompass 官方下载列表](https://github.com/open-compass/MMBench#download)列出的英文开发集有 1,164 道题。[官方 TSV](https://opencompass.openxlab.space/utils/benchmarks/MMBench/MMBench_DEV_EN.tsv) 文件 MD5 为 `b6caf1133a01c6bb705cf753bb527ed8`，与 [VLMEvalKit 登记值](https://github.com/open-compass/VLMEvalKit/blob/main/vlmeval/dataset/image_mcq.py)一致。由准备脚本生成的 `metadata.tsv`保存两版的文本、标签和分类，评分时不需要下载图像。

旧版 4,377 行，v1.0 为 4,329 行。新版行号均可与旧版一一匹配，旧版独有 12 个整组和第 168 组的一行，见[编号差异](official_exclusions.tsv)。共有的行中，87 行答案标签变更，涉及 24 组，另有 65 行提示字段变更。没有按正确与否筛选样本。v1.0 下 89 组有两行，149 组有三行，926 组有四行。按照 `index % 1000000` 分组，只有组内所有行都正确才计分。

|历史预测|旧版编号、旧标签|新版编号、旧标签|新版编号、新标签|附录表 11|
|---|---:|---:|---:|---:|
|Qwen AIR|698/1176，59.35%|695/1164，59.71%|699/1164，60.05%|60.05%|
|GLM AIR|948/1176，80.61%|942/1164，80.93%|946/1164，81.27%|81.27%|

[十组历史结果和分项](archive_scores.json)保留各类别的正确数和分母。使用上一份 LLaVA 交付中已保存的独立预测，按新版编号和标签重评得到 754/1164，64.78%。原版分数 758/1176，64.46% 保持不变，未重新选择 LLaVA 配置。

[图像核对](image_check.md)解析了 3,165 行图像编号引用，全部成功解码。在 4,329 条共同记录中，4,288 行的 RGB 像素发生变化。行数包含同图不同选项顺序的重复引用。见[逐行校验值](image_hashes.tsv)。

恢复[本地证据包](../../../docs/LOCAL.md)后，在仓库根目录运行以下命令，第一条重评十个历史文件，后两条重评独立预测。

```bash
python -m additional.mmbench_audit.release1164.evaluate_release1164
python -m additional.mmbench_audit.release1164.evaluate_release1164 --pred additional/evidence/qwen_mmbench_air.jsonl
python -m additional.mmbench_audit.release1164.evaluate_release1164 --pred additional/evidence/glm_mmbench_air.jsonl
```

从两版原始 TSV 重建元数据的命令见[数据准备](../../../docs/DATA.md)。旧版 TSV 的 SHA-256 为 `52d45f29876e56138d3d4feb169dc9a7323f6ed2ee3f439ae7e4af94192b3324`。
