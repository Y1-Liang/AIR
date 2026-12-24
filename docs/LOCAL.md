# 本地证据包与原始预测复核

这条路线供持有项目本地归档的研究者使用。两个 ZIP 均在仓库之外，含原始评测材料或运行记录，请不要推送到公开仓库。公开复现请走[数据准备](DATA.md)，只复算主指标可直接运行 `python tools/replay.py`。

将本地 ZIP 放到仓库上一级。建议在干净副本执行恢复。恢复程序校验每个文件的 SHA-256，拒绝覆盖不同内容的文件。

```bash
python tools/restore.py --evidence ../AIR-local-evidence.zip
python -m pip install nltk==3.9.2 joblib==1.4.2
bash reproduce.sh score runs/rescore
bash additional/check_focus.sh
```

第一条恢复标注、NLTK 英文资源、预测、历史对照与搜索归档。`score` 从原始文本重新计分。`check_focus.sh` 复核分片、417 组初筛、242 组全量实验、选参和复跑文件。若还需从图片推理，再执行以下命令并按[复现指南](REPRODUCE.md)安装完整依赖和模型。

```bash
python tools/restore.py --images ../AIR-images.zip
bash reproduce.sh verify
CUDA_VISIBLE_DEVICES=0 bash reproduce.sh run runs/fresh
```

|文件|SHA-256|
|---|---|
|AIR-local-evidence.zip|`48aa198cd018bf6c9c1ae77023e4faa7b50087a97e5165e9baafcaace1e8c027`|
|AIR-images.zip|`b2178dfa54510b7ce8709a808d2f13fcbd2eb252b10d3c5191b541defeea90fa`|

若需从本地预测重新生成公开计分事件，使用 `python tools/replay.py --build-from . --events runs/rebuilt.json.gz`。
