# Preparing evaluation data

Use the benchmark providers' original distributions and follow their access terms. The public tree contains fixed image names, checksums and normalized input digests. The script reads local sources. It does not fetch benchmarks. An alternative [local restore](LOCAL.md) is available for holders of the original experiment archives.

## Source layout

```text
raw/
  annotations/{captions_val2014,instances_val2014}.json
  val2014/COCO_val2014_*.jpg
  pope/{coco,aokvqa,gqa}/
  gqa/*.jpg
  MME/llava_mme.jsonl
  MME/MME_Benchmark_release_version/
  mmbench_dev_20230712.tsv
  MMBench_DEV_EN.tsv
  wild/questions.jsonl
  wild/images/*.jpg
```

|Task|Source and files|
|---|---|
|CHAIR|[COCO 2014 validation](https://cocodataset.org/#download) images and both validation annotation files. The [image list](../data/shuffled_img_files.txt) fixes the 500-image subset.|
|POPE|Use the [POPE](https://github.com/RUCAIBox/POPE) COCO split and [VCD](https://github.com/DAMO-NLP-SG/VCD) evaluation splits for A-OKVQA and GQA. Each folder contains `<dataset>_pope_<split>.json` for random, popular and adversarial, with 3,000 JSON lines per file. COCO and A-OKVQA use COCO val2014. Extract [GQA images](https://cs.stanford.edu/people/dorarad/gqa/download.html) under `raw/gqa`.|
|MME|Use the [LLaVA evaluation kit](https://github.com/haotian-liu/LLaVA/blob/main/docs/Evaluation.md) for `llava_mme.jsonl` and [MME](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models/tree/Evaluation) for the release directory with images and text labels. Preserve category subdirectories.|
|MMBench|Use the [20230712 TSV](https://download.openmmlab.com/mmclassification/datasets/mmbench/mmbench_dev_20230712.tsv) for inputs and the [v1.0 English development TSV](https://opencompass.openxlab.space/utils/benchmarks/MMBench/MMBench_DEV_EN.tsv) for cross-scoring. Keep both files byte-identical to the specified releases. [Version details](../additional/mmbench_audit/release1164/README.md).|
|Wild|Use [LLaVA-Bench in the Wild](https://huggingface.co/datasets/liuhaotian/llava-bench-in-the-wild) questions and images. This is an independent optional benchmark. Prepare it with `python tools/prepare.py wild --source raw` before running `bash run.sh wild`.|

## Build only the tasks you need

```bash
python tools/prepare.py chair mme --source raw
python tools/prepare.py coco aokvqa gqa --source raw
python tools/prepare.py mmbench --source raw
python tools/prepare.py wild --source raw
```

The default `all` reproduction uses the six non-Wild tasks above. To prepare every input supported by the script, including the independent Wild benchmark, run `python tools/prepare.py all --source raw` once. That produces the full image tree of 4,343 paths, including repeated COCO assets under different benchmarks and 24 Wild images. The script checks the input digests in [input-checks.json](../configs/input-checks.json), writes normalized annotations under `data/` and copies only matching images to `images/`. The MMBench TSV is decoded into unique files. Supply `--images` or set `IMAGES` to change the destination. With `--text-only` it prepares annotations and skips image copying. Checksums are strict because different releases, question order and image re-encoding can affect scores. Do not edit the digests to silence a mismatch.

The model-specific verification commands additionally check the image files and checkpoint manifests before inference. The default `all` group uses six LLaVA tasks and three tasks each for Qwen and GLM. It excludes Wild. Run `bash run.sh wild` separately after preparing the Wild data.
