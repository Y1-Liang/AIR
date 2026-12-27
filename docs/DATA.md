# Preparing evaluation data

Use the benchmark providers' original distributions and follow their access
terms. The repository does not fetch benchmarks. `tools/setup_paths.py` is the
one-command entry point: it accepts either the providers' raw directory or a
preprepared directory, validates only the tasks requested, and writes the
ignored `.runtime.env` file used by `run.sh` and `extra.sh`.

## One command from a raw benchmark directory

Prepare the six main benchmarks together.

```bash
python tools/setup_paths.py \
  --source /path/to/air-raw \
  --tasks chair coco aokvqa gqa mme mmbench \
  --model /path/to/llava-1.5-7b-hf \
  --air-models /path/to/air-models
```

`PY` defaults to the interpreter running the command. Pass `--python
/path/to/python` to select another environment. `MODEL` is the direct
LLaVA-HF checkpoint directory. `AIR_MODELS` is the parent directory containing
the two directories named `Qwen-VL-Chat` and `glm-4v-9b`; this matches the
existing `extra.sh` interface. `IMAGES` defaults to the checkout's `images/`
directory for a raw source, or to `images/` in a preprepared source.

The command checks the supplied model directories, exact normalized row
digests, MMBench metadata, and image checksums. It is safe to rerun: generated
files are byte-checked and a different existing file is rejected. A changed
`.runtime.env` entry also requires `--force`; unknown lines are preserved. The
file is ignored by git and contains paths only; the script never writes
credentials, tokens, or other secrets.

The default raw-image mode tries hard links first, so a COCO/GQA download on
the same filesystem is not copied a second time. If the source and checkout
are on different filesystems, it reports the reason and falls back to a
checksum-checked copy. Use `--copy-images` to request copies explicitly.

Prepare a subset when only a few models or tasks are needed:

```bash
python tools/setup_paths.py --source /path/to/air-raw --tasks chair mme \
  --model /path/to/llava-1.5-7b-hf --air-models /path/to/air-models
python tools/setup_paths.py --source /path/to/air-raw --tasks wild
```

`--tasks all` includes the independent Wild benchmark. Omitting `--tasks`
prepares the six default evaluation tasks (`chair`, `coco`, `aokvqa`,
`gqa`, `mme`, and `mmbench`). Use `--text-only` only when inference images
are already available elsewhere; it validates annotations but intentionally
skips image checks.

## Using a preprepared directory

A preprepared root contains normalized data and images, for example:

```text
prepared/
  data/
    images.sha256
    shuffled_img_files.txt
    chair/subset/{instances_val2014,captions_val2014}.json
    {coco,aokvqa,gqa,mme,mmbench,wild}.jsonl
  images/                         # the image tree named by images.sha256
  additional/mmbench_audit/release1164/metadata.tsv
```

Run the same command against that root:

```bash
python tools/setup_paths.py --source /path/to/prepared --tasks chair mme mmbench \
  --model /path/to/llava-1.5-7b-hf --air-models /path/to/air-models
```

The script copies only the selected, small normalized JSON and MMBench
metadata files into the checkout, refusing any byte mismatch. It never copies
the prepared `images/` tree; `IMAGES` points to it directly. The prepared
`data/images.sha256` must be identical to the public manifest in this
repository. MMBench also requires its generated `metadata.tsv` (either under
`additional/mmbench_audit/release1164/` or at the prepared root); the command
checks its official 4,329-row label map before returning.

The checkout itself is also accepted as a prepared root. This is useful after
restoring a local image archive: pass the checkout path and the task subset,
then set `--images` if the restored image tree is elsewhere.

## Raw source layout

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
|Wild|Use [LLaVA-Bench in the Wild](https://huggingface.co/datasets/liuhaotian/llava-bench-in-the-wild) questions and images. This is an independent optional benchmark.|

## Direct preparation and checks

`tools/prepare.py` remains available when only raw normalization is wanted:

```bash
python tools/prepare.py chair mme --source /path/to/air-raw --link-images
python tools/prepare.py mmbench --source /path/to/air-raw --text-only
```

It checks the pinned row counts and SHA-256 digests in
[input-checks.json](../configs/input-checks.json), writes normalized
annotations under `data/`, and materializes only matching images. The MMBench
TSV is decoded into unique files. `--images` or `IMAGES` changes the image
destination. Do not edit the manifests or digests to silence a mismatch:
different benchmark releases, question order, and image re-encoding can
change scores.
