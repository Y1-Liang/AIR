# Extended evaluation guide

This guide covers Tables 11–21. Run commands from the repository root. Keep
benchmark files and model checkpoints local, and use a fresh output directory
when changing a data source or an inference option.

The repository-level entry point is:

```bash
bash evaluate.sh all runs/paper
```

After the extended data root described below is ready, the table worker is:

```bash
export MODEL13=/path/to/llava-1.5-13b-hf
bash extended/run.sh all extended_data runs/extended
```

`extended/run.sh` accepts one table number (`11` through `21`) instead of
`all` when only one table is needed. Its third argument is the output root.
The scripts read `PY`, `MODEL`, `MODEL13`, `IMAGES`, and `AIR_MODELS` from the
normal repository environment (or from `.runtime.env`). `MODEL13` is needed
for the 13B rows in Table 20. All model directories must already be available
locally; the evaluation scripts do not download checkpoints.

## Prepare the extended data

The table worker expects this relative layout:

```text
extended_data/
  objective/       # hallusion.jsonl, vstar.jsonl, and their image trees
  open/            # mmhal.jsonl, mmvet.jsonl, wild.jsonl, and image trees
  amber/           # amber.jsonl, object.jsonl, annotations, and image trees
  sentinel/        # LLaVA-v1.5-7B-SENTINEL and LLaVA-v1.5-13B-SENTINEL
```

Prepare HallusionBench and V*Bench with the portable relative-image
materializer. Either benchmark may be prepared on its own; pass both source
options to prepare both.

```bash
python -m pip install pandas pyarrow
python extended/objective.py prepare \
  --hallusion-json /path/to/HallusionBench.json \
  --hallusion-parquet /path/to/hallusion-image-parquet-or-directory \
  --vstar-dir /path/to/vstar-bench-root \
  --out extended_data/objective
```

The Hallusion source must be the official annotation JSON and the image input
must be a parquet file or a directory of image parquet files. The V*Bench root
must contain `test_questions.jsonl` and its source images and annotations.
Text-only Hallusion rows receive a one-pixel placeholder by default; add
`--no-text-placeholder` only when the downstream consumer does not need an
image file for those rows.

Prepare MMHal, MM-Vet, and LLaVA-Bench in the Wild with `open_data.py`:

```bash
python extended/open_data.py prepare-mmhal \
  --source /path/to/mmhal-jsonl-with-inline-images \
  --out extended_data/open

python extended/open_data.py prepare-mmvet \
  --source /path/to/mm-vet-question-jsonl \
  --image-dir /path/to/mm-vet-image-directory \
  --out extended_data/open

python extended/open_data.py prepare-wild \
  --questions /path/to/wild-questions-jsonl \
  --zip /path/to/wild-image-archive \
  --out extended_data/open
```

For Wild, `--image-dir /path/to/wild-image-directory` can be used instead of
`--zip`. The preparation commands copy images and normalize each question to
the JSONL schema consumed by `generate.py`; they do not call a judge.

Prepare AMBER and Object HalBench with `amber.py`:

```bash
python extended/amber.py prepare-amber \
  --repo /path/to/amber-repository \
  --image-dir /path/to/amber-image-directory \
  --out extended_data/amber

python extended/amber.py prepare-object \
  --source /path/to/object-halbench-jsonl-with-inline-images \
  --out extended_data/amber
```

`prepare-amber` requires the repository files
`data/query/query_all.json` and `data/annotations.json`; its optional image
directory is copied below the prepared root. `prepare-object` accepts rows
with an inline `image` field and writes `object.jsonl` plus `object_images/`.
Validate any prepared JSONL and its relative image references before running:

```bash
python extended/amber.py validate \
  --input extended_data/amber/amber.jsonl \
  --root extended_data/amber
python extended/amber.py validate \
  --input extended_data/amber/object.jsonl \
  --root extended_data/amber
```

Place the released SENTINEL adapter directories under `extended_data/sentinel/`
with the names shown in the layout. Table 20 loads them through
`extended/table20.sh`; `extended/merge_adapter.py` performs a checked local
LoRA merge and restores the multimodal projector.

## Run Tables 11–21

The worker uses the following benchmark and output for each table:

- Table 11 runs MMBench for LLaVA, Qwen, and GLM, including the listed
  baseline methods.
- Table 12 runs HallusionBench from `extended_data/objective`.
- Table 13 runs V*Bench for LLaVA and Qwen.
- Table 14 runs MMHal from `extended_data/open`.
- Table 15 runs MM-Vet from `extended_data/open`.
- Table 16 runs LLaVA-Bench in the Wild from `extended_data/open`.
- Table 17 creates bounded image perturbations, then evaluates CHAIR with
  LLaVA and Qwen.
- Table 18 evaluates matched-count random controls on CHAIR.
- Table 19 evaluates the 64-, 128-, and 256-token CHAIR settings.
- Table 20 evaluates HallusionBench, AMBER, and Object HalBench with the 7B
  and 13B base/SENTINEL configurations supported by the local checkpoints.
- Table 21 evaluates the average and noise controls on CHAIR.

Run all tables in order:

```bash
export MODEL13=/path/to/llava-1.5-13b-hf
bash extended/run.sh all extended_data runs/extended
```

Or run a single table, for example:

```bash
bash extended/run.sh 13 extended_data runs/extended-t13
```

Table 17 needs the normal CHAIR image tree because `extended/attack.py`
creates its perturbed copy from `IMAGES/chair/val2014` and
`data/shuffled_img_files.txt`. Table 20 needs both `MODEL` and `MODEL13` for
the requested sizes, together with the SENTINEL adapter directories.

## Score the prediction files

The aggregate scorer covers MMBench and the CHAIR/control tables. It checks
row coverage, prompt identity, token limits, and matched-count controls, then
writes `extended.json` under the selected extended output root:

```bash
python -m extended.score \
  --out runs/extended \
  --main runs/paper/main
```

For Table 12, score each Hallusion prediction JSONL with the objective scorer:

```bash
python extended/objective.py score \
  --benchmark hallusion \
  --data extended_data/objective/hallusion.jsonl \
  --predictions runs/extended/hallusion/hallusion_air.jsonl \
  --output runs/extended/hallusion/hallusion_air.score.json
```

For Table 13, use the same command with `--benchmark vstar`,
`extended_data/objective/vstar.jsonl`, and the corresponding prediction JSONL.
Repeat either command for every model/method file that is part of the table.

For Tables 14–16, `local_judge.py` provides an offline sensitivity check:

```bash
python -m extended.local_judge \
  --model /path/to/gemma-2-9b-it \
  --runs runs/extended \
  --vet /path/to/mm-vet-reference-json \
  --context /path/to/wild-context-jsonl \
  --reference /path/to/wild-reference-jsonl \
  mmhal mmvet wild
```

Pass only the task being inspected when the other task-specific inputs are not
available. `--vet` is used for MM-Vet; `--context` and `--reference` are used
for Wild. The command writes per-task local judge files below the run root.
For an official Wild judge workflow, first export standard judge inputs:

```bash
python extended/open_data.py export-wild-judge \
  --questions extended_data/open/wild.jsonl \
  --answer air=runs/extended/wild/wild_air.jsonl \
  --out extended_data/open
```

The exporter only formats the inputs. Any external judging must be performed
with the benchmark's own evaluator and credentials.

Table 20 uses `amber.py` for AMBER and Object HalBench. The generated files
are under `runs/extended/t20/{size}_{variant}_{task}/`:

```bash
python extended/amber.py score-amber \
  --pred runs/extended/t20/7B_sentinel_amber/amber_air.jsonl \
  --root extended_data/amber \
  --output runs/extended/t20/7B_sentinel_amber/amber_air.score.json

python extended/amber.py score-object \
  --pred runs/extended/t20/7B_sentinel_object/object_air.jsonl \
  --root extended_data/amber \
  --coco-root /path/to/coco-annotations-root \
  --output runs/extended/t20/7B_sentinel_object/object_air.score.json
```

Use `--questions /path/to/object-question-jsonl` for Object HalBench when prediction
IDs need an explicit question-to-image mapping. Repeat these commands for
each generated prediction file. Hallusion rows inside Table 20 use
`objective.py score` as in Table 12.

## Approximation notes

The scoring mode is recorded in each JSON summary and must be reported with
the summary:

- HallusionBench uses a deterministic yes/no parser unless every prediction
  row contains `judge_correctness` (0, 1, or 2). The parser is an approximation
  to the released free-form external-judge protocol.
- V*Bench is deterministic: the displayed option letter or exact displayed
  option text is matched to the prepared label.
- AMBER defaults to dependency-free lexical extraction. `--mode extracted`
  evaluates an `objects` or `extract_objs` list supplied in each row.
  `--mode official` enables the released NLTK/spaCy semantic path only when
  those resources are already installed locally.
- Object HalBench defaults to lexical COCO-object extraction; `--mode
  extracted` uses supplied object lists. The released evaluator uses an
  external object-extraction judge, so these local modes are explicitly
  approximate and make no API calls.
- `local_judge.py` uses a local causal language model and is an offline
  sensitivity check, not an external GPT grade.

Do not mix prediction files from different prepared data roots or model
configurations.
