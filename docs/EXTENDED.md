# Extended evaluation guide

This guide covers Tables 11–21. Run commands from the repository root. Keep
benchmark files and model checkpoints local, and use a fresh output directory
when changing a data source or an inference option.

Start with the main evaluation to generate the AIR inputs shared by Tables
11 and 19. This command also runs Tables 8–10.

```bash
bash evaluate.sh all runs/paper
```

After preparing the extended data root below, run the extended tables separately.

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
materializer. Either benchmark may be prepared on its own. Pass both source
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
  --input extended_data/amber/amber.jsonl --expected 1004 \
  --root extended_data/amber
python extended/amber.py validate \
  --input extended_data/amber/object.jsonl --expected 300 \
  --root extended_data/amber
```

For Table 20, place the [7B](https://huggingface.co/psp-dada/LLaVA-v1.5-7B-SENTINEL)
and [13B](https://huggingface.co/psp-dada/LLaVA-v1.5-13B-SENTINEL) adapters under
`extended_data/sentinel/` with the names shown above. Each directory needs
`adapter_config.json`, `adapter_model.safetensors` and `non_lora_trainables.bin`.
Use the matching LLaVA-1.5 HF base checkpoint for each size. The loader checks
the LoRA projection shapes and restores the multimodal projector in memory.

## Run Tables 11–21

The worker uses the following benchmark and output for each table:

- Table 11 uses the AIR predictions from `bash evaluate.sh main runs/paper`.
  The extended command runs the MMBench baselines for LLaVA, Qwen, and GLM.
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

### Table 6

Prepare LLaVA-1.5-7B and CHAIR using the [setup guide](../README.md#configure-local-paths).
Run the component ablations separately from the main sweep.

```bash
bash evaluate.sh table6 runs/t6
```

All four runs use the same 500 images and the `chair` settings in
`configs/llava.json`. They share the attention adjustment and injection gate.
The two switches control the global tokens and the addition of local crops.

| Output directory | Global tokens | OT crop selection |
|---|---|---|
| `full/` | All | Off |
| `ot_only/` | All | On |
| `reduced_only/` | Farthest from the prototype | Off |
| `air/` | Farthest from the prototype | On |

Each directory contains `chair.config.json`, `chair_air.jsonl` and
`chair_air.metrics.json`. With OT enabled, the global tokens in that row
form the source distribution for each of the 12 crop comparisons.
To run a single control, use `bash run.sh chair --control ot_only --out runs/ot_only`.
Use `bash run.sh chair --out runs/air` for both components together.

### CHAIR controls and generation lengths

For the LLaVA layer sweep alone, run the following commands. They require only
the LLaVA-1.5-7B checkpoint and CHAIR data. The audit uses the saved captions,
configuration and checksums. It writes `llava_chair.json` separately from
the full `main.json` report.

```bash
python main_eval.py --chair-only --out runs/paper/main
python main_eval.py --chair-only --audit-only --out runs/paper/main
```

Tables 18 and 21 use the same `chair` preset in `configs/llava.json` as
the 64-token LLaVA run. Both scripts create the AIR reference in `matched/`.
Keep the same output root to reuse it. The random variant samples the same
number of crops per image. The noise variant perturbs the selected crop
features. The average variant replaces the reinforcement with the mean
of the global image features.

```bash
bash extended/run.sh 18 extended_data runs/extended
bash extended/run.sh 21 extended_data runs/extended
bash extended/run.sh 19 extended_data runs/extended
```

Table 19 reads the 64-token AIR captions from `runs/paper/main/26/` and
changes only the token budget for the longer AIR runs. Table 8 uses the
separate 32-token preset in `configs/llava_chair32.json`.

For the alternative 32-token LLaVA configuration, use a separate output
directory. This command keeps the original CHAIR prompts and image order.
The second command uses the same metric definitions as the Table 8 driver.

```bash
bash run.sh chair --preset configs/llava_chair32_ot.json --out runs/t8-ot
python -c 'from pathlib import Path; from appendix import metrics; print(metrics("chair", Path("runs/t8-ot/chair_air.jsonl")))'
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

### Table 20

Run one size and task at a time, or run the complete table. The last argument
of `table20.sh` selects `base` (unmodified model) or `sentinel` (adapter with
and without AIR). Available tasks are `amber`, `object` and `hallusion`.

```bash
export MODEL13=/path/to/llava-1.5-13b-hf
bash extended/table20.sh 13B amber extended_data runs/extended/t20 sentinel
bash extended/run.sh 20 extended_data runs/extended
```

The caption tasks use a 64-token generation limit. The code uses this
setting for both model sizes and all adapter variants. The 7B and 13B
decoding layer arguments are `--layers 26 31` and
`--layers 34 39` for caption generation. HallusionBench uses
`--layers 24 31` and `--layers 34 39`, respectively. Set `AIR_BATCH` to
override batch size in a fresh output directory. When running all tables,
the 7B base HallusionBench predictions come from Table 12.

For official AMBER scoring, use the same upstream AMBER checkout as during
data preparation. The wrapper checks complete question IDs and nonempty captions, then passes the responses
and prepared annotations to its unmodified `inference.py`. Prepare a separate
scoring environment once, keeping the GPU environment unchanged.

```bash
python3.12 -m venv .venv-amber
.venv-amber/bin/python -m pip install spacy==3.8.21 nltk==3.10.4 tqdm==4.70.2
.venv-amber/bin/python -m spacy download en_core_web_lg
.venv-amber/bin/python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng wordnet

export AMBER_REPO=/path/to/AMBER
for pred in runs/extended/t20/*_amber/amber_*.jsonl; do
  .venv-amber/bin/python extended/amber.py score-amber --mode official \
    --repo "$AMBER_REPO" --root extended_data/amber \
    --pred "$pred" --output "${pred%.jsonl}.official.json"
done
```

To export just the upstream JSON input for a single run, use the following command.

```bash
pred=runs/extended/t20/7B_sentinel_amber/amber_air.jsonl
python extended/amber.py export-amber --pred "$pred" --output "${pred%.jsonl}.json"
```

For offline checks, the COCO annotations directory must contain the 2014
train and validation instance and caption files. Preserve the COCO `image_id`
for every Object HalBench question. Place the Object HalBench synonym list
at `extended_data/amber/data/synonyms_refine.txt` to extend the built-in
COCO aliases. Use the same vocabulary for all variants.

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

Object HalBench checks coverage against `extended_data/amber/object.jsonl`.
Use `--questions /path/to/object.jsonl` to select a different manifest. Repeat these commands for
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
  `--mode semantic` adds local NLTK/spaCy matching. All three local scoring
  modes are approximations. Use `--mode official --repo "$AMBER_REPO"` for the upstream evaluator.
- Object HalBench defaults to lexical COCO-object extraction; `--mode
  extracted` uses supplied object lists. The released evaluator uses an
  external object-extraction judge, so these local modes are explicitly
  approximate and make no API calls.
- `local_judge.py` uses a local causal language model and is an offline
  sensitivity check, not an external GPT grade.

Do not mix prediction files from different prepared data roots or model
configurations.
