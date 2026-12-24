# Evaluation protocol

## Visual selection and decoding

All three models use the same [selection function](air_utils.py). The original image features are projected into the language model's hidden space. The 100 tokens with greatest Euclidean distance from their mean form the global representation. Each of the 12 crops from a 3 × 4 grid is resized to the original image dimensions. We form a cosine cost matrix between the reduced global representation and the tokens of each crop. We use uniform marginals, FP32 Sinkhorn iterations, regularization 0.05 and 50 steps.

A crop qualifies if its transport cost is at most `ot_tau`. Passing crops are appended in grid order. The original 100 tokens are retained even if no crop passes. The paper's 0.06 threshold admitted no crops in the initial fixed-cutoff main runs under this implementation. The presets that use higher cutoffs are benchmark-specific. They do not establish the benefit of a particular threshold on unseen data.

The layer arguments are zero-based bounds. For `lo < i < hi`, the gate tests the entropy of the top ten next-token logits at layer `i`, normalized by log(10). The first crossing in a generation step activates the next MLP. `threshold` is the entropy cutoff and `ratio` controls the mixture. The layer labels in Table 5 follow the paper. The 26–32 row uses `--layers 26 31 --include-last`. LLaVA's bidirectional prefill covers only known image and prompt tokens in the selected layers. Generated tokens are decoded sequentially.

Use [configs/best.json](configs/best.json) for LLaVA and [additional/presets.json](additional/presets.json) for Qwen and GLM. The active settings are also stored alongside predictions. The model receives the question and image only. Reference labels are carried through the prediction files for scoring. Keep these files local under the corresponding benchmark terms.

## Tables and scoring

| Tables | Inputs and metrics |
|---|---|
| 1, 5, 8 | Same 500 COCO 2014 validation images. Tables 1 and 5 use up to 64 tokens. Table 8 caps both models at 32 tokens. CHAIRs counts affected captions and CHAIRi counts hallucinated object mentions. Recall measures distinct recovered ground-truth objects across images. |
| 2, 9 | POPE uses 500 images per dataset and 3,000 balanced questions in each split. Report accuracy and positive-class F1 separately for Random, Popular and Adversarial. Table 9 follows the printed table where the surrounding text differs. |
| 3, 10 | MME scores each category as 100 times the sum of question accuracy and paired-image accuracy. Hall sums existence, count, position and color. Perception covers ten categories, cognition four. Overall adds perception and cognition. Each model answers all 2,374 questions. |
| 3 | MMBench requires all rotations of a question to be correct. LLaVA uses 1,176 groups. Qwen and GLM use 1,164 groups with v1.0 labels on the shared 20230712 inputs. See [version mapping](additional/mmbench_audit/release1164/README.md). |

The single BLEU column is an approximation. It uses the arithmetic mean of corpus BLEU-1 through BLEU-4 with case-sensitive whitespace tokenization. The separate, normalized BLEU components printed by the CHAIR evaluator use a different tokenizer. Recompute the table values with `aligned.py` or `appendix.py`.

## Comparison methods

The appendix JSON stores all methods. `vanilla` uses the unmodified decoder. `memvr` injects original image features, with a fixed 0.12 mixture in LLaVA. `visaug` is the attention-only approximation of VAF used here. `vcd` uses diffusion step 500 and greedy contrastive logits. The contrastive cutoff is 0.1 for LLaVA and 0.2 for Qwen and GLM. These local baseline implementations are provided for comparison and can differ from their respective authors' implementations.

For Tables 8 and 9 the inference scripts share the model's task settings among methods and apply only the relevant switches. For Table 10, Qwen and GLM use [comparison settings](additional/base.json) for the four baselines. The AIR rows in the two result PDFs use the corresponding AIR settings.

On LLaVA MME, MemVR passed the entropy gate on 6 of 2,374 questions. All its greedy answers matched Vanilla, so those two rows have identical scores. On Qwen MME, the released AIR run uses layers 12–22, a mixture of 0.28 and an OT cutoff of 0.62. It scores 621.67 on Hall, 1501.18 on perception and 378.21 on cognition. Hall is part of perception. The overall score of 1879.40 is calculated before rounding.

## Verification

`bash reproduce.sh check` uses only Python's standard library and Bash. It recalculates scores from anonymized object, n-gram, classification and pair counts in `results/events.json.gz`. This verifies the numerical aggregation. Independent inference still requires images, annotations and checkpoints. Small changes in GPU kernels, library versions and batching can change individual greedy answers.
