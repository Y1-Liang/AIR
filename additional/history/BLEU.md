# BLEU formula probe

This probe uses only historical CHAIR answer files and the fixed 500-image COCO references. It does not run inference, modify existing files, or tune a formula to individual rows.

- Archive root: `additional/history/answers.zip`
- Sources: 14 complete model/method rows (LLaVA has no archived VCD CHAIR-64 file, so it is intentionally omitted).
- Paper targets are the one-decimal BLEU values in Table 1: LLaVA 14.5/14.4/14.6/14.4, Qwen 13.5/13.4/13.3/13.4/13.6, GLM 9.8/9.5/9.8/9.7/9.7.
- Tokenizers tested: whitespace, NLTK word tokenization, PTB/Treebank with and without punctuation, case-sensitive/lowercase, and a WordNet-lemmatized diagnostic.
- Aggregations tested: NLTK corpus BLEU, mean sentence BLEU, built-in NLTK smoothing methods 1–7 and none, n = 1…4, arithmetic mean BLEU-1…4, and the repository's COCO-style cumulative BLEU implementation.

## Best global standard variants

| rank | tokenizer | family | smoothing | order | MAE | max error | 1-decimal matches | n |
|---:|---|---|---|---|---:|---:|---:|---:|
| 1 | ws_case | coco_corpus | none | avg1-4 | 0.058 | 0.215 | 9 | 14 |
| 2 | ws_lower | nltk_sentence_mean | none | avg1-4 | 0.110 | 0.369 | 4 | 14 |
| 3 | nltk_case | nltk_sentence_mean | none | avg1-4 | 0.160 | 0.412 | 1 | 14 |
| 4 | ptb_keep_lower | nltk_sentence_mean | none | avg1-4 | 0.201 | 0.344 | 2 | 14 |
| 5 | ptb_case | nltk_sentence_mean | none | avg1-4 | 0.459 | 0.893 | 0 | 14 |
| 6 | ws_case | nltk_sentence_mean | m5 | 4 | 0.606 | 1.243 | 2 | 14 |
| 7 | ptb_case | coco_corpus | none | avg1-4 | 0.617 | 0.824 | 0 | 14 |
| 8 | ptb_lower | nltk_sentence_mean | none | avg1-4 | 0.662 | 0.959 | 0 | 14 |
| 9 | ptb_case | nltk_sentence_mean | m5 | 4 | 0.731 | 1.514 | 1 | 14 |
| 10 | ws_case | nltk_corpus | none | avg1-4 | 0.792 | 1.121 | 0 | 14 |
| 11 | ws_lower | nltk_sentence_mean | m5 | 4 | 0.948 | 1.748 | 0 | 14 |
| 12 | ws_case | nltk_sentence_mean | none | 2 | 0.997 | 1.526 | 1 | 14 |
| 13 | ws_lower | coco_corpus | none | avg1-4 | 1.011 | 1.203 | 0 | 14 |
| 14 | nltk_case | nltk_sentence_mean | m5 | 4 | 1.018 | 1.815 | 0 | 14 |
| 15 | nltk_case | coco_corpus | none | avg1-4 | 1.037 | 1.194 | 0 | 14 |

## Closest pre-declared formula per row

| model | method | formula | score | paper | absolute error |
|---|---|---|---:|---:|---:|
| LLaVA-1.5-7B | AIR | `nltk_sentence_mean_avg1-4_none` | 14.402 | 14.4 | 0.002 |
| LLaVA-1.5-7B | MemVR | `nltk_sentence_mean_avg1-4_none` | 14.434 | 14.4 | 0.034 |
| LLaVA-1.5-7B | VAF | `coco_corpus_avg1-4` | 14.579 | 14.6 | 0.021 |
| LLaVA-1.5-7B | Vanilla | `nltk_sentence_mean_avg1-4_none` | 14.496 | 14.5 | 0.004 |
| Qwen-VL-Chat | AIR | `nltk_sentence_mean_n4_m3` | 13.585 | 13.6 | 0.015 |
| Qwen-VL-Chat | MemVR | `nltk_sentence_mean_n4_m3` | 13.300 | 13.3 | 0.000 |
| Qwen-VL-Chat | VAF | `nltk_sentence_mean_n4_m5` | 13.379 | 13.4 | 0.021 |
| Qwen-VL-Chat | VCD | `nltk_sentence_mean_n4_m5` | 13.397 | 13.4 | 0.003 |
| Qwen-VL-Chat | Vanilla | `nltk_sentence_mean_n4_m3` | 13.491 | 13.5 | 0.009 |
| glm-4v-9b | AIR | `coco_corpus_avg1-4` | 9.697 | 9.7 | 0.003 |
| glm-4v-9b | MemVR | `coco_corpus_avg1-4` | 9.790 | 9.8 | 0.010 |
| glm-4v-9b | VAF | `coco_corpus_avg1-4` | 9.697 | 9.7 | 0.003 |
| glm-4v-9b | VCD | `nltk_sentence_mean_n2_none` | 9.525 | 9.5 | 0.025 |
| glm-4v-9b | Vanilla | `coco_corpus_avg1-4` | 9.790 | 9.8 | 0.010 |

## Conclusion

The closest fixed standard variant is `coco_corpus_avg1-4` (ws_case; MAE 0.058), but it matches only 9/14 rows at one decimal and has maximum error 0.215. No single tested standard formula reproduces all model/method Table 1 values.
The paper's BLEU column therefore remains definitionally unresolved from these archives. In particular, COCO-style cumulative BLEU-4 is much lower than the paper values, while arithmetic averages of BLEU-1…4 are closer but still do not provide a uniform match across LLaVA, Qwen, and GLM.

See `bleu_probe.csv` for every tokenizer/aggregation/smoothing/order result, including raw row counts and duplicate rows retained by first occurrence.
