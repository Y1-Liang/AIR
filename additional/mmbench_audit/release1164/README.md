# MMBench label mapping

The model receives the 4,377 English development prompts and images from the 20230712 TSV. The LLaVA score uses its 1,176 groups. For Qwen and GLM, the scorer joins the predictions by index to 4,329 rows of the v1.0 English development set, which form 1,164 groups. The join changes 87 answer labels and omits the 48 rows absent from v1.0. Prompts and images are not regenerated from v1.0.

Use [the preparation command](../../../docs/DATA.md) with both TSVs. [Metadata generation](generate_metadata.py) checks their versions. [The scorer](evaluate_release1164.py) checks the ID mapping, labels, group counts and completeness before computing the all-rotations-correct score.
