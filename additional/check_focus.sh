#!/usr/bin/env bash
# CPU-only audit of the complete tuning archive. Leave the working tree untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .runtime.env ]]; then source ./.runtime.env; fi
py=${PY:-python}
mkdir -p search
out=$(mktemp -d search/focus-check.XXXXXXXX)
echo "Audit directory $out"
tar -xzf additional/evidence/experiments.tgz -C "$out"
src="$out/additional"
dest="$out/checked"
mkdir -p "$dest"
for trial in 'gr refine 4' 'gm multiply 3' 'gn near 4' 'gt gates 4'; do
    read -r lane plan shards <<< "$trial"
    "$py" -m additional.merge_focus "$lane" --plan "additional/$plan.json" \
        --shards "$shards" --parts "$src/focus_parts" --out "$src/runs"
done
"$py" -m additional.verify_screen --folder "$src" \
    --plans additional/screen.json additional/templates.json additional/thresholds.json additional/zoom.json \
    --out "$dest/screening.csv"
"$py" -m additional.collect --folder "$src/runs" --out "$dest" >"$out/collect.log"
tail -n1 "$out/collect.log"
"$py" -m additional.tables --folder "$dest"
"$py" -m additional.compare --folder "$dest" >"$out/agreement.log"
"$py" -m additional.validate_commands
for name in selected.json presets.json ranking.csv screening.csv agreement.csv tables.csv tables.md; do
    cmp "additional/evidence/$name" "$dest/$name"
done
cmp additional/presets.json "$dest/presets.json"
for f in "$dest"/*.jsonl; do cmp "additional/evidence/$(basename "$f")" "$f"; done
for task in qwen_mme glm_chair; do
    cmp "$dest/${task}_air.jsonl" "$src/best_accept/${task}_air.jsonl"
done
cmp "$src/runs/t_gt_3/glm_chair_air.jsonl" "$src/tuned_accept/glm_chair_air.jsonl"
cmp "$src/runs/t_sg_4/qwen_mme_air.jsonl" "$src/tuned_accept/qwen_mme_air.jsonl"
cmp "$src/runs/t_sf_7/qwen_mme_air.jsonl" "$src/repeat/t_sf_7/qwen_mme_air.jsonl"
echo "Matched all selected predictions, both repeat runs, full rankings, screening and tables."
