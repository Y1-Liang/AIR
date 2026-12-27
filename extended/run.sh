#!/usr/bin/env bash
# Start from the repository root. All input files remain local.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .runtime.env ]];then source .runtime.env;fi
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
py="${PY:-python}"
mode="${1:?specify 11 through 21, or all}"
data="${2:?specify the extended benchmark directory}"
out="${3:-runs/extended}"
mkdir -p "$out"

control() {
    bash run.sh chair --methods air --out "$out/$1" "${@:2}"
}
control18() {
    bash run.sh chair --methods air --out "$out/table18/$1" "${@:2}"
}
run_table() {
    case "$1" in
      11)
        bash run.sh mmbench --methods vanilla memvr visaug vcd --out "$out/l11"
        for m in qwen glm;do
          bash extra.sh "$m" mmbench --preset additional/base.json \
            --methods vanilla memvr visaug vcd --out "$out/${m:0:1}11"
        done;;
      12) bash extended/bench.sh hallusion "$data/objective" "$out/hallusion";;
      13)
        bash extended/bench.sh vstar "$data/objective" "$out/vstar"
        "$py" -u -m extended.qwen vstar --images "$data/objective" --out "$out/qstar";;
      14) bash extended/bench.sh mmhal "$data/open" "$out/mmhal";;
      15) bash extended/bench.sh mmvet "$data/open" "$out/mmvet";;
      16) bash extended/bench.sh wild "$data/open" "$out/wild";;
      17)
        "$py" -u -m extended.attack --out "$out/perturbed"
        "$py" -u generate.py --task chair --threshold 0.74 --ratio 0.32 --max-tokens 64 \
           --include-last --prefill bidirectional --layers 26 31 --batch 24 --persona user \
           --images "$out/perturbed" --out "$out/adv_l" --tag chair --methods air vanilla
        "$py" -u -m extended.qwen chair --images "$out/perturbed" --out "$out/adv_q";;
      18)
        control18 matched --preset configs/llava_chair_p9.json
        for seed in {42..46};do
          control18 "random_$seed" --preset configs/llava_chair_p9.json \
            --control "random_$seed"
        done;;
      19)
        for n in 64 128 256;do
          for m in air vanilla memvr;do
            if [[ "$n" == 64 && "$m" == air ]];then continue; fi
            bash run.sh chair --methods "$m" --max-tokens "$n" --out "$out/len${n}_$m"
          done
        done;;
      20)
        for size in 7B 13B;do
          for task in object amber hallusion;do
            for variant in base sentinel;do
              # The combined run already generated the 7B base in Table 12.
              if [[ "$mode" == all && "$task" == hallusion && "$size" == 7B && "$variant" == base ]];then continue;fi
              bash extended/table20.sh "$size" "$task" "$data" "$out/t20" "$variant"
            done
          done
        done;;
      21)
        control matched
        control average --control average
        control noise --control noise;;
      *) echo "Unknown table $1" >&2;exit 2;;
    esac
}
if [[ "$mode" == all ]];then
    for i in {11..21};do run_table "$i";done
else
    run_table "$mode"
fi
