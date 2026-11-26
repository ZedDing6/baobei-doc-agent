#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
project_root="$PWD"
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
training_python="${TRAIN_PYTHON:-$HOME/miniconda3/envs/omni-align/bin/python}"
export HF_HOME="$project_root/.cache/huggingface"
export HF_MODULES_CACHE="$project_root/.cache/modules"
"$training_python" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
"$training_python" scripts/prepare_training_data.py
mkdir -p outputs reports
result_dir="$(mktemp -d "$project_root/outputs/gpu-check-XXXXXX")"
echo "GPU check output: $result_dir"
"$training_python" -m omni_align.train --config configs/sft.json --device cuda --max-steps 1 --output "$result_dir/sft" > "$result_dir/sft.log" 2>&1
"$training_python" -m omni_align.train --config configs/sft.json --device cuda --max-steps 2 --resume "$result_dir/sft/latest.pt" --output "$result_dir/sft" > "$result_dir/resume.log" 2>&1
"$training_python" -m omni_align.train --config configs/grpo_smoke.json --device cuda --init "$result_dir/sft/latest.pt" --output "$result_dir/grpo" > "$result_dir/grpo.log" 2>&1
"$training_python" -m omni_align.train --config configs/sft_multimodal.json --device cuda --output "$result_dir/multimodal" > "$result_dir/multimodal.log" 2>&1
"$training_python" -m omni_align.infer --checkpoint "$result_dir/grpo/latest.pt" --device cuda --question "Explain multimodal alignment." --output "$result_dir/inference" > "$result_dir/inference.log" 2>&1
"$training_python" - "$result_dir" <<'PY'
import json,sys
from pathlib import Path
import torch
root=Path(sys.argv[1])
sft=torch.load(root/"sft/latest.pt",map_location="cpu",weights_only=True)
grpo=torch.load(root/"grpo/latest.pt",map_location="cpu",weights_only=True)
multi=torch.load(root/"multimodal/latest.pt",map_location="cpu",weights_only=True)
assert sft["step"]==2 and multi["step"]==6
assert any(not torch.equal(value,sft["adapters"][key])
           for key,value in grpo["adapters"].items() if key.endswith("lora_b")), "GRPO made no update"
projectors=[value for key,value in multi["adapters"].items()
            if ("audio_projector" in key or "multi_modal_projector" in key) and key.endswith("lora_b")]
assert projectors and all(torch.count_nonzero(value) for value in projectors), "A projector adapter was not updated"
assert json.loads((root/"inference/answer.json").read_text())["answer"].strip()
result={"environment":"omni-align","gpu":torch.cuda.get_device_name(0),"sft_update":True,
        "sft_resume":True,"grpo_update":True,"multimodal_sft":True,
        "projector_adapters":True,"inference":True,"output":str(root)}
(root/"CHECKS.json").write_text(json.dumps(result,indent=2))
(Path("reports")/"gpu-validation.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
PY
