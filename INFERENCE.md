# SceneDiff inference from video

For the **numerical replay**, use [the CPU instructions](README.md). The commands below are for generating new test predictions. They need the benchmarks, models, substantial storage and CUDA hardware. The archived recovery runner uses four GPUs in parallel. Timing in the paper was measured separately on one RTX 5090. Even with the same settings, proposal generation can vary across runs.

## Prepare a separate experiment directory

Run on Linux with Bash, FFmpeg and Python 3.11. Choose a new directory. The staging script copies the runners and config, rewrites the original absolute experiment and cache roots in those copies, and leaves this checkout unchanged.

```bash
root="$HOME/scenediff-run"
python3 scripts/prepare_scenediff.py "$root"
base="$root/benchmark/results/pr_ext"
sd="$base/scenediff_official"
git clone --recursive https://github.com/yuqunw/scene_diff.git "$sd/repos/scene_diff"
git -C "$sd/repos/scene_diff" checkout 62dcbd285fcfe984bb3db55dc01bdcd1a0055714
git -C "$sd/repos/scene_diff" submodule update --init --recursive
git clone https://github.com/Oran9er/STILL.git "$sd/repos/STILL"
git -C "$sd/repos/STILL" checkout 37396f80578026989c33abca3120213e794c375d
```

Follow the installation instructions for [SceneDiff](https://github.com/yuqunw/scene_diff) (including Pi3, Segment Anything and torch-scatter) and [STILL](https://github.com/Oran9er/STILL). The original runs used Python 3.11, PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128, Transformers 5.27.1, Pillow 13.0 and pycocotools 2.0.11. NumPy was 1.26.4 for geometry and 2.4.6 for verification. Use these paths or symlink the inputs in the new tree.

| Relative to `$root` | Contents |
| --- | --- |
| `benchmark/data/raw/scenediff/scenediff_benchmark` | [SceneDiff data](https://github.com/yuqunw/scene_diff), including `data/` and `splits/{val,test}_split.json` |
| `benchmark/results/pr_ext/scenediff_official/.venv` | SceneDiff Python environment with CUDA, SciPy, OpenCV, PyYAML and the upstream dependencies |
| `storage/venvs/scenediff_b0_vlm_4b` | VLM environment with the STILL dependencies and Accelerate |
| `benchmark/results/pr_ext/scenediff_official/checkpoints/Pi3` | [Pi3](https://huggingface.co/yyfz233/Pi3) model directory |
| `benchmark/results/pr_ext/scenediff_official/checkpoints/sam_vit_h_4b8939.pth` | [SAM ViT-H](https://github.com/facebookresearch/segment-anything) weights |
| `benchmark/results/pr_ext/scenediff_official/checkpoints/dinov3-vith16plus-pretrain-lvd1689m` | [DINOv3](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) in Hugging Face format |
| `storage/models/Qwen/Qwen3.5-4B` | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) model and processor |

## Generate proposals, comparisons and tracks

Use the same shell variables as above. The test runners use both official splits. The model scorer reads the STILL helper functions directly from its checkout. The registration stage writes the projected target boxes before local crops are built.

```bash
set -euo pipefail
py="$sd/.venv/bin/python"
vlm="$root/storage/venvs/scenediff_b0_vlm_4b/bin/python"
model="$root/storage/models/Qwen/Qwen3.5-4B"
t1="$base/scenediff_t1_test_frozen"
verify="$base/scenediff_b0_vlm_4b/scripts"
q="$t1/outputs/queries"
mkdir -p "$t1/outputs/qwen_scores"
"$py" "$sd/scripts/extract_scenediff_frames.py" --splits test
"$py" "$sd/scripts/precompute_pi3_sam.py" --splits test --sets all
"$py" "$sd/scripts/run_scenediff_official.py" --splits test --sets all
"$py" "$t1/scripts/build_t1_queries_and_crops.py" --mode queries
for split in varied kitchen; do
    "$py" "$sd/scripts/eval_scenediff_official.py" --splits test --sets "$split"
    "$py" "$verify/run_pi3_anchor.py" --queries "$q/items_test_$split.jsonl" \
        --out "$q/pi3_anchor_test_$split.json"
    "$py" "$t1/scripts/build_t1_queries_and_crops.py" --mode crops --subset "$split"
    "$vlm" "$verify/score_verifier.py" --model "$model" --bs 8 --full \
        --items "$q/items_cropP_test_$split.jsonl" \
        --out "$t1/outputs/qwen_scores/zs_test_${split}_crop.jsonl"
done
"$py" "$t1/scripts/fuse_t1_and_eval_test.py" --mode run_test
SCENEDIFF_GPUS=0,1,2,3 bash "$base/scenediff_r5d_test_frozen_4b/scripts/run_test_r5d_4gpu.sh"
```

The two ranked outputs are under `scenediff_t1_test_frozen/outputs/preds` and `scenediff_r5d_test_frozen_4b/outputs/preds/R5_D` relative to `$base`. The latter also contains a separate freeze audit in its parent directory. Use a fresh tree when changing inputs to avoid reusing cached outputs. The commands above cover the track pipeline through the unfiltered union. The original pixel-filter validation parity checks, per-stage validation experiments, RC-3D inference and timing runners refer to additional run-specific caches. Their archived scripts document the corresponding experiments. Large masks, intermediate features and validation caches are omitted. The CPU replay includes the test pixel counts for both readouts.
