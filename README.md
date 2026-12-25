# Negative-Control Fine-Tuning for Tongue-Diagnosis Vision-Language Models

Code for the paper **"Negative-Control Fine-Tuning Suppresses Hallucination in
Tongue-Diagnosis Vision-Language Models"** (IMI 2027).

The method fine-tunes a vision-language model (Qwen2.5-VL-7B-Instruct) with LoRA on
programmatically generated **negative-control images** so that it refuses to describe
a tongue when no tongue is present, while recall on genuine tongue images is
preserved. No medical annotation is required.

## What this repository contains — and what it does not

**Contains:** all experiment code (`scripts/`), the LoRA training config
(`configs/`) and the model registry (`models.json`).

**Does not contain any images, annotations or model weights.** The tongue images
come from third-party sources and are **not redistributed here**; the non-tongue
negatives used in training are produced by `scripts/make_negatives.py`, so they can
be regenerated from scratch. Model weights must be downloaded separately
(Qwen2.5-VL-7B-Instruct, InternVL3-8B, Qwen3-VL-4B).

## Script map

| Script | Role |
|---|---|
| `make_negatives.py` | Generate the synthetic non-tongue images (solid colour, noise, checkerboard, gradient, tongue-like blobs) |
| `build_sft_negctl.py` | Build the negative-control SFT set: 240 samples = 154 positive + 86 negative |
| `convert_sft_to_lf.py` | Convert the SFT set to LLaMA-Factory `sharegpt` multimodal format |
| `make_eval_set.py` | Build the held-out evaluation set (stratified by objective tongue colour) |
| `vlm_common.py` | Shared model loading, prompting and decoding helpers |
| `run_probe.py` | Single-model probe (baseline behaviour) |
| `run_benchmark.py` | Multi-model benchmark (4 VLMs, same metric implementation) |
| `metrics.py` | **Single implementation** of all metrics (negative-control hallucination rate, over-claiming rate, recall, discriminative power) |
| `table_metrics.py` | Assemble the 6-metric x N-model summary table |
| `run_robustness.py`, `run_consistency.py` | Robustness and self-consistency experiments |
| `run_pseudo_label.py`, `diag_label_prompt.py` | Teacher pseudo-labelling and prompt diagnostics |
| `exp_pairwise.py`, `exp_pairwise_poscontrol.py`, `analyze_pairwise.py`, `compare_annotators.py` | Pairwise preference experiments (positive-control analysis) |
| `exp_qa_structured.py`, `exp_sign_vlm.py` | Inquiry-modality and tongue-sign experiments |
| `train_tongue_seg.py`, `extract_tongue_features.py`, `extract_features_extra.py`, `analyze_tongue_color.py`, `color_normalize_test.py`, `tongue_sign_map.py` | Tongue segmentation (U-Net) and the 44-dimensional feature extraction pipeline |
| `make_label_tool.py`, `make_pairwise_tool.py` | Generate the offline annotation tools |
| `summarize.py`, `run_consistency.py` | Result aggregation |

## Environment

```
pip install -r requirements.txt
```

Fine-tuning is run through
[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
(`llamafactory-cli train configs/lora_negctl_qwen25vl7b.yaml`).

The paper's run: LoRA rank 16 on all linear layers, 3 epochs, 90 optimisation steps,
batch size 1, gradient accumulation 8, learning rate 1e-4, about four minutes on a
single RTX 4090. Trainable parameters: 40.4 M of 8.33 B (0.48 %).

## How to reproduce

1. Download the tongue images from the sources listed in the paper and place them
   under `data/`.
2. `python scripts/make_negatives.py` — regenerate the synthetic negatives.
3. `python scripts/build_sft_negctl.py` then `python scripts/convert_sft_to_lf.py`
   — build the 240-sample training set.
4. `llamafactory-cli train configs/lora_negctl_qwen25vl7b.yaml` — fine-tune.
5. `python scripts/run_benchmark.py` then `python scripts/table_metrics.py`
   — evaluate and build the summary table.

## Note on paths

The scripts were written for a single lab machine, so several of them hard-code
absolute paths such as `/workspace/test/...` and
`/workspace/test/model/Qwen2.5-VL-7B-Instruct`. **Edit those paths (and the
`model_name_or_path` / `dataset_dir` fields in `configs/*.yaml`) to match your own
directory layout before running.** `models.json` is the registry the scripts read to
locate each model.

## Citation

If you use this code, please cite the paper. A BibTeX entry will be added once the
proceedings are published.

## License

MIT — see [LICENSE](LICENSE).
