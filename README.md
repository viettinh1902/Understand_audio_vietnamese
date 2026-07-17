# Audex Vietnamese call-scoring POC

This repository prepares QA-labelled calls for audio-supervised fine-tuning and trains a LoRA adapter for `nvidia/Nemotron-Labs-Audex-2B`.

The input and ChatML/audio-token construction follows NVIDIA's [Audex HF inference reference](https://huggingface.co/nvidia/Nemotron-Labs-Audex-2B/tree/main/inference_scripts_hf). Audex requires `transformers >= 4.53` according to its [model card](https://huggingface.co/nvidia/Nemotron-Labs-Audex-2B#environment). This POC pins the dependency floor at Transformers 5 because the released checkpoint was exported with a Transformers 5 configuration.

> Audex is licensed for non-commercial research/evaluation. Do not deploy this checkpoint or a derived adapter in a commercial CSKH service without resolving the licence separately. See the [model card](https://huggingface.co/nvidia/Nemotron-Labs-Audex-2B#license).

## POC sequence

1. Use a CUDA Linux machine. This workspace has no visible GPU, so training was not executed here.
2. Download the complete Audex repository; the trainer needs `checkpoint_folder_full`, not the repository root.
3. Build a small, fixed 200-call train/validation set.
4. Train only LoRA adapters. Run the held-out evaluation before increasing data size.

```bash
hf download nvidia/Nemotron-Labs-Audex-2B --local-dir artifacts/audex
python -m pip install -r requirements.txt

python -m audex_scoring.prepare_dataset \
  --bundle /home/viettinh/KnMProjectProduct/AI_Scoring_Service/outputs/qa_bundle_1780_v1 \
  --criteria /home/viettinh/KnMProjectProduct/AI_Scoring_Service/Resources/config_v2_criteria_vcx.json \
  --output-dir data/poc-200 \
  --limit 200 \
  --include-transcript

CUDA_VISIBLE_DEVICES=0 python -m audex_scoring.training \
  --model-path artifacts/audex/checkpoint_folder_full \
  --train-data data/poc-200/train.jsonl \
  --validation-data data/poc-200/validation.jsonl \
  --output-dir checkpoints/poc-200 \
  --epochs 2 \
  --gradient-accumulation-steps 8
```

`--include-transcript` gives the model a transcript reference and is the recommended first baseline. Repeat the same split without it to measure whether audio itself improves scoring. The preparer redacts common phone numbers and email addresses by default; it is not a complete PII redactor.

The trainer deliberately uses per-device batch size 1 because calls have a variable number of 30-second audio clips. It uses gradient accumulation for an effective larger batch. Do not change it without implementing a clip-aware batch sampler.

Run the local checks:

```bash
python -m unittest discover -s tests -v
python -m compileall -q audex_scoring tests
```
