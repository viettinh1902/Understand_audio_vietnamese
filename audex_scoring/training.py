"""LoRA SFT for Audex call-scoring data.

Input construction follows NVIDIA's reference implementation:
https://huggingface.co/nvidia/Nemotron-Labs-Audex-2B/tree/main/inference_scripts_hf
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


IM_END_TOKEN = "<|im_end|>"
SOUND_PLACEHOLDER = "<sound>"


def _conversation(record: dict[str, Any]) -> tuple[str, str]:
    turns = record.get("conversations")
    if not isinstance(turns, list):
        raise ValueError("Each record must contain a conversations list")
    user, assistant = "", ""
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        if turn.get("from") == "human":
            user = str(turn.get("value") or "")
        elif turn.get("from") == "gpt":
            assistant = str(turn.get("value") or "")
    if not user or not assistant:
        raise ValueError("Each record must have one human prompt and one gpt target")
    if user.count(SOUND_PLACEHOLDER) != 1:
        raise ValueError("The human prompt must contain exactly one <sound> placeholder")
    return user, assistant


def make_assistant_prefix(record: dict[str, Any]) -> str:
    """Return the non-supervised ChatML prefix, including Audex instruct mode."""
    user, _ = _conversation(record)
    return f"<|im_start|>user\n{user}{IM_END_TOKEN}\n<|im_start|>assistant\n<think></think>"


def make_full_chatml(record: dict[str, Any]) -> str:
    """Return the target-bearing ChatML sequence used for causal-LM labels."""
    _, assistant = _conversation(record)
    return make_assistant_prefix(record) + assistant + IM_END_TOKEN


def _expand_sound_placeholder(prompt: str, num_audio_tokens: int) -> str:
    replacement = "<so_start>" + ("<so_embedding>" * num_audio_tokens) + "<so_end>"
    return prompt.replace(SOUND_PLACEHOLDER, replacement)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            records.append(item)
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def _load_audio_features(feature_extractor, audio_path: str, sample_rate: int, clip_duration: float):
    import librosa
    import numpy as np

    audio, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    audio = np.asarray(audio, dtype=np.float32)
    if not audio.size:
        raise ValueError(f"Empty audio: {audio_path}")
    clip_samples = int(round(sample_rate * clip_duration))
    clips = []
    for clip_index in range(max(1, math.ceil(audio.size / clip_samples))):
        clip = audio[clip_index * clip_samples : (clip_index + 1) * clip_samples]
        clips.append(np.pad(clip, (0, max(0, clip_samples - clip.size))).astype(np.float32))
    return feature_extractor(
        clips,
        sampling_rate=sample_rate,
        return_tensors="pt",
        padding="max_length",
        return_attention_mask=False,
    ).input_features


class AudexDataCollator:
    """Build one Audex sample per batch; variable-length audio clips cannot be padded safely."""

    def __init__(self, tokenizer, feature_extractor, config, max_seq_len: int):
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.config = config
        self.max_seq_len = max_seq_len

    def __call__(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if len(records) != 1:
            raise ValueError("Audex POC requires per-device batch size 1; use gradient accumulation instead.")
        import torch

        record = records[0]
        input_features = _load_audio_features(
            self.feature_extractor,
            str(record["sound"]),
            sample_rate=int(getattr(self.config, "sound_target_rate", 16000)),
            clip_duration=float(getattr(self.config, "sound_clip_duration", 30.0)),
        )
        num_audio_tokens = input_features.shape[0] * int(getattr(self.config, "sound_embedding_size", 750))
        prefix = _expand_sound_placeholder(make_assistant_prefix(record), num_audio_tokens)
        full = _expand_sound_placeholder(make_full_chatml(record), num_audio_tokens)
        prefix_ids = self.tokenizer(prefix, add_special_tokens=False).input_ids
        full_ids = self.tokenizer(full, add_special_tokens=False).input_ids
        if len(full_ids) > self.max_seq_len:
            raise ValueError(
                f"{record.get('id', record['sound'])}: {len(full_ids)} tokens exceeds --max-seq-len={self.max_seq_len}. "
                "Increase the limit or shorten the call/transcript."
            )
        labels = torch.tensor(full_ids, dtype=torch.long)
        labels[: len(prefix_ids)] = -100
        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long).unsqueeze(0),
            "attention_mask": torch.ones((1, len(full_ids)), dtype=torch.long),
            "labels": labels.unsqueeze(0),
            "input_features": input_features.unsqueeze(0),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True, help="Local checkpoint_folder_full directory.")
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=16384)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-audio-projector", action="store_true")
    parser.add_argument("--resume-from-checkpoint", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoConfig, AutoFeatureExtractor, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this POC. Run it on a GPU machine, not this CPU-only environment.")
    if not (args.model_path / "modeling_nemotron_h_audio.py").is_file():
        raise ValueError("--model-path must point to Audex checkpoint_folder_full, not the repository root.")

    train_records = _load_jsonl(args.train_data)
    validation_records = _load_jsonl(args.validation_data) if args.validation_data else None
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    preprocessor = args.model_path / str(getattr(config, "audio_preprocessor_path", "audio_preprocessor"))
    feature_extractor = AutoFeatureExtractor.from_pretrained(preprocessor)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    if args.train_audio_projector:
        for name, parameter in model.named_parameters():
            if "audio_projector" in name:
                parameter.requires_grad = True
    model.print_trainable_parameters()

    collator = AudexDataCollator(tokenizer, feature_extractor, config, args.max_seq_len)
    training_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "gradient_checkpointing": True,
        "bf16": True,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "remove_unused_columns": False,
        "prediction_loss_only": True,
        "report_to": "none",
        "seed": args.seed,
    }
    if validation_records:
        training_kwargs.update({"eval_strategy": "steps", "eval_steps": args.eval_steps})
    else:
        training_kwargs["eval_strategy"] = "no"
    trainer = Trainer(
        model=model,
        args=TrainingArguments(**training_kwargs),
        train_dataset=train_records,
        eval_dataset=validation_records,
        data_collator=collator,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir / "adapter")
    tokenizer.save_pretrained(args.output_dir / "adapter")


if __name__ == "__main__":
    main()
