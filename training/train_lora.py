"""
LoRA fine-tune of a small student on the teacher's triage decisions.

This is the only step of the pipeline that is not Java, and not by preference: LoRA
training needs PyTorch autograd plus the `peft` adapter implementations, and no
equivalent exists on the JVM. Everything either side of it — generating the data,
labeling it with the teacher, serving the student, scoring both — stays in Java.

What the adapter actually learns is the *prompt*. The teacher is handed a paragraph of
triage rules on every single call; each training row here pairs the teacher's answer with
a two-line system prompt instead. Train on enough of those and the rules move out of the
context window and into the weights, which is what makes the student cheaper per call
rather than merely smaller.

CPU-only, so every setting below trades capacity for wall-clock: attention-only adapters,
short sequences, fp32 (bf16 autograd on CPU is slower than it looks).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


@dataclass(frozen=True)
class TrainingSettings:
    """Every knob in one place, so a run is reproducible from a single object."""

    base_model: str
    train_file: Path
    adapter_dir: Path
    merged_dir: Path
    epochs: float
    batch_size: int
    grad_accum: int
    learning_rate: float
    max_seq_length: int
    lora_rank: int
    lora_alpha: int
    seed: int


SETTINGS = TrainingSettings(
    base_model="Qwen/Qwen2.5-0.5B-Instruct",
    train_file=Path("../data/train.jsonl"),
    adapter_dir=Path("out/adapter"),
    merged_dir=Path("out/merged"),
    epochs=3.0,
    batch_size=4,
    grad_accum=2,
    learning_rate=2e-4,
    max_seq_length=256,
    lora_rank=16,
    lora_alpha=32,
    seed=20260801,
)


def load_chat_dataset(train_file: Path) -> Dataset:
    """Reads the JSONL the Java `distill` command wrote into a chat-format dataset."""
    if not train_file.exists():
        raise FileNotFoundError(
            f"no training data at {train_file.resolve()} — run `./gradlew bootRun --args='distill'` first"
        )

    rows: list[dict[str, list[dict[str, str]]]] = []
    with train_file.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as error:
                raise ValueError(f"malformed JSONL at {train_file}:{line_number}: {stripped[:120]}") from error

    if not rows:
        raise ValueError(f"{train_file.resolve()} is empty — the teacher kept no rows")

    return Dataset.from_list(rows)


def build_adapted_model(settings: TrainingSettings) -> PeftModel:
    """Loads the base student and wraps the attention projections in LoRA adapters."""
    base = AutoModelForCausalLM.from_pretrained(
        settings.base_model,
        dtype=torch.float32,
        device_map="cpu",
    )
    base.config.use_cache = False

    lora = LoraConfig(
        r=settings.lora_rank,
        lora_alpha=settings.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        # Attention only. Adding the MLP projections helps quality and roughly doubles
        # CPU step time, which is the wrong trade on a machine with no GPU.
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    return get_peft_model(base, lora)


def train(settings: TrainingSettings) -> Path:
    """Fine-tunes, then merges the adapter into the base weights and saves the result.

    Merging matters for what comes next: llama.cpp's GGUF converter reads a plain
    causal-LM checkpoint, not a base model plus a separate adapter.

    :return: the merged model directory, ready for GGUF conversion
    """
    dataset = load_chat_dataset(settings.train_file)
    tokenizer = AutoTokenizer.from_pretrained(settings.base_model)
    model = build_adapted_model(settings)
    model.print_trainable_parameters()

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        processing_class=tokenizer,
        args=SFTConfig(
            output_dir=str(settings.adapter_dir),
            num_train_epochs=settings.epochs,
            per_device_train_batch_size=settings.batch_size,
            gradient_accumulation_steps=settings.grad_accum,
            learning_rate=settings.learning_rate,
            max_length=settings.max_seq_length,
            logging_steps=5,
            save_strategy="no",
            report_to=[],
            seed=settings.seed,
            use_cpu=True,
        ),
    )
    trainer.train()

    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(settings.merged_dir)
    tokenizer.save_pretrained(settings.merged_dir)
    return settings.merged_dir


def main() -> None:
    merged_dir = train(SETTINGS)
    print(f"\nmerged student written to {merged_dir.resolve()}")


if __name__ == "__main__":
    main()
