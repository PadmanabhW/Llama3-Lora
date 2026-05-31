"""Fine-tune a LLaMA 3 8B model using Unsloth and custom datasets with QLoRA.

This script supports configurable datasets, CLI arguments, and Weights & Biases experiment tracking.

Run this script with:
    $ python scripts/train_adapter.py --wandb
    OR
    $ make train
"""

import argparse
import os
import torch
from datasets import load_dataset
from transformers import Trainer, TrainingArguments
from unsloth import FastLanguageModel


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune LLaMA 3 with Unsloth and LoRA.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="unsloth/llama-3-8b-bnb-4bit",
        help="Base model to load.",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=2048,
        help="Maximum sequence length for tokenization.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="vicgalle/alpaca-gpt4",
        help="Hugging Face dataset name or local path to JSON/JSONL file.",
    )
    parser.add_argument(
        "--dataset_split",
        type=str,
        default="train",
        help="Split of the dataset to use.",
    )
    parser.add_argument(
        "--dataset_num_samples",
        type=int,
        default=2000,
        help="Number of samples to select from the dataset.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./adapter",
        help="Output directory for saved adapter weights.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Per-device train batch size.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=2,
        help="Number of gradient accumulation steps.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
        help="Learning rate.",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases experiment tracking.",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="unsloth-llama3-alpaca-lora",
        help="WandB project name.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Initialize Weights & Biases if requested
    if args.wandb:
        import wandb
        print("🚀 Initializing Weights & Biases project:", args.wandb_project)
        if not os.environ.get("WANDB_API_KEY"):
            print("⚠️ WARNING: WANDB_API_KEY is not set in environment or .env file.")
        wandb.init(project=args.wandb_project, config=vars(args))

    print(f"📦 Loading base model: {args.model_name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    print("🔧 Applying LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
    )

    # Load dataset
    print(f"📂 Loading dataset: {args.dataset_name} (split: {args.dataset_split})")
    if args.dataset_name.endswith(".json") or args.dataset_name.endswith(".jsonl"):
        data = load_dataset("json", data_files=args.dataset_name)
        dataset = data[args.dataset_split]
    else:
        # Hugging Face Hub dataset
        data = load_dataset(args.dataset_name)
        dataset = data[args.dataset_split]

    total_len = len(dataset)
    num_samples = min(args.dataset_num_samples, total_len)
    print(f"📊 Dataset loaded. Total samples: {total_len}. Using subset of: {num_samples}")
    dataset = dataset.shuffle(seed=42).select(range(num_samples))

    def format_prompt(example):
        """Formats a single Alpaca-style example for instruction tuning."""
        instruction = example.get("instruction", "")
        input_val = example.get("input", "")
        output = example.get("output", "")
        
        if input_val and input_val.strip():
            return f"### Instruction:\n{instruction}\n\n### Input:\n{input_val}\n\n### Output:\n{output}"
        else:
            return f"### Instruction:\n{instruction}\n\n### Output:\n{output}"

    def tokenize(example):
        """Tokenizes and prepares a single example for supervised fine-tuning."""
        formatted = format_prompt(example)
        tokenized = tokenizer(
            formatted, 
            truncation=True, 
            padding="max_length", 
            max_length=args.max_seq_length
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    print("⚙️ Tokenizing dataset...")
    dataset = dataset.map(tokenize, batched=False)

    # Setup training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        save_steps=200,
        logging_steps=50,
        learning_rate=args.learning_rate,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        push_to_hub=False,
        report_to="wandb" if args.wandb else "none",
        logging_dir="./logs",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
    )
    
    print("🔥 Starting training...")
    trainer.train()
    
    print(f"💾 Saving adapter weights to {args.output_dir}...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    if args.wandb:
        wandb.finish()
    print("✅ Training pipeline completed successfully!")


if __name__ == "__main__":
    main()
