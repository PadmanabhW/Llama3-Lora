"""Simple local inference script for LLaMA 3.

Loads the local adapter weights if available, formats the prompt into Alpaca style, 
runs fast inference via Unsloth, and prints the generated output.

Typical usage:
    $ python scripts/inference_example.py --prompt "What is QLoRA?"
    OR
    $ make run
"""

import argparse
import os
import torch
from unsloth import FastLanguageModel


def parse_args():
    parser = argparse.ArgumentParser(description="Run simple inference on LLaMA 3.")
    parser.add_argument(
        "--adapter_path",
        type=str,
        default="./adapter",
        help="Path to local adapter weights directory.",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="unsloth/llama-3-8b-bnb-4bit",
        help="Base model to load if adapter is not found.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain QLoRA fine-tuning in simple terms.",
        help="The query instruction for the model.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Determine what model to load
    model_to_load = args.base_model
    if os.path.exists(args.adapter_path) and os.path.isdir(args.adapter_path):
        if os.path.exists(os.path.join(args.adapter_path, "adapter_config.json")):
            model_to_load = args.adapter_path
            print(f"💾 Loading local adapter weights from {args.adapter_path}...")

    if model_to_load == args.base_model:
        print(f"⚠️ Local adapter not found at {args.adapter_path}. Using base model: {args.base_model}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_to_load,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    
    # Enable native inference speedup
    FastLanguageModel.for_inference(model)

    # Format into standard Alpaca prompt style
    formatted_prompt = f"### Instruction:\n{args.prompt}\n\n### Response:\n"
    
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n🔥 Generating response...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            use_cache=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_ids = outputs[0][inputs.input_ids.shape[1] :]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    print("\n" + "="*50)
    print(f"💬 Prompt: {args.prompt}")
    print("-"*50)
    print(f"🤖 Response:\n{response}")
    print("="*50 + "\n")


if __name__ == "__main__":
    main()
