"""Local-first evaluation script for LoRA adapter on LLaMA 3.

This script:
- Checks for local adapter weights (default: `./adapter`) and falls back to base model if not found.
- Evaluates the model on both custom sanity prompts and dynamic dataset splits.
- Computes advanced performance and alignment metrics (Speed, Latency, ROUGE-L overlap, Keyword match, Hallucinations).
- Saves structured evaluation outputs to `eval_results.json`.

Typical usage:
    $ python scripts/eval_adapter.py --adapter_path ./adapter --eval_samples 10
    OR
    $ make eval
"""

import argparse
import json
import os
import re
import time
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel

# Global list of terms flagged as potential hallucinations/drift
HALLUCINATION_TERMS = [
    "quantum",
    "quanta",
    "loosely-attached",
    "rationalization",
    "gpt-3",
    "chatgpt api",
    "chatgpt",
    "openai",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned LoRA adapter on LLaMA 3.")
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
        help="Base model identifier if adapter is missing or to evaluate base model.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="vicgalle/alpaca-gpt4",
        help="Dataset name for loading dynamic evaluation samples.",
    )
    parser.add_argument(
        "--dataset_split",
        type=str,
        default="train",
        help="Split of the dataset to load.",
    )
    parser.add_argument(
        "--eval_samples",
        type=int,
        default=5,
        help="Number of dynamic dataset samples to evaluate on.",
    )
    return parser.parse_args()


def lcs(x, y):
    """Calculates the Longest Common Subsequence between two token lists."""
    m, n = len(x), len(y)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i - 1] == y[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def compute_rouge_l(reference: str, candidate: str) -> float:
    """Computes ROUGE-L F1 score based on LCS of words."""
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()
    if not ref_tokens or not cand_tokens:
        return 0.0
    lcs_val = lcs(ref_tokens, cand_tokens)
    r_lcs = lcs_val / len(ref_tokens)
    p_lcs = lcs_val / len(cand_tokens)
    if r_lcs + p_lcs == 0:
        return 0.0
    return (2 * r_lcs * p_lcs) / (r_lcs + p_lcs)


def format_prompt(instruction: str, input_text: str = "") -> str:
    """Formats an Alpaca-style prompt."""
    if input_text and input_text.strip():
        return (
            "Below is an instruction that describes a task, paired with an input that "
            "provides further context. Write a response that appropriately completes "
            "the request.\n\n"
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n### Response:\n"
        )
    else:
        return (
            "Below is an instruction that describes a task. Write a response that "
            "appropriately completes the request.\n\n"
            f"### Instruction:\n{instruction}\n\n### Response:\n"
        )


def check_hallucination(text: str, strict_terms=None) -> bool:
    """Returns True if the output text contains any hallucination triggers."""
    strict_terms = strict_terms or []
    normalized_text = text.lower()
    for term in strict_terms + HALLUCINATION_TERMS:
        if term.lower() in normalized_text:
            return True
    return False


def main():
    args = parse_args()

    # Determine what model to load
    model_to_load = args.base_model
    is_adapter_loaded = False
    if os.path.exists(args.adapter_path) and os.path.isdir(args.adapter_path):
        if os.path.exists(os.path.join(args.adapter_path, "adapter_config.json")):
            model_to_load = args.adapter_path
            is_adapter_loaded = True

    print(f"🤖 Loading model: {model_to_load}")
    if is_adapter_loaded:
        print(f"⚡ Loading with custom LoRA adapter from {args.adapter_path}")
    else:
        print(f"⚠️ Local adapter not found or invalid at {args.adapter_path}. Evaluating base model instead.")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_to_load,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    
    # Enable native inference acceleration
    FastLanguageModel.for_inference(model)

    # 1. Load custom evaluation prompts (Static Sanity Checks)
    static_eval_suite = [
        {
            "instruction": "Explain the concept of transformer models in deep learning.",
            "input": "Describe how transformers differ from RNNs and why they're effective for language tasks.",
            "expected_keywords": ["self-attention", "parallel", "rnn", "context", "sequence"],
            "reference": "Transformer models are based on the self-attention mechanism, allowing parallel processing of sequence inputs unlike sequential RNNs, which makes them highly effective at capturing long-range context.",
        },
        {
            "instruction": "List three advantages of using LLaMA 3 models over traditional language models.",
            "input": "Focus on improvements in efficiency, accuracy, and scalability.",
            "expected_keywords": ["efficient", "accurate", "scalable", "context", "parameter"],
            "reference": "LLaMA 3 models feature improved training efficiency, higher semantic accuracy, and better scalability with smaller parameter counts and optimized tokenization.",
        },
        {
            "instruction": "Write a tweet that explains QLoRA in simple terms to beginners.",
            "input": "Target AI enthusiasts who are new to fine-tuning techniques.",
            "expected_keywords": ["4-bit", "quantized", "lora", "efficient", "memory"],
            "strict_hallucination_terms": [
                "quantized linear regression",
                "quantized regression",
                "quantum loosely-attached rationalization",
            ],
            "reference": "QLoRA is a breakthrough fine-tuning method that lets you update huge AI models on a single GPU using 4-bit quantization and LoRA adapters. Quick, cheap, and memory-efficient! #AI",
        },
    ]

    # 2. Load dynamic dataset evaluation prompts
    print(f"📂 Loading dataset for dynamic evaluation: {args.dataset_name}")
    try:
        if args.dataset_name.endswith(".json") or args.dataset_name.endswith(".jsonl"):
            dataset_dict = load_dataset("json", data_files=args.dataset_name)
            dataset = dataset_dict[args.dataset_split]
        else:
            dataset_dict = load_dataset(args.dataset_name)
            dataset = dataset_dict[args.dataset_split]
        
        dynamic_suite = []
        # Sample test cases
        selected_samples = dataset.shuffle(seed=42).select(range(min(args.eval_samples, len(dataset))))
        for item in selected_samples:
            dynamic_suite.append({
                "instruction": item.get("instruction", ""),
                "input": item.get("input", ""),
                "reference": item.get("output", ""),
                "expected_keywords": [w.lower() for w in item.get("instruction", "").split() if len(w) > 4][:5]
            })
        print(f"✅ Loaded {len(dynamic_suite)} dynamic evaluation examples from dataset.")
    except Exception as e:
        print(f"⚠️ Failed to load evaluation dataset: {e}. Falling back to static suite only.")
        dynamic_suite = []

    eval_suite = static_eval_suite + dynamic_suite
    results = []
    
    print("\n📊 Starting Evaluation Pipeline...")
    print("-" * 60)

    total_latency = 0
    total_tokens = 0
    total_rouge_l = 0
    hallucination_count = 0
    keyword_match_ratio_sum = 0

    for idx, ex in enumerate(eval_suite):
        prompt = format_prompt(ex["instruction"], ex["input"])
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda" if torch.cuda.is_available() else "cpu")
        
        start_time = time.time()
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
        latency = time.time() - start_time
        
        # Decode the output (strip out prompt)
        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        
        # Calculate tokens & speed
        num_tokens = len(generated_ids)
        tokens_per_sec = num_tokens / latency if latency > 0 else 0
        
        total_latency += latency
        total_tokens += num_tokens

        # Clean responses of any remaining instruction formatting
        response_clean = re.split(r"###\s|Instruction:|Response:", response)[0].strip()

        # Keyword match calculations
        expected_keywords = ex.get("expected_keywords", [])
        matched_keywords = [kw for kw in expected_keywords if kw.lower() in response_clean.lower()]
        keyword_ratio = len(matched_keywords) / len(expected_keywords) if expected_keywords else 1.0
        keyword_match_ratio_sum += keyword_ratio

        # Hallucination checking
        hallucinated = check_hallucination(response_clean, ex.get("strict_hallucination_terms", []))
        if hallucinated:
            hallucination_count += 1

        # ROUGE-L approximation
        rouge_l_score = 0.0
        if ex.get("reference"):
            rouge_l_score = compute_rouge_l(ex["reference"], response_clean)
            total_rouge_l += rouge_l_score

        results.append({
            "id": idx + 1,
            "instruction": ex["instruction"],
            "input": ex["input"],
            "reference": ex.get("reference", ""),
            "generation": response_clean,
            "metrics": {
                "latency_sec": round(latency, 2),
                "num_tokens": num_tokens,
                "tokens_per_sec": round(tokens_per_sec, 2),
                "rouge_l": round(rouge_l_score, 4),
                "keyword_match_ratio": round(keyword_ratio, 2),
                "hallucinated": hallucinated
            }
        })

        print(f"\n📝 Example {idx + 1} | Latency: {latency:.2f}s | Speed: {tokens_per_sec:.2f} tok/s")
        print(f"👉 Instruction: {ex['instruction']}")
        print(f"💬 Generated Response: {response_clean[:180]}...")
        print(f"📏 ROUGE-L: {rouge_l_score:.4f} | Keywords Match: {len(matched_keywords)}/{len(expected_keywords)} | Hallucinated: {hallucinated}")
        print("-" * 50)

    # Calculate global metrics
    avg_latency = total_latency / len(eval_suite) if eval_suite else 0
    avg_speed = total_tokens / total_latency if total_latency > 0 else 0
    avg_rouge = total_rouge_l / len(eval_suite) if eval_suite else 0
    avg_keyword_ratio = keyword_match_ratio_sum / len(eval_suite) if eval_suite else 0
    hallucination_rate = hallucination_count / len(eval_suite) if eval_suite else 0

    summary = {
        "model_evaluated": model_to_load,
        "is_adapter": is_adapter_loaded,
        "total_evaluated": len(eval_suite),
        "avg_latency_sec": round(avg_latency, 2),
        "avg_tokens_per_sec": round(avg_speed, 2),
        "avg_rouge_l": round(avg_rouge, 4),
        "avg_keyword_match_ratio": round(avg_keyword_ratio, 2),
        "hallucination_rate": round(hallucination_rate, 2)
    }

    output_data = {
        "summary": summary,
        "results": results
    }

    # Save to eval_results.json
    with open("eval_results.json", "w") as f:
        json.dump(output_data, f, indent=2)

    # Print Premium Summary Table
    print("\n" + "="*60)
    print("🏆 EVALUATION SUMMARY REPORT")
    print("="*60)
    print(f"Model Evaluated:        {summary['model_evaluated']}")
    print(f"LoRA Adapter Loaded:    {'Yes' if summary['is_adapter'] else 'No'}")
    print(f"Total Test Cases:       {summary['total_evaluated']}")
    print(f"Average Latency:        {summary['avg_latency_sec']} seconds")
    print(f"Average Generation Speed: {summary['avg_tokens_per_sec']} tokens/sec")
    print(f"Average ROUGE-L Score:  {summary['avg_rouge_l']:.4f}")
    print(f"Keyword Recall Ratio:   {summary['avg_keyword_match_ratio']*100:.1f}%")
    print(f"Hallucination Rate:     {summary['hallucination_rate']*100:.1f}%")
    print("="*60)
    print("📝 Full results saved to `eval_results.json`.\n")


if __name__ == "__main__":
    main()
