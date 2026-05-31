# LLaMA 3 8B QLoRA Pipeline (Unsloth + FastAPI + W&B)

Memory-efficient 4-bit QLoRA fine-tuning, local-first evaluation, and deployment pipeline for LLaMA 3 8B using Unsloth, FastAPI, and Weights & Biases.

<p align="center">
  <a href="https://github.com/Cre4T3Tiv3/unsloth-llama3-alpaca-lora" target="_blank">
    <img src="https://raw.githubusercontent.com/Cre4T3Tiv3/unsloth-llama3-alpaca-lora/main/docs/assets/unsloth_llama3_alpaca_lora_latest_v0.1.0.png" alt="Unsloth LLaMA 3 Alpaca LoRA" width="640"/>
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/Cre4T3Tiv3/unsloth-llama3-alpaca-lora">
    <img src="https://img.shields.io/badge/HF_Model-Available-blue?logo=huggingface" alt="HF Model">
  </a>
  <a href="https://github.com/Cre4T3Tiv3/unsloth-llama3-alpaca-lora/blob/main/LICENSE">
    <img src="https://img.shields.io/github/license/Cre4T3Tiv3/unsloth-llama3-alpaca-lora" alt="License">
  </a>
  <a href="https://bytestacklabs.com">
    <img src="https://img.shields.io/badge/Made%20by-ByteStack%20Labs-2ea44f" alt="ByteStack Labs">
  </a>
</p>

---

## 🚀 Key Features

*   **Configurable Dataset Pipeline:** Fine-tune LLaMA 3 8B using any dataset on Hugging Face (defaulting to the high-quality `vicgalle/alpaca-gpt4` dataset) or a local JSON/JSONL file.
*   **Robust Local-First Evaluation:** Evaluate locally trained adapters or base models directly. Metrics computed in pure Python include ROUGE-L overlap, generation speed (tokens/sec), latency, keyword recall, and hallucination checks.
*   **FastAPI Inference Server:** Expose the model through raw token-generation and OpenAI-compatible `/v1/chat/completions` API endpoints (supporting real-time SSE streaming).
*   **Premium Web UI Chat Playground:** Access a dark-themed glassmorphic interactive chatbot interface directly in your browser.
*   **Weights & Biases Integration:** Log training configurations, losses, parameters, and system metrics seamlessly to your W&B dashboard.
*   **Native Unsloth Acceleration:** Harness Unsloth's 2x faster training and inference speedups on CUDA-enabled GPUs.

---

## 🛠️ Installation & Setup

Ensure you have a CUDA-enabled GPU (12GB+ VRAM recommended for training, 8GB+ for serving) and Python >= 3.10 installed.

```bash
# Clone the repository (if not already local)
cd Llama3-lora

# Install project and dependencies into a local virtual environment (.venv)
make install
```

To configure environment variables (e.g. Hugging Face and Weights & Biases), copy or create a `.env` file in the root directory:
```bash
HUGGINGFACE_TOKEN=your_hf_token_here
WANDB_API_KEY=your_wandb_api_key_here
```

---

## 🏋️ 1. Fine-Tuning (Training)

Fine-tune the model using `scripts/train_adapter.py`. The training script supports CLI parameters for total customization:

```bash
# Run training with default configurations (vicgalle/alpaca-gpt4)
make train

# Run custom training with W&B tracking and a different dataset size
.venv/bin/python scripts/train_adapter.py --dataset_num_samples 1000 --epochs 2 --wandb
```

### Training CLI Arguments

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model_name` | `str` | `unsloth/llama-3-8b-bnb-4bit` | Hugging Face base model path |
| `--dataset_name` | `str` | `vicgalle/alpaca-gpt4` | HF dataset name OR path to a local JSON/JSONL dataset |
| `--dataset_split` | `str` | `train` | Split of the dataset to load |
| `--dataset_num_samples` | `int` | `2000` | Number of instruction samples to train on |
| `--output_dir` | `str` | `./adapter` | Output directory for saved adapter weights |
| `--epochs` | `int` | `3` | Number of training epochs |
| `--batch_size` | `int` | `2` | Training batch size per device |
| `--learning_rate` | `float` | `2e-4` | Learning rate |
| `--wandb` | `flag` | `False` | Toggles Weights & Biases experiment tracking |
| `--wandb_project` | `str` | `unsloth-llama3-alpaca-lora` | W&B project name |

---

## 📊 2. Evaluation Pipeline

The evaluation pipeline (`scripts/eval_adapter.py`) runs local-first. It searches for `./adapter` in your directory. If found, it evaluates your trained weights; otherwise, it falls back to the base model so you can benchmark performance before and after training.

```bash
# Run evaluation
make eval

# Evaluate on a custom dataset split
.venv/bin/python scripts/eval_adapter.py --dataset_name vicgalle/alpaca-gpt4 --eval_samples 10
```

### Evaluation Output Metrics
Evaluation results are printed in a clean CLI report and stored in `eval_results.json`:
*   **Average Latency (sec):** Time elapsed to return the full response.
*   **Average Generation Speed (tokens/sec):** Tokens processed per second.
*   **ROUGE-L Score:** Word-level Longest Common Subsequence overlap against reference output.
*   **Keyword Recall Ratio:** Percentage of target keywords successfully generated.
*   **Hallucination Rate:** Flagging percentage of outputs triggering prohibited terms (e.g. "quantum loosely-attached rationalization", references to OpenAI, etc.).

---

## 🔌 3. FastAPI Inference Serving & Web Chat UI

Expose the trained LLaMA 3 model to external applications or interact with it via the gorgeous built-in chat UI playground.

```bash
# Start the FastAPI server
make serve
```
By default, the server spins up at `http://localhost:8000`.

### Web Chat Playground (`http://localhost:8000/`)
Open `http://localhost:8000/` in any browser to access the interactive dashboard.
*   **Frosted glass UI:** Cyberpunk dark/neon violet dashboard.
*   **Sidebar Parameters:** Adjust Temperature, Max New Tokens, Top P, and System Prompt on the fly.
*   **Real-time Performance Metrics:** Every message displays generation latency, token speed (tokens/sec), and token count.
*   **Streaming outputs:** Responses stream token-by-token using SSE.

### Server Endpoints

#### 1. Server Health Check
*   **URL:** `GET /health` (or `GET /status`)
*   **Response:**
    ```json
    {
      "status": "healthy",
      "model_loaded": "./adapter",
      "is_adapter": true,
      "device": "cuda"
    }
    ```

#### 2. Raw Generation
*   **URL:** `POST /generate`
*   **Payload:**
    ```json
    {
      "prompt": "### Instruction:\\nWhat is QLoRA?\\n\\n### Response:\\n",
      "temperature": 0.7,
      "max_tokens": 128
    }
    ```

#### 3. OpenAI-Compatible Chat Completions
*   **URL:** `POST /v1/chat/completions`
*   **Payload (non-streaming):**
    ```json
    {
      "model": "llama-3-8b-lora",
      "messages": [
        { "role": "system", "content": "You are a concise assistant." },
        { "role": "user", "content": "Explain training in one sentence." }
      ],
      "temperature": 0.7,
      "stream": false
    }
    ```
*   **Payload (streaming):** set `"stream": true` to receive `text/event-stream` chunks.

---

## 💻 4. CLI Inference Quickstart

To run quick command-line queries against your model:

```bash
# Run local inference on default prompt
make run

# Query the model with a custom prompt
.venv/bin/python scripts/inference_example.py --prompt "Explain backpropagation."
```

---

## 🧹 Housekeeping

Remove temporary logs, cache folders, and adapter files:
```bash
make clean
```

---

## 📄 License

This project is licensed under the Apache-2.0 License. See the [LICENSE](LICENSE) file for details.
