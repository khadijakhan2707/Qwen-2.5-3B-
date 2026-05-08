# Fine-tuning Qwen 2.5 3B on GSM8K

Fine-tune **Qwen/Qwen2.5-3B-Instruct** on the **GSM8K** math reasoning dataset using QLoRA (4-bit quantization + LoRA adapters) — runnable on a free Google Colab T4 GPU.

---

## What is this?

This project takes the Qwen 2.5 3B language model and fine-tunes it on GSM8K (Grade School Math 8K), a dataset of ~7,500 grade-school math word problems with step-by-step solutions. The goal is to improve the model's ability to reason through and solve math problems.

**Qwen 2.5 3B** — Open-source LLM by Alibaba with 3 billion parameters, small enough to fine-tune on consumer hardware.

**GSM8K** — A benchmark dataset by OpenAI containing grade-school math word problems, widely used to evaluate reasoning ability.

**QLoRA** — A technique that quantizes the model to 4-bit precision and trains only a small set of adapter weights (~0.15% of total parameters), making fine-tuning feasible on limited hardware.

---

## Requirements

- Google Colab with T4 GPU (free tier works, ~4 hours training time)
- OR a local GPU with 12+ GB VRAM (RTX 3090, 4090, A100, etc.)

---

## Quickstart

### 1. Clone the repo

```bash
git clone https://github.com/your-username/qwen-gsm8k-finetune.git
cd qwen-gsm8k-finetune
```

### 2. Open the notebook

Upload `qwen25_gsm8k_finetune.ipynb` to [Google Colab](https://colab.research.google.com) and set the runtime to **T4 GPU**.

Or install dependencies locally:

```bash
pip install transformers datasets trl peft bitsandbytes accelerate
```

### 3. Run cells top to bottom

Each step is clearly labeled in the notebook.

---

## Notebook Structure

| Step | Description |
|------|-------------|
| Step 1 | Install dependencies |
| Step 2 | Load and format the GSM8K dataset |
| Step 3 | Load Qwen 2.5 3B in 4-bit (QLoRA) |
| Step 4 | Set up LoRA adapters |
| Step 5 | Train the model |
| Step 6 | Save the final model checkpoint |
| Step 7 | Test the fine-tuned model |

---

## Training Config

| Parameter | Value |
|-----------|-------|
| Base model | Qwen/Qwen2.5-3B-Instruct |
| Dataset | gsm8k (main) |
| Quantization | 4-bit NF4 |
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| Target modules | q_proj, v_proj |
| Epochs | 2 |
| Batch size | 2 |
| Gradient accumulation | 4 steps |
| Learning rate | 2e-4 |
| Max sequence length | 512 |
| Precision | bfloat16 |

---

## Example Output

Input:
```
### Question:
Janet's ducks lay 16 eggs per day. She eats 3 for breakfast and bakes 4 into
muffins. She sells the remainder at $2 per egg. How much does she make per day?

### Answer:
```

Expected output:
```
16 - 3 - 4 = 9 eggs remaining
9 x $2 = $18
Janet makes $18 every day at the farmers' market.
```

---

## Resuming from a Checkpoint

If training is interrupted, resume from the last saved checkpoint:

```python
trainer.train(resume_from_checkpoint="./qwen-gsm8k/checkpoint-200")
```

Checkpoints are saved every 200 steps by default to `./qwen-gsm8k/`.

---

## Saving to Google Drive (recommended for Colab)

To avoid losing your model when the Colab session ends:

```python
from google.colab import drive
drive.mount('/content/drive')

trainer.save_model("/content/drive/MyDrive/qwen-gsm8k-final")
tokenizer.save_pretrained("/content/drive/MyDrive/qwen-gsm8k-final")
```

---

## Tech Stack

- [Transformers](https://github.com/huggingface/transformers) — model loading and tokenization
- [TRL](https://github.com/huggingface/trl) — SFTTrainer for supervised fine-tuning
- [PEFT](https://github.com/huggingface/peft) — LoRA adapter setup
- [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes) — 4-bit quantization
- [Datasets](https://github.com/huggingface/datasets) — GSM8K dataset loading

---

## License

This project is released under the MIT License. The Qwen 2.5 model is subject to its own [license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct). The GSM8K dataset is released under the MIT License by OpenAI.
