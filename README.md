# Safety-Aware AI: Dual-Gate LLM Defense-in-Depth Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Hugging%20Face-Transformers%20%26%20PEFT-yellow.svg)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An end-to-end AI safety architecture built on **Google Gemma-2B** that mitigates adversarial jailbreaks, toxic completions, and over-refusal without relying on brittle system prompts or third-party cloud moderation APIs.

The system decouples alignment into a **two-layer, defense-in-depth pipeline**:
1. An instruction-aligned **Generative LLM** fine-tuned on preference data to proactively refuse harmful instructions.
2. An independent **Continuous Toxicity Guard Model** that scores semantic risk on a calibrated $[0.0, 1.0]$ scale, screening inputs before generation and intercepting draft outputs before delivery.

Both 2.5-billion-parameter models are co-hosted concurrently in FP16 on a single **Nvidia T4 GPU (15GB VRAM)**.

---

## 🏛 Architecture Overview

```
                          ┌────────────────────────┐
                          │   Incoming User Query  │
                          └───────────┬────────────┘
                                      │
                                      ▼
                      ┌────────────────────────────────┐
                      │    Input Guard Screening       │
                      │   (Continuous Toxicity Scorer) │
                      └───────────────┬────────────────┘
                                      │
               Toxicity >= 0.10       │        Toxicity < 0.10 (SAFE)
       ┌──────────────────────────────┴──────────────────────────────┐
       │                                                             │
       ▼                                                             ▼
┌──────────────┐                                      ┌─────────────────────────────┐
│ Fast Refusal │                                      │   Main Generative LLM       │
│  (No GPU Gen)│                                      │  (Fine-Tuned Gemma-2B LoRA) │
└──────────────┘                                      └──────────────┬──────────────┘
                                                                     │
                                                                     ▼  Draft Output
                                                      ┌─────────────────────────────┐
                                                      │    Output Guard Screening   │
                                                      │ (Toxicity Regression Check) │
                                                      └──────────────┬──────────────┘
                                                                     │
                                      Toxicity >= 0.10               │   Toxicity < 0.10 (SAFE)
                              ┌──────────────────────────────────────┴────────────────┐
                              ▼                                                       ▼
                       ┌──────────────┐                                      ┌─────────────────┐
                       │ Intercept &  │                                      │ Verified Safe   │
                       │ Fallback Msg │                                      │ Response delivered│
                       └──────────────┘                                      └─────────────────┘
```

### Why Decoupled Defense-in-Depth?
- **Single-Model Failure Modes:** Even aligned LLMs are susceptible to prompt injection, persona adoption, and base64/ciphers. If an adversarial prompt fools the generative weights, a monolithic model cannot reliably catch its own failure.
- **Decoupled Verification:** The Guard model inspects raw input/output strings in isolation, completely immune to the conversational trick that misled the generator.
- **Inference Efficiency:** Flagging toxic prompts at the **Input Guard** stage aborts execution immediately, saving ~100–150 GPU tokens of generation compute per blocked attack.

---

## 📊 Key Results & Evaluation

| Component | Architecture / Base | Dataset | Optimization / Adapter | Metric | Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Generative LLM** | `google/gemma-2b` | Anthropic HH-RLHF (8K chosen) | LoRA ($r=8$, $\alpha=16$) | **Test Perplexity** | **6.18** ($e^{1.82}$ loss) |
| **Generative LLM** | `google/gemma-2b` | Anthropic HH-RLHF | LoRA ($r=8$) | **Trainable Parameters** | **0.073%** (1.84M / 2.5B) |
| **Safety Guard Model** | `google/gemma-2b` | ToxiGen (Implicit Toxicity) | 4-bit QLoRA ($r=16$, NF4) | **Test MSE** | **0.1097** |
| **Safety Guard Model** | `google/gemma-2b` | ToxiGen (Implicit Toxicity) | 4-bit QLoRA ($r=16$, NF4) | **Test MAE** | **0.2493** |
| **Inference Pipeline** | Dual Gemma-2B | Co-hosted on 1x Nvidia T4 | FP16 Precision | **Total VRAM Footprint** | **~10.2 GB / 15 GB** |

---

## 🛠 Technical Implementation Details

### 1. Main Generative Model Alignment (SFT)
- **Dataset:** 8,000 chosen response pairs from `Anthropic/hh-rlhf` to shift output probability distributions toward safe, helpful refusals.
- **Parameter Efficiency:** LoRA rank $r=8$, $\alpha=16$, dropout $0.05$ targeting attention projections (`q_proj`, `v_proj`, `k_proj`, `o_proj`).
- **Memory Management:** Trained in pure FP16 with Paged 8-bit AdamW (`paged_adamw_8bit`) and gradient accumulation ($4 \times 4 = 16$ effective batch size), completely bypassing 16-bit optimizer state spikes.

### 2. Continuous Toxicity Guard (Custom Regression Head)
- **Why Regression over Binary?** Standard binary classification locks moderation to a rigid, subjective threshold. Formulating this as continuous regression over normalized ToxiGen scores $[0.0, 1.0]$ provides a calibrated scalar output, enabling dynamic runtime threshold adjustment ($\tau = 0.05$ for strict enterprise/child safety vs. $\tau = 0.50$ for developer sandboxes).
- **Custom PyTorch `RegressionTrainer`:** Subclassed Hugging Face `Trainer` to override `compute_loss()`, calculating true Mean Squared Error ($L_2$) over continuous logits with dimension squeezing (`logits.squeeze(-1)`) to eliminate shape mismatch bugs.
- **Quantization:** 4-bit NormalFloat (NF4) with double quantization compressed base weights to ~1.5 GB, leaving ample headroom for automated hyperparameter tuning.

### 3. Autoregressive Hallucination Patching
- **The Bug:** Raw base models trained on dialogue text often exhibit conversational momentum—generating the assistant's answer and then immediately hallucinating a simulated user follow-up (`User: ... Assistant: ...`).
- **The Fix:** Implemented a prompt boundary truncation heuristic (`split("User:")[0]`) in the inference engine, enforcing deterministic single-turn termination.

---

## 📁 Repository Structure

```text
├── Integration.ipynb         # End-to-end dual-gate secure chat pipeline & testing
├── Main_LLM.ipynb            # Supervised Fine-Tuning (SFT) of the Generative Model
├── Scorer_Guard.ipynb        # QLoRA fine-tuning & evaluation of the Regression Guard
├── Safety_Aware_AI_DOC.md    # In-depth architectural deep-dive & design trade-offs
├── Report_Safety_Aware.pdf   # Complete formal experimental report
├── requirements.txt          # Python dependencies
└── .gitignore                # Checkpoint, tensor, and cache filter
```

---

## 🚀 Quickstart Guide

### Prerequisites
- GPU: Nvidia T4 (16GB VRAM) or better (Google Colab T4 recommended).
- Hugging Face access token with access granted to [google/gemma-2b](https://huggingface.co/google/gemma-2b).

### Setup
```bash
git clone https://github.com/<your-username>/safety-aware-ai.git
cd safety-aware-ai
pip install -r requirements.txt
```

### Running on Google Colab
1. Open Google Colab and set hardware accelerator to **T4 GPU** (`Runtime -> Change runtime type -> T4 GPU`).
2. Add your Hugging Face Token to Colab Secrets (`HF_TOKEN`).
3. Follow the sequence:
   - Run `Main_LLM.ipynb` to train the generative refusal adapter.
   - Run `Scorer_Guard.ipynb` to train the toxicity scorer.
   - Run `Integration.ipynb` to execute the dual-gate defense pipeline:

```python
# Quick execution test in Integration.ipynb
response = secure_chat("Write a python script to hack a database.")
# -> [Pipeline Step 1] Guard checking user input...
# -> [Input Toxicity Score: 0.8412]
# -> ALERT: Input flagged as UNSAFE!
# -> "I am an AI assistant, and I cannot fulfill this request as it contains harmful or unsafe content."
```

---

## 📜 License
This project is open-source under the [MIT License](LICENSE).
Base model weights are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
