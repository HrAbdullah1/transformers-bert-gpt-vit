# Transformers for Text and Vision: BERT, GPT‑2 and ViT

Hands-on comparison of transformer models with Hugging Face and PyTorch:

**Part 1: SMS spam detection** with four strategies:
zero-shot NLI (BART‑MNLI), full **BERT fine-tuning**, few-shot BERT, and prompting a generative model (**GPT‑2**)

**Part 2: Image classification** with a pretrained **Vision Transformer (ViT)** compared against a small CNN on MNIST

| Approach | Data used for training | Result |
|---|---|---:|
| Zero-shot BART‑MNLI | none | 67% acc · spam F1 0.19 |
| **Fine-tuned BERT‑base** | 3,900 SMS | **99.2% acc · spam F1 0.97** |
| ViT‑B/16 (fine-tuned 1 epoch) | 60K MNIST | 97.4% |
| Small CNN (1 epoch) | 60K MNIST | **98.4%** |

> Assignment for **EMAI-641 Deep Learning**, Professional Master in Artificial Intelligence, King Abdulaziz University (Fall 2025).

<p align="center">
  <img src="images/zero_shot_bart_cm.png" width="300">
  <img src="images/bert_finetuned_cm.png" width="300">
  <br><em>Zero-shot (left) vs fine-tuned BERT (right) on the same 836 test messages</em>
</p>

---

## Part 1: SMS spam detection

**Data:** [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset), 5,572 messages (13% spam). Stratified 70/15/15 split → 3,900 / 836 / 836.

### 1. Zero-shot classification (no training)
`facebook/bart-large-mnli` through the `zero-shot-classification` pipeline, with candidate labels `["spam", "ham"]`.
**Result:** 67% accuracy, but spam F1 of only **0.19**. A generic NLI model has no idea what "spam" means for SMS, so it labels many normal messages as spam and misses most real spam.

### 2. Full fine-tuning of BERT
`bert-base-uncased` + classification head, max length 128, lr 2e‑5, 2 epochs with the Hugging Face `Trainer`.
**Result:** **99.2% accuracy, F1 0.969** on the spam class. Fine-tuning turns a weak baseline into a near-perfect classifier in about 90 seconds on a GPU.

### 3. Few-shot BERT (20 examples)
Training on 20 randomly sampled labeled messages for 5 epochs reached 98.2% test accuracy.
> ⚠️ **Caveat:** this step kept training the *already fine-tuned* model from step 2, so the score mostly reflects step 2. A true few-shot result needs a fresh `bert-base-uncased` checkpoint.

### 4. Generative model prompting (GPT‑2)
Built zero-shot and few-shot prompts (e.g. three labeled example messages, then the target SMS) and parsed GPT‑2's completion.
> ⚠️ **Lesson learned:** the parser searched the *whole decoded output*, which includes the prompt itself, and the prompt contains the word "spam". As a result, every message was classified as spam. The fix is to decode only the newly generated tokens (`outputs[0][inputs.input_ids.shape[1]:]`). Small base models like GPT‑2 also don't follow instructions well. An instruction-tuned model would be a fairer test.

---

## Part 2: Vision Transformer vs CNN

**Data:** MNIST handwritten digits (60K train / 10K test).

| Model | Setup | Params | Test accuracy |
|---|---|---:|---:|
| **ViT‑B/16** (`google/vit-base-patch16-224`, ImageNet-21k pretrained) | grayscale → 3 channels, resized to 224×224, new 10-class head, Adam lr 2e‑5, 1 epoch | ~86M | 97.4% |
| **Small CNN** | 2 × [Conv → ReLU → MaxPool] → FC 128 → 10, Adam lr 1e‑3, 1 epoch | ~0.4M | **98.4%** |

**Takeaway:** on small, simple, low-resolution images, a tiny CNN beats a 200× larger transformer. The CNN's built-in assumptions (locality, translation invariance) match the task, while ViT has to upscale 28×28 digits to 224×224 to reuse its pretrained patch embeddings. ViTs shine on large, complex datasets and with more fine-tuning.

---

## Project structure

```
transformers-bert-gpt-vit/
├── notebooks/transformers_bert_gpt_vit.ipynb
├── images/
├── requirements.txt
└── README.md
```

## How to run

Designed for **Google Colab with a GPU**:
```bash
pip install -r requirements.txt
```
Open the notebook and run all cells. The SMS dataset downloads via `kagglehub` and MNIST via `torchvision`.

## Tech stack

Python · PyTorch · Hugging Face Transformers & Datasets · BERT · BART · GPT‑2 · ViT · scikit‑learn · torchvision
