# Mistral 7B Fine-Tuning with Direct Preference Optimization (DPO)

This project provides a complete, modularized Python pipeline for fine-tuning the **Mistral-7B** language model using **Direct Preference Optimization (DPO)**. It specifically uses the `teknium/OpenHermes-2.5-Mistral-7B` as a base model and the `Intel/orca_dpo_pairs` dataset.

## Table of Contents
- [Overview](#overview)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)

## Overview

### What is DPO?
Direct Preference Optimization (DPO) is a stable, performant, and computationally lightweight alternative to traditional Reinforcement Learning from Human Feedback (RLHF). Instead of training a separate reward model and optimizing a policy using PPO (Proximal Policy Optimization), DPO re-parameterizes the reward model to directly optimize the language model policy using a simple classification loss.

This repository takes the standard DPO workflow originally provided in a Jupyter Notebook and transitions it into a robust, production-ready Python script that leverages HuggingFace's `peft`, `trl`, and `bitsandbytes`.

- **Base Model**: `teknium/OpenHermes-2.5-Mistral-7B`
- **Dataset**: `Intel/orca_dpo_pairs` (containing pairs of 'chosen' and 'rejected' responses)
- **Techniques Used**: QLoRA (4-bit quantization with LoRA adapters), Gradient Checkpointing, DPO Training.

## Architecture

The following diagram illustrates the flow of data and the components involved in the DPO fine-tuning process.

![DPO Architecture Diagram](./architecture.png)

## Installation

This script requires a CUDA-enabled GPU (preferably 24GB+ VRAM, such as an A10/A100, due to the 7B parameter model and DPO process).

1. Clone or download this repository.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

The primary script is `finetune_mistral_dpo.py`. It is fully parameterized to allow changing models, datasets, and hyperparameters directly from the command line.

### Basic Training

To start the standard training run as defined in the original notebook:

```bash
python finetune_mistral_dpo.py
```

### Advanced Training Configuration

You can override default parameters using CLI arguments:

```bash
python finetune_mistral_dpo.py \
    --base_model "teknium/OpenHermes-2.5-Mistral-7B" \
    --dataset_name "Intel/orca_dpo_pairs" \
    --new_model_name "My-Custom-Mistral-DPO" \
    --epochs 3 \
    --batch_size 2 \
    --learning_rate 2e-5 \
    --max_steps 500
```

### Inference Only

If you have already trained a model and just want to test its generation capabilities:

```bash
python finetune_mistral_dpo.py --inference_only --new_model_name "OpenHermes-2.5-Mistral-7B-DPO-Math" --inference_prompt "Explain Direct Preference Optimization in simple terms."
```

## Project Structure

- `finetune_mistral_dpo.py`: The core modularized Python script for training and inference.
- `requirements.txt`: List of required Python packages and their specific versions.
- `Mistral_7b_FineTuning_with_DPO_Direct_Preference_Optimization.ipynb`: The original proof-of-concept Jupyter notebook.

---

*This codebase was refactored and optimized for ease of use, maintainability, and hardware safety (utilizing `gc` and `torch.cuda.empty_cache()` systematically).*
