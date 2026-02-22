import os
import gc
import torch
import logging
import argparse
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    pipeline,
)
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from trl import DPOTrainer

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class DPOConfig(transformers.TrainingArguments):
    """
    Arguments related to the DPO training process itself.
    """
    beta: Optional[float] = field(
        default=0.1,
        metadata={"help": "The beta factor in DPO loss. Higher beta means less divergence from the initial policy."},
    )
    hub_model_revision: Optional[str] = field(
        default="main",
        metadata={"help": ("The Hub model branch to push the model to.")},
    )
    logging_first_step: bool = field(
        default=True,
        metadata={"help": ("Whether to log and evaluate the first global_step or not.")},
    )
    max_prompt_length: Optional[int] = field(
        default=1024,
        metadata={"help": ("For DPO, the maximum length of the prompt to use for conditioning the model.")},
    )
    max_length: Optional[int] = field(
        default=1536,
        metadata={"help": ("Used by TRL for reward model training, which tries to read this parameter in init.")},
    )
    optim: Optional[str] = field(default="paged_adamw_32bit")
    remove_unused_columns: bool = field(default=False)


def format_message(role: str, content: str, tokenizer: AutoTokenizer, add_generation_prompt: bool = False) -> str:
    """Formats a single message using the tokenizer's chat template."""
    if content:
        message = {"role": role, "content": content}
        return tokenizer.apply_chat_template([message], tokenize=False, add_generation_prompt=add_generation_prompt)
    return ""

def format_prompt_into_chatml(row_sample: Dict[str, Any], tokenizer: AutoTokenizer) -> Dict[str, str]:
    """Formats a dataset row into ChatML format required for DPOTrainer."""
    required_keys = ['system', 'question', 'chosen', 'rejected']
    for key in required_keys:
        if key not in row_sample:
            raise ValueError(f"Key '{key}' missing in row sample")

    system = format_message("system", row_sample['system'], tokenizer)
    prompt = format_message("user", row_sample['question'], tokenizer, add_generation_prompt=True)
    chosen = row_sample['chosen'] + "\n"
    rejected = row_sample['rejected'] + "\n"

    return {
        "prompt": system + prompt,
        "chosen": chosen,
        "rejected": rejected,
    }

def load_and_format_dataset(dataset_name: str, tokenizer: AutoTokenizer) -> Any:
    """Loads and formats the dataset for DPO."""
    logger.info(f"Loading dataset: {dataset_name}")
    dataset = load_dataset(dataset_name)['train']
    original_columns = dataset.column_names

    logger.info("Formatting dataset into ChatML...")
    dataset = dataset.map(
        lambda x: format_prompt_into_chatml(x, tokenizer),
        remove_columns=original_columns
    )
    logger.info("Dataset formatted successfully.")
    return dataset

def train_model(args: argparse.Namespace) -> None:
    """Main function to train and finetune the model using DPO."""
    logger.info(f"Initializing tokenizer for model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dataset = load_and_format_dataset(args.dataset_name, tokenizer)

    logger.info(f"Loading base model: {args.base_model} (load_in_4bit=True)")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        load_in_4bit=True,
        device_map="auto"
    )
    model.config.use_cache = False

    logger.info("Loading reference model for DPO...")
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        load_in_4bit=True,
        device_map="auto"
    )

    peft_config = LoraConfig(
        r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=['k_proj', 'gate_proj', 'v_proj', 'up_proj', 'q_proj', 'o_proj', 'down_proj']
    )

    training_args = DPOConfig(
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        learning_rate=args.learning_rate,
        lr_scheduler_type="linear",
        max_steps=args.max_steps,
        save_strategy="no",
        logging_steps=1,
        output_dir=args.new_model_name,
        optim="paged_adamw_32bit",
        warmup_steps=100,
        fp16=True,
    )

    logger.info("Initializing DPOTrainer...")
    dpo_trainer = DPOTrainer(
        model,
        ref_model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=peft_config,
        beta=0.1,
        max_prompt_length=1024,
        max_length=1536,
    )

    logger.info("Starting training...")
    dpo_trainer.train()

    logger.info("Training complete. Saving intermediate adapter checkpoint...")
    final_checkpoint_dir = f"{args.new_model_name}_adapter"
    dpo_trainer.model.save_pretrained(final_checkpoint_dir)
    tokenizer.save_pretrained(final_checkpoint_dir)

    logger.info("Cleaning up memory to prepare for merge...")
    del dpo_trainer, model, ref_model
    gc.collect()
    torch.cuda.empty_cache()

    logger.info("Reloading base model in FP16 for merging...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        return_dict=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    logger.info("Merging base model with adapter...")
    model = PeftModel.from_pretrained(base_model, final_checkpoint_dir)
    model = model.merge_and_unload()

    logger.info(f"Saving fully merged model to {args.new_model_name}")
    model.save_pretrained(args.new_model_name)
    tokenizer.save_pretrained(args.new_model_name)
    logger.info("Model saving complete!")


def run_inference(model_path: str, user_prompt: str) -> None:
    """Runs a quick inference test on the finished model."""
    logger.info(f"Loading model for inference from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    message = [
        {"role": "system", "content": "You are a friendly AI chatbot."},
        {"role": "user", "content": user_prompt}
    ]
    
    prompt = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)

    chat_pipeline = pipeline(
        "text-generation",
        model=model_path,
        tokenizer=tokenizer,
        device_map="auto"
    )

    logger.info("Generating response...")
    sequences = chat_pipeline(
        prompt,
        do_sample=True,
        temperature=0.8,
        top_p=0.8,
        num_return_sequences=1,
        max_length=250,
    )

    print("\n--- Model Response ---")
    print(sequences[0]['generated_text'])
    print("----------------------\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Mistral-7b using Direct Preference Optimization (DPO).")
    
    parser.add_argument("--base_model", type=str, default="teknium/OpenHermes-2.5-Mistral-7B", help="HuggingFace model ID for the base model.")
    parser.add_argument("--dataset_name", type=str, default="Intel/orca_dpo_pairs", help="HuggingFace dataset ID for DPO pairs.")
    parser.add_argument("--new_model_name", type=str, default="OpenHermes-2.5-Mistral-7B-DPO-Math", help="Output directory/name for the newly trained model.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=1, help="Training batch size per device.")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate.")
    parser.add_argument("--max_steps", type=int, default=200, help="Maximum number of training steps.")
    parser.add_argument("--inference_only", action="store_true", help="If set, skips training and only runs inference with the specified new_model_name.")
    parser.add_argument("--inference_prompt", type=str, default="Plan a holiday for the summer in Europe?", help="Prompt to test during inference.")

    args = parser.parse_args()

    if not args.inference_only:
        train_model(args)
    
    if os.path.exists(args.new_model_name):
        run_inference(args.new_model_name, args.inference_prompt)
    else:
        logger.warning(f"Skipping inference as model directory '{args.new_model_name}' was not found.")
