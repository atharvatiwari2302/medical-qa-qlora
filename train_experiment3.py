"""Experiment 3: QLoRA on 5,000 single-choice MedMCQA questions, 1 epoch.

Cleaned up from the corrected Colab run (padding excluded from the loss).
Needs a GPU.
"""
import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments, default_data_collator)

from common import MODEL_NAME, LETTERS, make_prompt

MAX_LENGTH = 512


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default="outputs/experiment_3")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    data = load_dataset("openlifescienceai/medmcqa", split="train")
    data = data.filter(lambda r: r["choice_type"] == "single" and r["cop"] in (0, 1, 2, 3))
    data = data.shuffle(seed=42).select(range(5000))

    def encode(r):
        prompt = make_prompt(r)
        full = tok(prompt + " " + LETTERS[r["cop"]] + tok.eos_token,
                   truncation=True, max_length=MAX_LENGTH, padding="max_length")
        n = len(tok(prompt, truncation=True, max_length=MAX_LENGTH)["input_ids"])
        # Ignore the prompt and the padding in the loss
        labels = [-100 if i < n or mask == 0 else token
                  for i, (token, mask) in enumerate(
                      zip(full["input_ids"], full["attention_mask"]))]
        return {"input_ids": full["input_ids"],
                "attention_mask": full["attention_mask"], "labels": labels}

    data = data.map(encode, remove_columns=data.column_names)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.config.use_cache = False

    trainer = Trainer(
        model=model, train_dataset=data, data_collator=default_data_collator,
        args=TrainingArguments(
            output_dir=args.output_dir, num_train_epochs=1,
            per_device_train_batch_size=4, gradient_accumulation_steps=2,
            learning_rate=2e-4, logging_steps=50, save_steps=250,
            fp16=True, gradient_checkpointing=True, report_to="none"))
    trainer.train()
    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
