"""QLoRA training on MedMCQA + 100k ChatDoctor HealthCareMagic examples.

Reconstructed script: see the README before comparing results.
"""
import argparse
import re

import torch
from datasets import load_dataset, concatenate_datasets
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)
from transformers.trainer_utils import get_last_checkpoint

from common import MODEL_NAME, LETTERS, make_prompt

SEED = 42


def norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def build_data(total):
    med = load_dataset("openlifescienceai/medmcqa")
    held_out = {norm(q) for split in ("validation", "test") for q in med[split]["question"]}

    # Drop training questions that also appear in validation/test (data leakage)
    train = med["train"].filter(lambda r: norm(r["question"]) not in held_out)
    print("MedMCQA leaked rows removed:", len(med["train"]) - len(train))
    mcq = train.map(
        lambda r: {"prompt": make_prompt(r), "answer": " " + LETTERS[r["cop"]]},
        remove_columns=train.column_names)

    chat = load_dataset("lavita/ChatDoctor-HealthCareMagic-100k", split="train")
    chat = chat.shuffle(seed=SEED).select(range(100_000))
    chat = chat.map(
        lambda r: {"prompt": f"Patient: {r['input']}\nDoctor:", "answer": " " + r["output"]},
        remove_columns=chat.column_names)

    data = concatenate_datasets([mcq, chat]).shuffle(seed=SEED)
    return data.select(range(min(total, len(data))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default="outputs/adapter")
    p.add_argument("--samples", type=int, default=250_000)
    p.add_argument("--epochs", type=float, default=2)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    def encode(r):
        prompt = tok(r["prompt"], truncation=True, max_length=320).input_ids
        answer = tok(r["answer"], add_special_tokens=False,
                     truncation=True, max_length=191).input_ids + [tok.eos_token_id]
        return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}

    data = build_data(args.samples)
    data = data.map(encode, remove_columns=data.column_names)

    def collate(batch):
        width = max(len(x["input_ids"]) for x in batch)

        def pad(key, value):
            return torch.tensor([x[key] + [value] * (width - len(x[key])) for x in batch])

        ids = pad("input_ids", tok.pad_token_id)
        mask = torch.tensor([[1] * len(x["input_ids"]) + [0] * (width - len(x["input_ids"]))
                             for x in batch])
        return {"input_ids": ids, "attention_mask": mask, "labels": pad("labels", -100)}

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=bnb, device_map={"": 0})
    model = prepare_model_for_kbit_training(model)
    # r=8 matches the original run; alpha, dropout, target modules are assumed
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))

    trainer = Trainer(
        model=model, train_dataset=data, data_collator=collate,
        args=TrainingArguments(
            output_dir=args.output_dir, num_train_epochs=args.epochs,
            per_device_train_batch_size=4, gradient_accumulation_steps=4, learning_rate=2e-4,
            lr_scheduler_type="cosine", warmup_steps=100, fp16=True,
            gradient_checkpointing=True, logging_steps=100,
            save_steps=1000, save_total_limit=2, seed=SEED, report_to="none"))

    trainer.train(resume_from_checkpoint=get_last_checkpoint(args.output_dir)
                  if __import__("os").path.isdir(args.output_dir) else None)
    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
