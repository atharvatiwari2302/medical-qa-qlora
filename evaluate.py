"""Base vs fine-tuned accuracy on MedMCQA single-choice validation questions."""
import argparse
import os
import re

import pandas as pd
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL_NAME, LETTERS, make_prompt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="adapter")
    p.add_argument("--output", default="outputs/predictions.csv")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, args.adapter).to(device).eval()

    rows = [r for r in load_dataset("openlifescienceai/medmcqa", split="validation")
            if r["choice_type"] == "single" and r["cop"] in (0, 1, 2, 3)]

    def predict(batch):
        x = tok([make_prompt(r) for r in batch], return_tensors="pt",
                padding=True).to(device)
        with torch.inference_mode():
            out = model.generate(**x, max_new_tokens=5, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        texts = tok.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
        found = [re.search(r"\b([ABCD])\b", t.upper()) for t in texts]
        return [m.group(1) if m else "Invalid" for m in found]

    results = []
    for i in range(0, len(rows), 4):
        batch = rows[i:i + 4]
        with model.disable_adapter():  # original base model
            before = predict(batch)
        after = predict(batch)
        for r, b, a in zip(batch, before, after):
            results.append({k: r[k] for k in ("question", "opa", "opb", "opc", "opd")}
                           | {"correct_answer": LETTERS[r["cop"]],
                              "base_answer": b, "tuned_answer": a})
        if i % 200 == 0:
            print(f"{i + len(batch)}/{len(rows)}")

    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print("Questions:", len(df))
    for name in ("base", "tuned"):
        acc = (df[f"{name}_answer"] == df["correct_answer"]).mean() * 100
        print(f"{name} accuracy: {acc:.2f}%")


if __name__ == "__main__":
    main()
