# Medical Question Answering using Parameter-Efficient Fine-Tuning

QLoRA (4-bit NF4, rank-8) fine-tuning of Qwen2.5-0.5B-Instruct for medical
multiple-choice question answering on a Tesla T4.

## Results
Accuracy on 2,816 single-choice MedMCQA validation questions:

| Model | Training data | Accuracy |
|---|---|---|
| Base | none | 35.33% |
| Experiment 3 | 5,000 MedMCQA | 39.95% |
| Mixed | 25,000 MedMCQA + ChatDoctor | 37.07% |
| **Best** | **20,000 MedMCQA** | **40.27%** |

All fine-tuned runs used 1 epoch. The 20,000-question run is only 0.32 points
above the 5,000-question run. The mixed run also used different training
settings, so its lower score cannot be attributed to the data alone. Training
used 4-bit quantization; evaluation used float32. The best run was chosen by
its score on this validation set.

## Reproduce the best run
```bash
pip install -r requirements.txt
python src/train_mcq20k.py
python src/evaluate.py --adapter outputs/mcq20k
python src/report.py
```

## Other scripts
- `src/train_experiment3.py`: the 5,000-question run.
- `src/train.py --samples 25000 --epochs 1`: the mixed run with
  [ChatDoctor HealthCareMagic](https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k).
