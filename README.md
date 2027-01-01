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
A GPU is required for training.

```bash
pip install -r requirements.txt
python train_mcq20k.py
python evaluate.py --adapter outputs/mcq20k
python report.py
```

## Files
- `train_mcq20k.py`: the best run (20,000 questions).
- `train_experiment3.py`: the 5,000-question run.
- `train.py`: mixed-data training. Run it with
  `python train.py --samples 25000 --epochs 1`.
- `evaluate.py`: compares base and fine-tuned accuracy.
- `report.py`: builds an Excel comparison report.
- `common.py`: shared model name and prompt format.

## Datasets
- [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa)
- [ChatDoctor HealthCareMagic](https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k)
  (mixed run only)

## Note
This is a learning project and is not suitable for medical advice.
