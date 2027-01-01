MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
LETTERS = ["A", "B", "C", "D"]


def make_prompt(row):
    """MCQ prompt shared by training and evaluation."""
    return (
        "Answer the following medical multiple-choice question.\n"
        f"Question: {row['question']}\n"
        f"A. {row['opa']}\n"
        f"B. {row['opb']}\n"
        f"C. {row['opc']}\n"
        f"D. {row['opd']}\n"
        "Answer:"
    )
