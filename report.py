"""Build the Excel comparison report from outputs/predictions.csv."""
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.chart import BarChart, Reference
from openpyxl.utils import get_column_letter

# Load the actual predictions
results_df = pd.read_csv(
    "outputs/predictions.csv"
)

# Compare predictions with the correct answers
results_df["base_correct"] = (
    results_df["base_answer"] == results_df["correct_answer"]
)

results_df["tuned_correct"] = (
    results_df["tuned_answer"] == results_df["correct_answer"]
)

# Identify all four possible outcomes
results_df["outcome"] = "Both Wrong"

results_df.loc[
    results_df["base_correct"] & results_df["tuned_correct"],
    "outcome"
] = "Both Correct"

results_df.loc[
    ~results_df["base_correct"] & results_df["tuned_correct"],
    "outcome"
] = "Wrong to Correct"

results_df.loc[
    results_df["base_correct"] & ~results_df["tuned_correct"],
    "outcome"
] = "Correct to Wrong"

# Calculate accuracy
total = len(results_df)

base_accuracy = results_df["base_correct"].mean() * 100
tuned_accuracy = results_df["tuned_correct"].mean() * 100

improved = results_df[
    results_df["outcome"] == "Wrong to Correct"
].copy()

regressed = results_df[
    results_df["outcome"] == "Correct to Wrong"
].copy()

both_correct = (results_df["outcome"] == "Both Correct").sum()
both_wrong = (results_df["outcome"] == "Both Wrong").sum()

print("========== FINAL RESULTS ==========")
print("Total questions:", total)
print(f"Base model accuracy: {base_accuracy:.2f}%")
print(f"Fine-tuned model accuracy: {tuned_accuracy:.2f}%")
print("Wrong to Correct:", len(improved))
print("Correct to Wrong:", len(regressed))
print("Both Correct:", both_correct)
print("Both Wrong:", both_wrong)

# Prepare detailed report columns
columns = [
    "question", "opa", "opb", "opc", "opd",
    "correct_answer", "base_answer", "tuned_answer", "outcome"
]

# Create Excel workbook
file_path = "outputs/MedMCQA_Final_Comparison.xlsx"

summary = pd.DataFrame({
    "Metric": [
        "Total questions",
        "Base model correct",
        "Fine-tuned model correct",
        "Base model accuracy (%)",
        "Fine-tuned model accuracy (%)",
        "Wrong to Correct",
        "Correct to Wrong",
        "Both Correct",
        "Both Wrong"
    ],
    "Value": [
        total,
        int(results_df["base_correct"].sum()),
        int(results_df["tuned_correct"].sum()),
        round(base_accuracy, 2),
        round(tuned_accuracy, 2),
        len(improved),
        len(regressed),
        int(both_correct),
        int(both_wrong)
    ]
})

with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
    summary.to_excel(writer, sheet_name="Summary", index=False)

    improved[columns].to_excel(
        writer,
        sheet_name="Wrong to Correct",
        index=False
    )

    results_df[columns].to_excel(
        writer,
        sheet_name="All Predictions",
        index=False
    )

# Apply formatting
wb = load_workbook(file_path)

red_fill = PatternFill(
    fill_type="solid",
    fgColor="FFC7CE"
)

green_fill = PatternFill(
    fill_type="solid",
    fgColor="C6EFCE"
)

header_fill = PatternFill(
    fill_type="solid",
    fgColor="D9EAF7"
)

for ws in wb.worksheets:
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center",
            wrap_text=True
        )

    for column_cells in ws.columns:
        col_letter = get_column_letter(column_cells[0].column)
        max_length = max(
            len(str(cell.value or ""))
            for cell in column_cells[:30]
        )
        ws.column_dimensions[col_letter].width = min(
            max(max_length + 3, 14), 45
        )

# Format answer columns in both detailed sheets
for sheet_name in ["Wrong to Correct", "All Predictions"]:
    ws = wb[sheet_name]

    headers = {
        cell.value: cell.column
        for cell in ws[1]
    }

    base_col = headers["base_answer"]
    tuned_col = headers["tuned_answer"]

    for row in range(2, ws.max_row + 1):
        ws.cell(row, base_col).fill = red_fill
        ws.cell(row, tuned_col).fill = green_fill

        for col in range(1, ws.max_column + 1):
            ws.cell(row, col).alignment = Alignment(
                vertical="top",
                wrap_text=True
            )

# Add accuracy graph
ws = wb["Summary"]

chart = BarChart()
chart.type = "col"
chart.style = 10
chart.title = "Model Accuracy Comparison"
chart.y_axis.title = "Accuracy (%)"
chart.x_axis.title = "Model"
chart.height = 8
chart.width = 15

# Accuracy values are in rows 5 and 6
data = Reference(ws, min_col=2, min_row=4, max_row=5)
categories = Reference(ws, min_col=1, min_row=4, max_row=5)

chart.add_data(data, titles_from_data=False)
chart.set_categories(categories)
ws.add_chart(chart, "D2")

# Add transition graph
transition_chart = BarChart()
transition_chart.type = "col"
transition_chart.style = 11
transition_chart.title = "Prediction Changes After Fine-tuning"
transition_chart.y_axis.title = "Number of Questions"
transition_chart.x_axis.title = "Outcome"
transition_chart.height = 8
transition_chart.width = 18

# Transition counts in summary rows 7 to 10
data = Reference(ws, min_col=2, min_row=7, max_row=10)
categories = Reference(ws, min_col=1, min_row=7, max_row=10)

transition_chart.add_data(data, titles_from_data=False)
transition_chart.set_categories(categories)
ws.add_chart(transition_chart, "D18")

wb.save(file_path)

print("\nExcel report created successfully!")
print("File:", file_path)
print("Wrong-to-correct examples available:", len(improved))
