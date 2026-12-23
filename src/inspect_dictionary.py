import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

file = ROOT / "datasets/data_dictionary.xlsx"
output = ROOT / "reports/dictionary"

output.mkdir(parents=True, exist_ok=True)

excel = pd.ExcelFile(file)

print("=" * 70)
print("OFFICIAL STATS19 DATA DICTIONARY")
print("=" * 70)

print(f"\nTotal sheets: {len(excel.sheet_names)}")

for i, sheet in enumerate(excel.sheet_names, 1):
    print(f"{i}. {sheet}")

for i, sheet in enumerate(excel.sheet_names, 1):

    df = pd.read_excel(
        excel,
        sheet_name=sheet,
        header=None
    )

    print("\n" + "=" * 70)
    print(f"SHEET: {sheet}")
    print(f"Dimensions: {df.shape}")
    print("=" * 70)

    print(df.head(8).to_string(index=False, header=False))

    df.to_csv(
        output / f"sheet_{i:02d}.csv",
        index=False,
        header=False
    )

print("\nDictionary inspection completed.")
print(f"Exported sheets: {output}")
