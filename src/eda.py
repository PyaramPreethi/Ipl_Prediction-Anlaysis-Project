import pandas as pd

df = pd.read_csv("data/IPL.csv", low_memory=False)

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nCOLUMN NAMES:\n")

for col in df.columns:
    print(col)