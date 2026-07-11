import pandas as pd

path = "data/mafaulda/normal/12.288.csv"
df = pd.read_csv(path, header=None)

print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn stats:")
print(df.describe())