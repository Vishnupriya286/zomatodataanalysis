import pandas as pd

df = pd.read_csv('data/zomato.csv')
print(f"Shape: {df.shape}")
print(f"\nColumns:\n{df.columns.tolist()}")
print(f"\nFirst 3 rows:\n{df.head(3)}")
print(f"\nOnline order:\n{df['online_order'].value_counts()}")
print(f"\nCities:\n{df['listed_in(city)'].value_counts()}")
print(f"\nRating stats: mean={df['rate'].mean():.2f}, median={df['rate'].median():.2f}")
