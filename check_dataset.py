import pandas as pd
import os

# Load the dataset
df = pd.read_csv('data/zomato.csv')

print("="*60)
print("DATASET ANALYSIS - data/zomato.csv")
print("="*60)

print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\nColumns: {df.columns.tolist()}")

print("\n" + "="*60)
print("SAMPLE DATA (First 10 rows)")
print("="*60)
print(df.head(10).to_string())

print("\n" + "="*60)
print("DATA SUMMARY")
print("="*60)
print(df.describe())

print("\n" + "="*60)
print("VALUE COUNTS FOR KEY COLUMNS")
print("="*60)

print("\n1. Online Order Distribution:")
print(df['online_order'].value_counts())

print("\n2. Book Table Distribution:")
print(df['book_table'].value_counts())

print("\n3. City Distribution:")
print(df['listed_in(city)'].value_counts())

print("\n4. Restaurant Type Distribution:")
print(df['listed_in(type)'].value_counts())

print("\n5. Cuisine Distribution:")
print(df['cuisines'].value_counts().head(10))

print("\n6. Rating Distribution:")
print(f"Mean Rating: {df['rate'].mean():.2f}")
print(f"Median Rating: {df['rate'].median():.2f}")
print(f"Min Rating: {df['rate'].min():.2f}")
print(f"Max Rating: {df['rate'].max():.2f}")
print(f"Unrated (0): {(df['rate'] == 0).sum()}")

print("\n7. Cost Distribution:")
print(f"Mean Cost: ₹{df['approx_cost(for two people)'].mean():.2f}")
print(f"Median Cost: ₹{df['approx_cost(for two people)'].median():.2f}")
print(f"Min Cost: ₹{df['approx_cost(for two people)'].min():.2f}")
print(f"Max Cost: ₹{df['approx_cost(for two people)'].max():.2f}")

print("\n8. Votes Distribution:")
print(f"Mean Votes: {df['votes'].mean():.2f}")
print(f"Median Votes: {df['votes'].median():.2f}")
print(f"Max Votes: {df['votes'].max()}")

print("\n" + "="*60)
print("MISSING VALUES")
print("="*60)
print(df.isnull().sum())
