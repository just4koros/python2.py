import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Task 1: Load and Explore the Dataset ---
print("--- Task 1: Data Loading and Exploration ---")

# 1. Choose a dataset in CSV format (e.g., Iris dataset)
try:
    file_path = 'iris.csv'
    # Check if the file exists and handle potential errors
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Error: The file '{file_path}' was not found.")
    
    # Load the dataset using pandas
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully.")

except FileNotFoundError as e:
    print(e)
    # Exit the script if the file is not found
    exit()

# 2. Display the first few rows to inspect the data
print("\nFirst 5 rows of the dataset:")
print(df.head())

# 3. Explore the structure and data types
print("\nDataset structure and data types:")
print(df.info())

# 4. Check for and handle missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# Assuming no missing values for this example, otherwise you would clean here
# e.g., df.dropna(inplace=True) or df.fillna(df.mean(), inplace=True)


# --- Task 2: Basic Data Analysis ---
print("\n--- Task 2: Basic Data Analysis ---")

# 1. Compute basic statistics of numerical columns using .describe()
print("\nBasic statistics of numerical columns:")
print(df.describe())

# 2. Perform grouping on a categorical column
print("\nMean of numerical columns grouped by 'species':")
print(df.groupby('species').mean())

# 3. Identify any patterns or interesting findings
print("\nFindings/Observations:")
print("- The average petal length varies significantly across different species.")
print("- The 'setosa' species generally has the smallest sepal and petal dimensions.")


# --- Task 3: Data Visualization ---
print("\n--- Task 3: Data Visualization ---")

# Use a visually appealing style
sns.set_style("whitegrid")

# 1. Line chart showing trends over time (using index as time-like axis)
plt.figure(figsize=(10, 6))
plt.plot(df.index, df['sepal_length'], label='Sepal Length')
plt.title('Sepal Length Trend over Entries')
plt.xlabel('Entry Index')
plt.ylabel('Sepal Length (cm)')
plt.legend()
plt.show()

# 2. Bar chart showing comparison of a numerical value across categories
avg_petal_length = df.groupby('species')['petal_length'].mean()
avg_petal_length.plot(kind='bar', figsize=(8, 5))
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.xticks(rotation=0)
plt.show()

# 3. Histogram of a numerical column to understand its distribution
plt.figure(figsize=(8, 5))
plt.hist(df['petal_width'], bins=10, edgecolor='black')
plt.title('Distribution of Petal Width')
plt.xlabel('Petal Width (cm)')
plt.ylabel('Frequency')
plt.show()

# 4. Scatter plot to visualize the relationship between two numerical columns
plt.figure(figsize=(8, 6))
plt.scatter(df['sepal_length'], df['petal_length'], alpha=0.7)
plt.title('Sepal Length vs. Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.show()