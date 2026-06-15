# Churn Predictor - Data Preprocessing
# By Arun (Satoshi)

import pandas as pd

# Load the dataset
df = pd.read_csv(r'C:\ChurnPredictor\data\online_gaming_behavior_dataset.csv')

# Peek at the data
print("Shape:", df.shape)
print("\nEngagement levels:")
print(df['EngagementLevel'].value_counts())

# Drop columns we don't need
df = df.drop(['PlayerID', 'Location'], axis=1)

# Encode text columns into numbers
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
df['GameGenre'] = df['GameGenre'].map({'Action': 0, 'RPG': 1, 'Strategy': 2, 'Sports': 3, 'Simulation': 4})
df['GameDifficulty'] = df['GameDifficulty'].map({'Easy': 0,'Medium': 1,'Hard': 2})
df['EngagementLevel'] = df['EngagementLevel'].map({'Low': 0,'Medium': 1,'High': 2})

# Separate features (X) from target (y)
X = df.drop('EngagementLevel', axis=1)
y = df['EngagementLevel']

print("\nInput shape:", X.shape)
print("Target shape:", y.shape)
print("\nSample target values:", y.head(10).tolist())