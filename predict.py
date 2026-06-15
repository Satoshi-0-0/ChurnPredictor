# Churn Predictor - Predict new player
# by Arun 

from sklearn.preprocessing import StandardScaler
import torch
import numpy as np
import sys
sys.path.append(r'C:Churn Predictor')
from model.model import ChurnPredictor
import pandas as pd

# Load and prepare scalar
df = pd.read_csv(r'C:\ChurnPredictor\data\online_gaming_behavior_dataset.csv')

df = df.drop(['PlayerID', 'Location'], axis=1)
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
df['GameGenre'] = df['GameGenre'].map({'Action': 0, 'RPG': 1, 'Strategy': 2, 'Sports': 3, 'Simulation': 4})

df['GameDifficulty'] = df['GameDifficulty'].map({'Easy': 0, 'Medium': 1, 'Hard': 2})
df['EngagementLevel'] = df['EngagementLevel'].map({'Low': 0, 'Medium': 1, 'High': 2})

X = df.drop('EngagementLevel', axis=1)

scaler = StandardScaler()
scaler.fit(X)

# Definw a new player
new_player = {
    'Age': 22,
    'Gender': 1,
    'GameGenre': 1,
    'PlayTimeHours': 15.5,
    'InGamePurchases': 1,
    'GameDifficulty': 2,
    'SessionsPerWeek': 6,
    'AvgSessionDurationMinutes': 90,
    'PlayerLevel': 45,
    'AchievementsUnlocked': 30,
}

# Predict
model = ChurnPredictor()
model.eval()

player_df = pd.DataFrame([new_player])
player_scaled = scaler.transform(player_df)
player_tensor = torch.tensor(player_scaled, dtype=torch.float32)

with torch.no_grad():
    output = model(player_tensor)
    predicted = torch.argmax(output, dim=1).item()

labels = {0: 'Low - Player at risk of churning!!', 
          1: 'Medium - Player needs attention',
          2: 'High - Plaayer is thriving'}

print("\n-----Plyer Profile-----")
for key, value in new_player.items():
    print(f"{key}: {value}")
print("\n-----Prediction-----")
print(labels[predicted])