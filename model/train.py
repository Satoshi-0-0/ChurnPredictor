# Churn Prediction - training
# By Arun

import sys 
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__)))) 

import torch
import torch.nn as nn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from model import ChurnPredictor


# Load and preprocess data
df = pd.read_csv(r'C:\ChurnPredictor\data\online_gaming_behavior_dataset.csv')

df = df.drop(['PlayerID', 'Location'], axis=1)

df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

df['GameDifficulty'] = df['GameDifficulty'].map({'Easy': 0, 'Medium': 1, 'Hard': 2})

df['GameGenre'] = df['GameGenre'].map({'Action': 0, 'RPG': 1,'Strategy': 2, 'Sports': 3,'Simulation': 4})

df['EngagementLevel'] = df['EngagementLevel'].map({'Low': 0, 'Medium': 1, 'High': 2})

X = df.drop('EngagementLevel', axis=1).values
y = df['EngagementLevel'].values

# Split data

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f'Training players: {len(X_train)},\nTesting players: {len(X_test)}')


# Scale the data 
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to PyTorch tensors
X_train = torch.tensor(X_train)
X_test = torch.tensor(X_test)
y_train = torch.tensor(y_train).long()
y_test = torch.tensor(y_test)

# Setup model, loss function, and optimizer
 
model = ChurnPredictor()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("\nStarting training...")
print("-" * 40)

# Training loop
epochs = 150
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    
    # forward pass
    outputs = model(X_train.float())
    loss = criterion(outputs, y_train)
    
    # backward pass
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

print("-" * 40)
print("\nTraining completed.")        

# ---- Evaluate accuracy ----
model.eval()
with torch.no_grad():
    predictions = model(X_test.float())
    predicted_classes = torch.argmax(predictions, dim=1)
    accuracy = (predicted_classes == y_test).float().mean()
    print(f"\nTest Accuracy: {accuracy.item() * 100:.2f}%")