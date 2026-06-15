# Churn predictor - player engagement model
# By Arun, 2024-06-01


import torch
import torch.nn as nn

#neural network
class ChurnPredictor(nn.Module):
    def __init__(self): 
        super(ChurnPredictor, self).__init__()
    
        self.network = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 3)
        )
    def forward(self, x):
        return self.network(x)
    
# testing
model = ChurnPredictor()
print(model)
print("\nModel ready!!")


