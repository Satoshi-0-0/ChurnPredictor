# ChurnPredictor 🎮

A deep learning model that predicts player engagement levels in online games — identifying players at risk of churning before they quit.

Built with PyTorch from scratch by Arun S.

---

## What it does

Given a player's behavioral data, ChurnPredictor classifies their engagement as:

- 🔴 **Low** — Player is at risk of churning
- 🟡 **Medium** — Player needs attention  
- 🟢 **High** — Player is thriving

## Results

- **Dataset:** 40,034 real player records - from Kraggle.
- **Test Accuracy:** 84.68%
- **Model:** Deep Neural Network (10 → 64 → 32 → 3)

---

## Project Structure

```
ChurnPredictor/
├── data/
│   └── online_gaming_behavior_dataset.csv (from Kraggle)
├── model/
│   ├── model.py        # Neural network architecture
│   └── train.py        # Training loop
├── predict.py          # Predict new players
├── preprocess.py       # Data exploration
└── README.md
```

---

## How to run

**1. Install dependencies**
```bash
pip install torch pandas scikit-learn
```

**2. Train the model**
```bash
cd model
python train.py
```

**3. Predict a player**
```bash
python predict.py
```

---

## Tech Stack

- Python 3.13
- PyTorch
- Pandas
- Scikit-learn

---

## Why I built this

Player retention is one of the biggest challenges in the gaming industry. This project explores whether neural networks can identify behavioral patterns that predict churn — with future applications in adaptive quest systems and personalized game experiences.

This is part of my broader research interest in AI-driven NPC behavior and player modeling for MMORPGs.

---

## Author

**Arun S.**  
Computer Science Student | Aspiring AI Researcher  
GitHub: [Satoshi-0-0](https://github.com/Satoshi-0-0)
