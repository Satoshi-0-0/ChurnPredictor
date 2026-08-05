ChurnPredictor:

Predicting player disengagement from gameplay behavior with PyTorch.

ChurnPredictor is an end-to-end deep-learning project that classifies player engagement outcomes from real gaming-behavior data. It turns raw player records into model-ready features, trains a multi-class neural network, and evaluates how well the learned patterns generalize to unseen players.

The project was built to explore a practical game-AI question: Can behavioral signals reveal when a player is at risk of disengaging? Accurate early classification could help game teams investigate retention problems, adapt experiences, and design more informed player-support strategies.

Project highlights:





Dataset:

40,034 player-behavior records

Task:

Three-class player engagement classification

Model:

PyTorch feed-forward neural network

Architecture:

10 → 64 → 32 → 3

Best result:

84.68% test accuracy on unseen data

Core stack:

Python, PyTorch, pandas, scikit-learn, Matplotlib

The problem:

Player churn is rarely caused by a single event. It develops through patterns in playtime, session behavior, progression, spending, difficulty, genre preference, and overall engagement. Those signals are useful only after they have been cleaned, encoded, scaled, and presented to a model in a consistent form.

This project frames the problem as supervised multi-class classification. Given ten processed player features, the network predicts one of three engagement outcomes. The goal is not merely to fit the training data, but to build a repeatable pipeline and measure performance on a held-out test set.

Dataset:

The model is trained on a Kaggle gaming-behavior dataset containing 40,034 player records. The source data combines numerical behavior signals with categorical player and game attributes.

Preprocessing includes:

removing identifier or non-predictive fields such as PlayerID and Location;

converting categorical values—including gender, game difficulty, game genre, and engagement level—into numerical representations;

separating input features from the target class;

splitting the records into training and test subsets; and

standardizing numerical inputs with scikit-learn's StandardScaler so features contribute on a comparable scale.

This stage converts mixed tabular data into ten normalized inputs suitable for neural-network training.

Model pipeline

flowchart LR
    A["40,034 player records"] --> B["Clean and encode"]
    B --> C["Train/test split"]
    C --> D["Standardize features"]
    D --> E["10 → 64 → 32 → 3 network"]
    E --> F["Evaluate unseen players"]

Load and clean — pandas loads the dataset and removes fields that should not influence prediction.

Encode categories — categorical player and game attributes are transformed into numerical values.

Split and scale — scikit-learn creates held-out data and standardizes the feature space.

Train — a PyTorch feed-forward network learns through backpropagation using the Adam optimizer.

Track learning — loss and validation performance are recorded across epochs to make training behavior visible.

Evaluate — the trained model predicts the test set, with accuracy and a confusion matrix used to inspect generalization and class-level errors.

Neural-network architecture:

The classifier uses a compact fully connected architecture:

10 input features
        ↓
64 hidden units
        ↓
32 hidden units
        ↓
3 output classes

The two hidden layers give the model enough capacity to learn non-linear relationships between player behaviors without making the network unnecessarily large for structured tabular data. The three output neurons correspond to the three target classes.

Outcome

84.68% test accuracy from a pipeline trained on 40,034 player records

The strongest result is the model's ability to classify previously unseen player data with 84.68% accuracy. More importantly, that result comes from a complete and reproducible workflow—not an isolated notebook cell:

real behavioral data is cleaned and transformed;

preprocessing is separated from model definition;

the network is trained with backpropagation and Adam;

learning curves and validation metrics are tracked across epochs; and

final behavior is examined with test accuracy and a confusion matrix.

That makes ChurnPredictor a compact demonstration of the full ML lifecycle: data preparation → model design → training → evaluation → interpretation.

What this project demonstrates

Building a PyTorch classifier with a clear 10 → 64 → 32 → 3 architecture

Preparing mixed numerical and categorical tabular data with pandas and scikit-learn

Preventing feature-scale differences from dominating optimization

Writing a modular training and evaluation workflow instead of keeping all logic in one script

Tracking model behavior over time rather than reporting only the final epoch

Connecting an ML classification task to a real game-development problem: player engagement and retention

Repository structure:

The codebase separates the main responsibilities of the ML workflow:

ChurnPredictor/
├── data/                 # Gaming-behavior dataset
├── model.py              # Neural-network definition
├── train.py              # Preprocessing and training pipeline
├── evaluate.py           # Test metrics and evaluation output
└── README.md             # Project overview and usage

Run locally:

git clone https://github.com/Satoshi-0-0/ChurnPredictor.git
cd ChurnPredictor

python -m venv .venv

Activate the environment:

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

Install the project dependencies, place the dataset in the repository's data/ directory, and run:

python train.py

The dataset path in train.py should be repository-relative before running the project on another machine.

Next improvements

compare the neural network against baseline models such as logistic regression and random forest;

report per-class precision, recall, and F1-score alongside accuracy;

address any class imbalance with weighted loss or resampling;

save the fitted scaler, label mappings, and trained weights for reliable inference;

add a small prediction interface for testing individual player profiles; and

use feature attribution to explain which behavioral signals influence each prediction.

Why it matters:

ChurnPredictor is the first step toward a broader game-AI goal: systems that understand player behavior and adapt intelligently. The same foundations—behavior modeling, state classification, evaluation, and explainability—can later support dynamic difficulty, personalized content, smarter NPC systems, and retention-aware game design.

Built by Arun S as a practical exploration of machine learning for game systems.
With ChatGPT Assisted Development.
