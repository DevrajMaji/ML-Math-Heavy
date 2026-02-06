# Logistic Regression — From Scratch (Math-focused)

## Overview
This repository implements a logistic regression classifier from first principles using Python and NumPy. The goal is to build intuition for the underlying mathematics (sigmoid, cross-entropy, gradients) and the optimization process (gradient descent), not to provide a production-ready library.

## Features
- Minimal, well-documented NumPy implementation
- Step-by-step math derivations for loss and gradients
- Examples for training and evaluation on synthetic data

## Quick start

1. Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install requirements (NumPy):

```powershell
pip install numpy
```

3. Run the example (if present):

```powershell
python main.py
```

## Usage example
Import and train the model in `main.py` (or use the provided script):

```python
from logistic_regression import LogisticRegression
model = LogisticRegression(lr=0.1, epochs=1000)
model.fit(X_train, y_train)
preds = model.predict(X_test)
```

## Math summary

Model (logit):
$$
\hat{y} = \sigma(Xw + b)
$$
where the sigmoid is $\sigma(z)=\frac{1}{1+e^{-z}}$.

Binary cross-entropy loss (average over n samples):
$$
J(w,b) = -\frac{1}{n} \sum_{i=1}^n \left[y^{(i)}\log\hat{y}^{(i)} + (1-y^{(i)})\log(1-\hat{y}^{(i)})\right]
$$

Gradients used for gradient descent:
$$
\frac{\partial J}{\partial w} = \frac{1}{n} X^T(\hat{y}-y),\\
\frac{\partial J}{\partial b} = \frac{1}{n} \sum_{i=1}^n (\hat{y}^{(i)}-y^{(i)})
$$

Parameter updates (learning rate $\alpha$):
$$
w \leftarrow w - \alpha \frac{\partial J}{\partial w},\qquad b \leftarrow b - \alpha \frac{\partial J}{\partial b}
$$

## Project structure

- `logistic_regression.py` — core implementation
- `main.py` — example usage and simple experiments
- `README.MD` — this file

## Contributing
- Improve examples, add tests, or include more datasets.
- Open an issue or submit a pull request.

## Contact
For questions or suggestions, open an issue in this repo.