# Physics-Informed Credit Risk Survival Modeling (PINN)

## Overview
This project models **credit default as a time-to-event (survival) problem** using real-world Lending Club loan data and compares three fundamentally different modeling paradigms:

1. **Classical Machine Learning** (Logistic Regression, XGBoost)
2. **Data-only Neural Network Survival Model**
3. **Physics-Informed Neural Network (PINN)** with survival-consistency constraints

The objective is **not only predictive accuracy**, but also **time-consistent, probabilistically valid default predictions**, which are critical in real-world credit risk modeling.

---

## Motivation
In industry, credit default is often modeled as a **binary classification problem** (e.g., default within 12 months). While such models can achieve good AUC, they suffer from key limitations:

- Ignore censoring
- Ignore time dynamics
- Produce **logically inconsistent probabilities across time horizons**

This project demonstrates why **predictive performance alone is insufficient**, and how **physics-informed constraints** resolve these issues by enforcing survival-theory consistency.

---

## Dataset
**Source:** Lending Club (Kaggle)  
**File:** `accepted_2007_to_2018Q4.csv.gz`  
**Size:** ~1.3 million loans  

> ⚠️ The dataset is **not included** in this repository due to GitHub file size limits.  
> This project follows industry best practice by **separating code and data**.

### How to obtain the data
1. Download the dataset from Kaggle:  
   https://www.kaggle.com/datasets/wordsforthewise/lending-club
2. Place the file in:
data/accepted_2007_to_2018Q4.csv.gz

yaml
Copy code
3. Run the notebooks in order.

---

## Project Structure
credit_survival_project/
│
├── notebooks/
│ ├── 01_lendingclub_data_preparation.ipynb
│ ├── 02_classical_ml_baselines.ipynb
│ ├── 03_nn_survival_model.ipynb
│ └── 04_pinn_credit_risk_GLOBAL_TIME.ipynb
│
├── .gitignore
└── README.md

yaml
Copy code

---

## Methodology

### 1. Classical Machine Learning
- Logistic Regression
- XGBoost
- Binary default prediction at fixed horizons (12, 24, 36 months)
- Evaluation metric: **AUC**

**Limitation:** No guarantee of time-consistent probabilities.

---

### 2. Neural Network Survival Model
- Neural network estimates a time-dependent hazard function
- Trained using likelihood-based survival loss
- Flexible but **purely data-driven**

**Limitation:** May violate survival constraints under noise or extrapolation.

---

### 3. Physics-Informed Neural Network (PINN)
- Neural network models the **hazard rate**
- Enforces the survival ODE:
  
  \[
  \frac{dS(t)}{dt} = -\lambda(t) S(t)
  \]

- Loss function combines:
  - Data likelihood loss
  - Physics (survival equation) residual loss

**Key Advantage:**  
✔ Time-consistent probabilities  
✔ Monotonic survival curves  
✔ Physically valid extrapolation  

---

## Key Results (High-Level)
- **XGBoost** achieves strong short-horizon discrimination
- **Neural Network** captures nonlinear risk patterns
- **PINN** produces the most **stable and theoretically valid survival curves**

This highlights the trade-off between:
- Predictive performance
- Theoretical consistency
- Interpretability

---

## Why This Matters
In regulated financial environments (Basel, IFRS 9, stress testing):
- Models must be **stable**
- Outputs must be **consistent across horizons**
- Extrapolation must obey known theory

PINNs provide a principled way to integrate **domain knowledge with deep learning**.

---

## Reproducibility
- All experiments are contained in notebooks
- Random seeds fixed where applicable
- Clear notebook execution order

---

## Technologies Used
- Python
- NumPy, Pandas, Scikit-learn
- PyTorch
- XGBoost
- Survival Analysis
- Physics-Informed Neural Networks (PINNs)

---

## Author
Ayush Arora  
MS in Quantitative Management & Statistics, ISI  
Interests: Credit Risk Modeling, Machine Learning, Quantitative Finance
