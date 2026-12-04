# PhonePrice AI

**PhonePrice AI** is a second-hand smartphone price prediction web application built with **Streamlit** and **NumPy**. It predicts a smartphone's resale value in INR from its **age (months)** and **storage capacity (GB)** while comparing two independent Linear Regression solvers trained on the exact same dataset, split, and squared-error objective.

---

## Project Overview

Second-hand electronics lose value steadily over time while higher storage tiers command a hardware premium. PhonePrice AI models this relationship using Multiple Linear Regression:

$$\text{Price} = w_0 + w_1(\text{Age}) + w_2(\text{Storage})$$

The application includes five sections:
- **Dashboard:** Project summary, key metrics, and depreciation scatter plot.
- **Price Predictor:** Interactive predictor showing outputs from both algorithms, their difference, and a combined model-based estimate.
- **Model Comparison:** Side-by-side coefficients, MAE, RMSE, R², Actual vs. Predicted scatter plot, and Gradient Descent MSE convergence curve.
- **Dataset Explorer:** Interactive data table, summary statistics, and feature distributions.
- **About Project:** Clear explanation of the math, feature scaling, learning rate, and optimization mechanics.

---

## Technologies Used

- **Python**
- **Streamlit** — Interactive web interface
- **Pandas** — CSV loading and tabular data handling
- **NumPy** — Linear algebra (`numpy.linalg.lstsq`) and manual Gradient Descent
- **Scikit-learn** — Reproducible `train_test_split` and MAE / MSE / R² evaluation metrics
- **Matplotlib** — Data, residual, and convergence visualizations

---

## Machine Learning Methods

Both models use the same dataset (`data.csv`), features (`age_months`, `storage_gb`), target (`sale_price_inr`), 80/20 train/test split (`random_state=42`), and Mean Squared Error (MSE) objective:

1. **Closed-Form Linear Regression (Normal Equation)**  
   Solves the least-squares objective $W = (X^T X)^{-1} X^T y$ with an intercept column using `numpy.linalg.lstsq` for numerical stability.

2. **Manual Batch Gradient Descent**  
   Implemented from scratch in `ml_engine.py`:
   - Standardizes training features (`age_months`, `storage_gb`) to zero mean and unit variance using training-split statistics only.
   - Initializes weights and bias to zero.
   - Iteratively computes predictions, MSE loss, and exact MSE gradients over 2,000 iterations with `learning_rate = 0.05`.
   - Records MSE loss at every iteration for convergence plotting.
   - Converts standardized weights back into original INR units (`INR/month`, `INR/GB`, and intercept) for a direct, fair comparison with the Normal Equation.

---

## Dataset Provenance & Limitations

- **Synthetic Demonstration Dataset:** `data.csv` contains **45 synthetic records** modeled around upper-midrange/flagship-tier 5G smartphones priced in INR (ages 2–42 months; storage tiers 64, 128, 256, and 512 GB).
- **Not Real Historical Sales:** These records are generated purely for demonstration and educational machine learning comparison; they do not represent verified marketplace transactions.
- **Model Limitations:** Linear Regression assumes constant monthly depreciation and a linear price increment per GB of storage. It does not account for brand, model generation, battery health, physical condition, warranty status, or non-linear depreciation floors at extreme ages.

---

## How to Run Locally

From inside the `PhonePriceAI` directory:

```bash
# 1. Activate your virtual environment (if using the included venv)
source venv/bin/activate

# 2. Install dependencies (if not already installed)
pip install -r requirements.txt

# 3. Launch the Streamlit application
streamlit run app.py
```

---

## Project Structure

```text
PhonePriceAI/
├── app.py              # Streamlit UI, navigation, charts, and CSS styling
├── ml_engine.py        # Dataset validation, Normal Equation, manual Gradient Descent, metrics
├── data.csv            # 45 synthetic smartphone resale demonstration records
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

---

## Deploying on Streamlit Community Cloud

1. Push the `PhonePriceAI` folder (containing `app.py`, `ml_engine.py`, `data.csv`, `requirements.txt`, and `README.md`) to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your repository and branch, and set **Main file path** to `app.py` (or `PhonePriceAI/app.py` if nested in a repo subdirectory).
4. Click **Deploy**. `app.py` resolves `data.csv` relative to `__file__`, so paths work seamlessly in cloud deployment.
