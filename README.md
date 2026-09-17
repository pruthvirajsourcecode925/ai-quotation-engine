# 📈 AI Price Optimization Engine

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Regression-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red.svg)

## 📌 Overview
Estimating the cost of custom B2B software projects is notoriously difficult. Human estimators frequently suffer from "scope creep" miscalculations, leading to quotes that are either undervalued (destroying profit margins) or overvalued (losing the client to competitors).

This project is an **End-to-End Machine Learning Pipeline** and **Interactive Web Application** that solves this business problem. It uses historical project data to train an AI model capable of predicting the exact Fair Market Value of a prospective quote. It then provides automated risk analysis on human-drafted quotes.

## 💼 Business Value
* **Prevents Margin Erosion:** Automatically flags quotes that are priced too low based on historical resource requirements.
* **Increases Win Rate:** Prevents sales reps from arbitrarily inflating prices, ensuring bids remain competitive.
* **Standardizes Pricing:** Provides a data-driven baseline for negotiations rather than relying on subjective human "gut feeling."

## 🛠️ Technical Architecture
1. **Data Generation (`generate_data.py`):** Synthesizes a realistic dataset of 2,000 historical software quotes, factoring in project type, client size, developer seniority ratios, and estimated hours.
2. **Model Training (`train_model.py`):** 
   * Handles categorical variables via One-Hot Encoding.
   * Trains an **XGBoost Regressor** to predict the final quoted price.
   * Evaluates performance using Mean Absolute Error (MAE) and R-Squared metrics.
   * Serializes the trained pipeline using `joblib`.
3. **Web Interface (`app.py`):** A responsive **Streamlit** dashboard that ingests new project details, runs inference against the serialized XGBoost model, and applies business logic to categorize the drafted quote risk (Undervalued, Overvalued, or Optimal).

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/ai-quotation-engine.git
cd ai-quotation-engine
```

### 2. Install dependencies
It is recommended to use a virtual environment.
```bash
pip install -r requirements.txt
```

### 3. Generate Data & Train the Model
```bash
python generate_data.py
python train_model.py
```
*(This will generate `historical_quotes.csv` and output the trained `quote_predictor_model.pkl`)*

### 4. Launch the Web App
```bash
streamlit run app.py
```

## 📸 Screenshots
*(Add a screenshot of your Streamlit app running here)*
![App Screenshot](placeholder.png)

## 📁 Repository Structure
```text
├── app.py                # Streamlit front-end application
├── generate_data.py      # Script to create synthetic historical data
├── train_model.py        # ML pipeline to train and save the XGBoost model
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```
