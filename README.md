# 🎯 Employee Performance Predictor using Data Analytics

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7-red.svg)](https://xgboost.ai/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📌 Project Overview

This project builds a **data-driven system** that predicts employee performance (High/Medium/Low) using machine learning. It helps HR teams identify high performers, detect employees needing support, and make informed decisions about promotions, training, and retention strategies.

### 🎯 Business Value
- **Reduce bias** in performance evaluations
- **Identify at-risk employees** before performance drops
- **Optimize training budgets** by targeting specific skill gaps
- **Improve retention** of high performers
- **Save costs** by reducing turnover (₹2-3 lakh per employee)

## 🏗️ Architecture
┌─────────────────────────────────────────────────────────────────┐
│ INPUT LAYER │
│ Synthetic HR Dataset (5000 employees) │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ PROCESSING LAYER │
│ Data Cleaning → EDA → Feature Engineering → Scaling/Encoding │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ MODEL LAYER │
│ Logistic Regression → Random Forest → XGBoost (Best: 84.5% F1) │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ OUTPUT LAYER │
│ Predictions → SHAP Explanations → HR Dashboard → Actionable │
└─────────────────────────────────────────────────────────────────┘


## 📊 Dataset

**Synthetic HR Dataset** (5,000 employees, 30+ features)

| Category | Features |
|----------|----------|
| Demographics | Age, Gender, Education, Experience |
| Work Metrics | Projects, Task Delays, Delivery Rate |
| Quality | Bug Count, Review Scores |
| Engagement | Training Hours, Certifications |
| Feedback | Manager Score, Peer Score |
| Target | Performance Rating (High/Medium/Low) |

## 🚀 Tech Stack

| Category | Technologies |
|----------|--------------|
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Machine Learning** | Scikit-learn, XGBoost |
| **Explainability** | SHAP |
| **Dashboard** | Streamlit |
| **Environment** | Python 3.9+, Jupyter |

## 📁 Project Structure
```
Employee-Performance-Predictor/
│
├── data/ # Raw & processed datasets
├── notebooks/ # Jupyter notebooks for exploration
├── src/ # Source code modules
│ ├── data_generator.py # Synthetic data creation
│ ├── data_preprocessing.py # Cleaning & preprocessing
│ ├── eda_analysis.py # Exploratory analysis
│ ├── model_training.py # Model training & tuning
│ └── shap_explainer.py # SHAP interpretability
├── models/ # Saved model files
├── outputs/ # Plots & reports
├── dashboard/ # Streamlit app
├── requirements.txt # Dependencies
├── main.py # Main execution script
└── README.md # Documentation


## 🔧 Installation

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/Employee-Performance-Predictor.git
cd Employee-Performance-Predictor

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt