<div align="center">

# 🎯 Rare Event Intelligence Engine (REIE)

### *"Detecting the 0.1% that matters most."*

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://reactjs.org/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind-3.4-38BDF8?style=for-the-badge&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![SQLite](https://img.shields.io/badge/SQLite-3-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://sqlite.org/)
[![Gemini](https://img.shields.io/badge/Gemini_AI-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://deepmind.google/technologies/gemini/)

**A Full-Stack Machine Learning Platform for Predicting Ultra-Rare Events using Extreme Value Theory, Imbalance Learning & Uncertainty Quantification.**

[Explore the Docs](#-documentation) · [Report Bug](../../issues) · [Request Feature](../../issues)

</div>

---

## 📖 Table of Contents
1. [Introduction](#-introduction)
2. [The Problem: Why Rare Events Matter](#-the-problem-why-rare-events-matter)
3. [Core Architecture & Three Pillars](#-core-architecture--three-pillars)
   - [Pillar 1: Extreme-Value Modeling (EVM)](#pillar-1-extreme-value-modeling-evm)
   - [Pillar 2: Imbalance Handling](#pillar-2-imbalance-handling)
   - [Pillar 3: Uncertainty Estimation](#pillar-3-uncertainty-estimation)
4. [Gemini AI Explanation Layer](#-gemini-ai-explanation-layer)
5. [System Architecture](#-system-architecture)
6. [Technology Stack](#-technology-stack)
7. [Project Folder Structure](#-project-folder-structure)
8. [Features Breakdown](#-features-breakdown)
9. [Installation & Setup Guide](#-installation--setup-guide)
10. [Environment Variables](#-environment-variables)
11. [API Reference](#-api-reference)
12. [Database Schema Overview](#-database-schema-overview)
13. [Target Use Cases](#-target-use-cases)
14. [Project Status & Roadmap](#-project-status--roadmap)
15. [Contributing](#-contributing)
16. [License](#-license)
17. [Acknowledgments](#-acknowledgments)

---

## 🚀 Introduction

**Rare Event Intelligence Engine (REIE)** is an advanced, full-stack Machine Learning platform designed to solve one of the most difficult problems in data science: **predicting events that almost never happen**.

In standard machine learning, if 99.9% of your data is "normal" and 0.1% is a "rare event" (e.g., a fraudulent transaction, a failing turbine, a cyberattack), standard models will simply predict "normal" every time and achieve 99.9% accuracy—but they will fail at the one task you actually care about.

REIE is built from scratch to tackle this exact problem. It treats the minority class as a first-class citizen by combining advanced statistical modeling, synthetic data generation, and probabilistic uncertainty quantification. 

Furthermore, it integrates **Google Gemini AI** to translate complex mathematical outputs into human-readable risk reports, making the system accessible to non-technical stakeholders (like executives or auditors).

---

## 🧠 The Problem: Why Rare Events Matter

Traditional classifiers (Logistic Regression, Standard Random Forests, Neural Networks) optimize for overall accuracy. When faced with extreme class imbalance (typically < 1% occurrence), they suffer from:

1. **The Accuracy Paradox:** A model predicting only the majority class gets 99.9% accuracy but 0% recall on rare events.
2. **Overfitting to Noise:** The model memorizes the few minority samples rather than learning generalized patterns.
3. **False Confidence:** Models output a hard "Yes/No" without expressing *how confident* they are in that prediction.

**Example Datasets where this matters:**
- **Finance:** Credit card fraud (0.17% of transactions).
- **Manufacturing:** Equipment failure (0.05% of sensor readings).
- **Cybersecurity:** Network intrusion (0.01% of packets).
- **Healthcare:** Rare disease diagnosis (1 in 100,000).

REIE solves this by not just predicting, but by modeling the **statistical tail** of the data.

---

## 🏛️ Core Architecture & Three Pillars

REIE is not a single model; it is an ensemble pipeline built on three independent mathematical pillars.

### 🏔️ Pillar 1: Extreme-Value Modeling (EVM)
Instead of looking at the "average" data, we look at the extreme tail.
- **Peaks-Over-Threshold (POT):** We fit a **Generalized Pareto Distribution (GPD)** to data points that exceed a certain high threshold.
- **Block Maxima:** We divide time-series data into blocks (e.g., days) and fit a **Generalized Extreme Value (GEV)** distribution to the maximum value in each block.
- **Threshold Selection:** We use a **Mean Residual Life (MRL) plot** algorithm to automatically find the optimal threshold where the data becomes Pareto-distributed.
- **Tail Risk Metrics:** We calculate Value-at-Risk (VaR), Expected Shortfall (ES), and Return Periods to quantify "how bad" a rare event could be.

### ⚖️ Pillar 2: Imbalance Handling
To allow the model to actually learn the minority class, we use a multi-pronged approach:
- **Synthetic Data Generation:** **SMOTE** (Synthetic Minority Over-sampling Technique) and **ADASYN** to create artificial rare events that follow the statistical manifold of the real ones.
- **Cost-Sensitive Learning:** Applying heavy class weights to the loss function so misclassifying a rare event penalizes the model 100x more.
- **Anomaly Detection:** Unsupervised methods like **Isolation Forest** and **One-Class SVM** to detect outliers without needing labels.
- **Stratified K-Fold CV:** Ensuring every cross-validation fold has the exact same percentage of rare events, preventing data leakage.

### 🎲 Pillar 3: Uncertainty Estimation
A prediction without confidence is useless. We use:
- **Bootstrap Confidence Intervals:** We train the model 100 times on random subsets of data. The spread of predictions gives us a 95% confidence interval (e.g., "Risk is 4.2%, with CI [3.8%, 4.6%]").
- **Conformal Prediction:** A distribution-free method to output prediction *sets* (e.g., "I am 90% sure the true risk is between 3% and 5%").
- **Calibration:** We use Reliability Diagrams and Brier Scores to ensure that when the model says "90% confident," it is actually correct 90% of the time.
- **Monte Carlo Dropout:** (For neural nets) Keeping dropout active during inference to estimate epistemic uncertainty.

---

## 🤖 Gemini AI Explanation Layer

Numbers are hard to explain to stakeholders. The REIE backend integrates the **Google Gemini API** (using the `gemini-1.5-flash` model).

- **How it works:** When a prediction is made, we send the feature importances (SHAP values), the predicted probability, and the uncertainty bounds to Gemini.
- **What Gemini does:** It generates a human-readable risk report. 
  - *Example Output:* "The system detected a rare event with 87% confidence. The primary drivers were Transaction Amount (>$5000) and a mismatch in Merchant Location. The uncertainty is low, meaning this is a strong signal. Suggested Action: Flag for manual review."
- **Why it's a unique selling point (USP):** It bridges the gap between raw ML outputs and business intelligence.

---

## 🏗️ System Architecture

```text
+-------------------------------------------------------------+
|                   FRONTEND (React + Vite)                   |
|  [Dashboard] [Upload] [Train] [Predict] [History] [Report]  |
|               TailwindCSS + Recharts + Motion               |
+------------------------------+------------------------------+
                               |
                    REST API (JSON / HTTP)
                               |
+------------------------------v------------------------------+
|                    BACKEND (FastAPI)                        |
|  [Routers] -> [Services] -> [Schemas (Pydantic)]            |
+------------------------------+------------------------------+
                               |
+------------------------------v------------------------------+
|                  MACHINE LEARNING CORE                      |
|  [Preprocessing] -> [EVM] -> [Imbalance] -> [Uncertainty]   |
|       Scikit-Learn, XGBoost, SciPy, Imbalanced-Learn        |
+------------------------------+------------------------------+
                               |
+------------------------------+------------------------------+
|                        STORAGE                              |
|   [SQLite DB]     [Pickle Models]     [Generated Plots]     |
+-------------------------------------------------------------+
                               |
+------------------------------v------------------------------+
|                    EXTERNAL SERVICES                        |
|                Google Gemini API (LLM)                       |
+-------------------------------------------------------------+


rare-event-intelligence-engine/
│
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI entry point
│   │   ├── config.py               # Environment variables
│   │   ├── database.py             # SQLite connection
│   │   ├── models/                 # SQLAlchemy DB tables
│   │   ├── schemas/                # Pydantic validation schemas
│   │   ├── api/                    # API Route Handlers
│   │   ├── services/               # Business logic
│   │   ├── ml/                     # ⭐ CORE ML ENGINE
│   │   │   ├── extreme_value/      # EVT models
│   │   │   ├── imbalance/          # SMOTE, Anomaly Detection
│   │   │   ├── uncertainty/        # Bootstrap, Conformal
│   │   │   ├── models/             # RF, XGBoost, Ensembles
│   │   │   ├── training/           # Trainers & Evaluators
│   │   │   └── pipeline/           # End-to-End pipelines
│   │   └── utils/                  # Helpers, Loggers
│   ├── data/                       # CSV datasets
│   ├── storage/                    # Saved models & plots
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── api/                    # Axios API calls
│   │   ├── components/             # Reusable UI (Buttons, Charts)
│   │   ├── pages/                  # Main Application Views
│   │   ├── hooks/                  # Custom React hooks
│   │   ├── context/                # Global state management
│   │   └── utils/                  # Formatters, constants
│   ├── package.json
│   └── vite.config.js
│
├── database/
│   └── schema.sql                  # Raw SQL scripts
│
├── docs/                           # Architecture, API docs
│
└── README.md