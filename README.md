# Predictive Analysis & Optimization with Boosting Algorithms

This repository is dedicated to building a predictive model and optimizing data processes using state-of-the-art Gradient Boosting algorithms. The project covers the entire machine learning pipeline, from initial exploratory data analysis (EDA) to advanced model tuning.

## 🛠️ Tech Stack & Key Concepts
* Language: Python
* Data Manipulation: Pandas, NumPy
* Machine Learning: Gradient Boosting (XGBoost / LightGBM / CatBoost) *[Planned]*
* Concepts: Exploratory Data Analysis (EDA), Feature Engineering, Predictive Modeling.

---

## 📅 Project Progress

### 📅 Stage 1: Data Ingestion & Initial EDA
* Goal: Source the dataset, initialize the data structure, and perform basic shape and type exploration.
* Status: Completed
* Description: Successfully ingested the dataset using pandas. Performed an initial exploratory analysis by inspecting the table structure and documenting the overall dataset shape. Created a structured mapping/dictionary to systematically separate features into numerical and categorical variables for future preprocessing.

### 📅 Stage 2: Outlier Detection & Multi-Phase Data Splitting
* Goal: Clean anomalous data and establish a robust Train/Validation/Test splitting strategy.
* Status: Completed
* Description: Focusing on data integrity by identifying and removing outliers. Implementing a rigorous validation strategy by splitting the dataset into training, validation, and testing sets. Creating a comprehensive dimensions dictionary to track and verify the exact shape and size of each resulting subset.

### 📅 Stage 3: Feature Engineering & Column Transformation
* Goal: Build and apply an automated preprocessing pipeline for numerical and categorical features.
* Status: Completed
* Description: Constructed a scikit-learn ColumnTransformer to handle feature transformations in an isolated pipeline. Scaled numerical features using StandardScaler and encoded categorical variables with OneHotEncoder. Fitted the transformer strictly on the training set to prevent data leakage, transformed the train, validation, and test sets, and documented their final transformed dimensions in a structured dictionary.

### ⏳ Stage 4: Multi-Model Boosting Baselines & Evaluation
* Goal: Train base gradient boosting models (XGBoost, CatBoost, LightGBM) and evaluate their initial performance using MAE.
* Status: In Progress...
* Description: Fitting baseline models for three major gradient boosting libraries: XGBoost, CatBoost, and LightGBM on the training set. Generating predictions across training, validation, and testing sets, evaluating them using Mean Absolute Error (MAE), and compiling the benchmark results into a structured DataFrame to be exported as a CSV file.
