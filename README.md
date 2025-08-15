# AI_ML_Internship_task_7
SVM-based breast cancer classification with hyperparameter tuning, cross-validation, and decision boundary visualization.
# Breast Cancer SVM Classification

## Overview
This project uses **Support Vector Machines (SVM)** to classify breast cancer tumors as malignant (M) or benign (B) using the `radius_mean` and `texture_mean` features from the Breast Cancer dataset.  
We train models with both **Linear** and **RBF** kernels, tune hyperparameters (`C` and `gamma`), and visualize the decision boundaries.

## Steps Performed
1. **Load Dataset** (`breast-cancer.csv`)
2. **Preprocess**:
   - Encode labels (M=1, B=0)
   - Select only 2 features for visualization
   - Standardize features
3. **Model Training**:
   - Use `GridSearchCV` to tune:
     - For Linear kernel: `C`
     - For RBF kernel: `C` and `gamma`
   - 5-fold Stratified Cross-Validation
4. **Evaluation**:
   - Report best parameters and CV accuracy
5. **Visualization**:
   - Plot decision boundaries for the best model

## Results
- **Best Parameters**: (Will be printed when running script)
- **Best CV Accuracy**: ~ (depends on data)
- **Decision Boundary**:
  ![Decision Boundary](screenshots/decision_boundary.png)

## Requirements
```bash
pip install pandas numpy matplotlib scikit-learn

