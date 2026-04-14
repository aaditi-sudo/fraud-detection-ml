# Financial Fraud Detection using Machine Learning

##  Problem
Detect fraudulent transactions from financial data.

##  Data Analysis
- Fraud rate is very low (~1%)
- Fraud occurs more at night
- Certain categories are riskier

##  Feature Engineering
- Created features like:
  - is_night
  - amt_log
  - category_risk

##  Models Used
- Logistic Regression
- Random Forest
- XGBoost
- SMOTE (for class imbalance)

##  Results
- Improved fraud detection recall
- Model identified key features like amount and time

##  Tech Stack
Python, Pandas, NumPy, Scikit-learn, XGBoost, Imbalanced-learn