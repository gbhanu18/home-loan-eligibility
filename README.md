# Home Loan Eligibility Prediction

**Live demo:** https://home-loan-eligibility.streamlit.app

Predicts home loan default risk and marks applicants as Eligible or Manual review.

## Highlights
- Combined 7 related data files (307,511 loan applications)
- Compared Logistic Regression, Decision Tree, Random Forest and Gradient Boosting
- Final model: Gradient Boosting, test ROC AUC 0.763
- External credit scores are the strongest factors

## Tools
Python, pandas, scikit-learn, Streamlit

## Limitations
This is a demo, not a real lending tool. The form takes only a few inputs, and the model catches about half of defaulters.

## Dataset
Home Credit loan data (7 CSV files). The files are not included in this repository because of their size.

Source: https://www.kaggle.com/c/home-credit-default-risk

To run the notebook, download the data and update the file paths in the loading cell.
