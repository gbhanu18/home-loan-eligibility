import joblib
import numpy as np
import pandas as pd
import streamlit as st

art = joblib.load('home_loan_model.joblib')
model, features = art['pipeline'], art['features']

st.title('Home Loan Eligibility Check (Demo)')
income = st.number_input('Yearly income', 10000, 10000000, 150000)
credit = st.number_input('Loan amount', 10000, 5000000, 500000)
annuity = st.number_input('Loan annuity', 1000, 500000, 25000)
age = st.slider('Age', 20, 70, 35)
years = st.slider('Years employed', 0, 45, 5)
score2 = st.slider('External score 2', 0.0, 1.0, 0.5)
score3 = st.slider('External score 3', 0.0, 1.0, 0.5)

if st.button('Check'):
    row = pd.DataFrame([{f: np.nan for f in features}])
    text_cols = model.named_steps['prep'].transformers_[1][2]
    row[text_cols] = row[text_cols].astype(object)

    values = {'AMT_INCOME_TOTAL': income, 'AMT_CREDIT': credit, 'AMT_ANNUITY': annuity,
              'DAYS_BIRTH': -age * 365, 'DAYS_EMPLOYED': -years * 365,
              'EXT_SOURCE_2': score2, 'EXT_SOURCE_3': score3,
              'CREDIT_INCOME_RATIO': credit / income}
    for col, value in values.items():
        row[col] = value

    risk = model.predict_proba(row)[0, 1]
    st.write('Risk score:', round(float(risk), 3))
    if risk >= art['threshold']:
        st.warning('Manual review')
    else:
        st.success('Eligible')