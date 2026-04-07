import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Credit Risk Dashboard", layout="wide")

st.title("💳 Credit Risk Analysis Dashboard")

# Load dataset
df = pd.read_csv("credit_risk_dataset.csv")

# Show data
st.subheader("📊 Dataset Preview")
st.write(df.head())

# Loan Status Count
st.subheader("📌 Loan Status Distribution")
fig, ax = plt.subplots()
sns.countplot(x='loan_status', data=df, ax=ax)
st.pyplot(fig)

# Income vs Loan
st.subheader("💰 Income vs Loan Amount")
fig2, ax2 = plt.subplots()
sns.scatterplot(x='person_income', y='loan_amnt', hue='loan_status', data=df, ax=ax2)
st.pyplot(fig2)

# Filter
st.subheader("🎯 Filter by Age")
age = st.slider("Select Age", int(df.person_age.min()), int(df.person_age.max()))
filtered = df[df.person_age == age]

st.write(filtered)

st.success("Dashboard Running Successfully 🚀")