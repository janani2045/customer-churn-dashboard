import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# LOAD FILES
# -----------------------------
model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")
df = pd.read_csv("data/processed/cleaned_data.csv")

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Churn Analytics Dashboard", layout="wide")

# -----------------------------
# TITLE
# -----------------------------
st.title("Customer Churn Analytics Dashboard")
st.markdown("Business insights and churn prediction system")

# -----------------------------
# SECTION 1: KPIs
# -----------------------------
st.subheader("Key Metrics")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Customers", len(df))

with col2:
    churn_rate = df['Churn'].mean() * 100
    st.metric("Churn Rate", f"{churn_rate:.2f}%")

with col3:
    avg_revenue = df['MonthlyCharges'].mean()
    st.metric("Avg Monthly Revenue", f"₹{avg_revenue:.2f}")

st.markdown("---")

# -----------------------------
# SECTION 2: BASIC CHARTS
# -----------------------------
st.subheader("Customer Insights")

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    df['Churn'].value_counts().plot(kind='bar', ax=ax)
    ax.set_title("Churn Distribution")
    ax.set_xlabel("Churn (0 = No, 1 = Yes)")
    st.pyplot(fig)

with col2:
    fig, ax = plt.subplots()
    df.boxplot(column='MonthlyCharges', by='Churn', ax=ax)
    ax.set_title("Monthly Charges vs Churn")
    st.pyplot(fig)

st.markdown("---")

# -----------------------------
# SECTION 3: INPUT FORM
# -----------------------------
st.subheader("Predict Customer Churn")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.number_input("Monthly Charges", 0.0, 10000.0, 500.0)

with col2:
    total = st.number_input("Total Charges", 0.0, 100000.0, 5000.0)
    senior = st.selectbox("Senior Citizen", [0, 1])

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
clv = monthly * tenure
engagement = tenure / 72 if tenure != 0 else 0
avg = total / (tenure + 1)

input_dict = {
    'tenure': tenure,
    'MonthlyCharges': monthly,
    'TotalCharges': total,
    'SeniorCitizen': senior,
    'CLV': clv,
    'EngagementScore': engagement,
    'AvgCharges': avg
}

input_df = pd.DataFrame([input_dict])
input_df = input_df.reindex(columns=columns, fill_value=0)

# -----------------------------
# SECTION 4: PREDICTION
# -----------------------------
if st.button("Run Prediction"):

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.markdown("---")
    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.error("High Risk of Churn")
        else:
            st.success("Customer Likely to Stay")

    with col2:
        st.metric("Churn Probability", f"{probability*100:.2f}%")

    # Recommendation
    st.subheader("Business Recommendation")

    if prediction == 1:
        st.write("• Offer targeted discounts")
        st.write("• Improve customer engagement")
        st.write("• Provide loyalty incentives")
    else:
        st.write("• Maintain customer relationship")
        st.write("• Upsell premium services")

# -----------------------------
# SECTION 5: ADVANCED ANALYTICS
# -----------------------------
st.markdown("---")
st.subheader("Advanced Analytics")

col1, col2 = st.columns(2)

# Pie Chart
with col1:
    fig, ax = plt.subplots()
    df['Churn'].value_counts().plot(
        kind='pie',
        autopct='%1.1f%%',
        labels=['No Churn', 'Churn'],
        ax=ax
    )
    ax.set_ylabel("")
    ax.set_title("Customer Churn Ratio")
    st.pyplot(fig)

# Tenure Distribution
with col2:
    fig, ax = plt.subplots()
    df['tenure'].hist(bins=20, ax=ax)
    ax.set_title("Customer Tenure Distribution")
    ax.set_xlabel("Months")
    st.pyplot(fig)

# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------
st.subheader("Top Factors Influencing Churn")

importance = model.feature_importances_

feat_imp = pd.DataFrame({
    'Feature': columns,
    'Importance': importance
})

feat_imp = feat_imp.sort_values(by='Importance', ascending=False).head(10)

fig, ax = plt.subplots()
ax.barh(feat_imp['Feature'], feat_imp['Importance'])
ax.invert_yaxis()
ax.set_title("Top 10 Important Features")
st.pyplot(fig)

# -----------------------------
# EXTRA INSIGHT
# -----------------------------
st.subheader("Customer Value Distribution")

fig, ax = plt.subplots()
ax.scatter(df['tenure'], df['MonthlyCharges'])
ax.set_xlabel("Tenure")
ax.set_ylabel("Monthly Charges")
ax.set_title("Revenue vs Tenure")
st.pyplot(fig)