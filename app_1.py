import streamlit as st
import pandas as pd

st.title("My First Streamlit Application")
st.write("Welcome to my machine learning application.")

data = pd.DataFrame({
"Month": ["January", "February", "March"],
"Sales": [120, 150, 180]
})
st.title("Sales Dashboard")
st.dataframe(data)
st.line_chart(data.set_index("Month"))

age = st.number_input(
"Enter the patient's age",
min_value=1,
max_value=120
)
cholesterol = st.number_input(
"Enter cholesterol level",
min_value=0.0
)
if st.button("Predict"):
    st.write("The model prediction will appear here.")

age = st.sidebar.slider("Age", 18, 80, 30)

data = pd.DataFrame({
"Student": ["John", "Mary", "Peter"],
"Score": [82, 91, 75]
})
st.table(data)

accuracy = 0.92
st.write("Model accuracy:", accuracy)

precision = 0.90
recall = 0.94
st.write(
"Precision:",
precision,
"Recall:",
recall
)