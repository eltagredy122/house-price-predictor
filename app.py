import joblib
import pandas as pd
import streamlit as st

# Load the saved model and feature column names
saved_data = joblib.load('model.joblib')
model = saved_data['model']
model_columns = saved_data['columns']

# Page title and description
st.title('California House Price Predictor')
st.write('Enter the house details below to estimate its market value.')

# User input fields
longitude = st.number_input('Longitude', value=-122.23)
latitude = st.number_input('Latitude', value=37.88)
housing_median_age = st.number_input('Housing Median Age (Years)', value=30.0)
total_rooms = st.number_input('Total Rooms', value=2000.0)
total_bedrooms = st.number_input('Total Bedrooms', value=400.0)
population = st.number_input('Population', value=1000.0)
households = st.number_input('Households', value=350.0)
median_income = st.number_input(
    'Median Income (in tens of thousands $)', value=4.5
)
ocean_proximity = st.selectbox(
    'Ocean Proximity',
    ['<1H OCEAN', 'INLAND', 'NEAR BAY', 'NEAR OCEAN', 'ISLAND'],
)

# Predict button
if st.button('Predict Price'):
  # Put user inputs into a single-row DataFrame
  input_df = pd.DataFrame([{
      'longitude': longitude,
      'latitude': latitude,
      'housing_median_age': housing_median_age,
      'total_rooms': total_rooms,
      'total_bedrooms': total_bedrooms,
      'population': population,
      'households': households,
      'median_income': median_income,
      'ocean_proximity': ocean_proximity,
  }])

  # Encode categorical feature and match training column order
  input_df = pd.get_dummies(input_df, columns=['ocean_proximity'])
  input_df = input_df.reindex(columns=model_columns, fill_value=0)

  # Make prediction and display result
  prediction = model.predict(input_df)[0]
  st.success(f'Estimated House Price: ${prediction:,.2f}')