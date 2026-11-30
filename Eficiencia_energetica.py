import numpy as np
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression as lr
st.write(''' # Predicción de eficiencia energética ''')
st.image("imagen_eficiencia_energetica.jpeg", caption="Turbina eólica.")
st.header('Datos de evaluación')
def user_input_features():
  velocidad = st.number_input('Velocidad del viento (m/s):', min_value=0.0, max_value=50.0, value=12.0)
  temperatura = st.number_input('Temperatura ambiente (°C):', min_value=-10.0, max_value=50.0, value=20.0)
  presion = st.number_input('Presión atmosférica (hPa):', min_value=900.0, max_value=1100.0, value=1005.0)
  user_input_data = {
      'Velocidad_Viento_ms': velocidad,
      'Temperatura_Ambiente_C': temperatura,
      'Presion_Atmosferica_hPa': presion
  }
  features = pd.DataFrame(user_input_data, index=[0])
  return features
df = user_input_features()

fitness = pd.read_csv('Energia_eolica_ODS7_2.csv', encoding='latin-1')
fitness['Velocidad_Viento_ms'] = fitness['Velocidad_Viento_ms'].replace(np.nan, fitness['Velocidad_Viento_ms'].mean())
fitness['Temperatura_Ambiente_C'] = fitness['Temperatura_Ambiente_C'].replace(np.nan, fitness['Temperatura_Ambiente_C'].mean())
fitness['Eficiencia_Energetica_kWh'] = fitness['Eficiencia_Energetica_kWh'].replace(np.nan, fitness['Eficiencia_Energetica_kWh'].mean())

X = fitness[['Velocidad_Viento_ms', 'Temperatura_Ambiente_C', 'Presion_Atmosferica_hPa']]
Y = fitness['Eficiencia_Energetica_kWh']

modelo = lr()
modelo.fit(X, Y)
prediction = modelo.predict(df)

st.subheader('Predicción')
st.write('Eficiencia energética esperada:')
st.write(prediction[0], 'kWh')
