# Etapa 1: Configuración, Carga y Limpieza de Datos
# Sistema de Machine Learning para Regresión - Predicción de Contaminación

# 1. Importar las librerías necesarias
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tkinter as tk
from tkinter import ttk

print("[OK] Librerías importadas correctamente")

# 2. Cargar el dataset
print("\n[INFO] Cargando dataset...")
try:
    df = pd.read_csv('LSTM-Multivariate_pollution.csv')
    print(f"[OK] Dataset cargado exitosamente. Dimensiones: {df.shape}")
except FileNotFoundError:
    print("[ERROR] No se encontró el archivo 'LSTM-Multivariate_pollution.csv'")
    print("Asegúrate de que el archivo esté en el directorio actual")
    exit()
except Exception as e:
    print(f"[ERROR] Error al cargar el dataset: {e}")
    exit()

# 3. Limpieza inicial
print("\n[INFO] Realizando limpieza inicial...")

# Mostrar información inicial del dataset
print(f"Dimensiones originales: {df.shape}")
print(f"Valores nulos por columna:")
print(df.isnull().sum())

# Eliminar filas con valores nulos (NaN)
df_clean = df.dropna()
print(f"Dimensiones después de eliminar NaN: {df_clean.shape}")

# Analizar y convertir la columna 'date' a datetime
if 'date' in df_clean.columns:
    print(f"\n[INFO] Procesando columna 'date'...")
    print(f"Tipo original de 'date': {df_clean['date'].dtype}")
    print(f"Primeras 5 fechas: {df_clean['date'].head()}")
    
    # Convertir a datetime
    df_clean['date'] = pd.to_datetime(df_clean['date'])
    print(f"Tipo después de conversión: {df_clean['date'].dtype}")
    
    # Extraer la columna 'date' del dataframe principal
    date_column = df_clean['date'].copy()
    df_clean = df_clean.drop('date', axis=1)
    print("[OK] Columna 'date' extraída y guardada por separado")
else:
    print("[WARNING] No se encontró columna 'date' en el dataset")
    date_column = None

# Verificar que 'pollution' existe como variable objetivo
if 'pollution' not in df_clean.columns:
    print("[ERROR] No se encontró la columna 'pollution' en el dataset")
    print(f"Columnas disponibles: {list(df_clean.columns)}")
    exit()

print(f"[OK] Variable objetivo 'pollution' encontrada")
print(f"Estadísticas de 'pollution':")
print(df_clean['pollution'].describe())

# 4. Muestreo de datos
print(f"\n[INFO] Aplicando muestreo...")
print(f"Filas actuales: {len(df_clean)}")

if len(df_clean) > 10000:
    print("El dataset tiene más de 10,000 filas. Aplicando muestreo aleatorio...")
    df_sample = df_clean.sample(n=10000, random_state=42)
    print(f"[OK] Muestreo aplicado. Nuevas dimensiones: {df_sample.shape}")
else:
    print("El dataset tiene 10,000 filas o menos. No se aplica muestreo.")
    df_sample = df_clean.copy()

# 5. Mostrar resumen
print("\n" + "="*60)
print("RESUMEN DEL DATASET LIMPIO")
print("="*60)

print("\n[INFO] Primeras 5 filas del dataframe limpio:")
print(df_sample.head())

print(f"\n[INFO] Información general del dataset:")
print(df_sample.info())

print(f"\n[INFO] Estadísticas descriptivas:")
print(df_sample.describe())

print(f"\n[INFO] Variable objetivo 'pollution':")
print(f"  - Media: {df_sample['pollution'].mean():.4f}")
print(f"  - Desviación estándar: {df_sample['pollution'].std():.4f}")
print(f"  - Mínimo: {df_sample['pollution'].min():.4f}")
print(f"  - Máximo: {df_sample['pollution'].max():.4f}")

print(f"\n[OK] Etapa 1 completada exitosamente!")
print(f"Dataset final listo para modelado: {df_sample.shape}")
print(f"Columnas disponibles: {list(df_sample.columns)}")
