# Etapa 2: Preprocesamiento y División de Datos
# Sistema de Machine Learning para Regresión - Predicción de Contaminación

# Importar las librerías necesarias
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

# Cargar el dataset (reutilizando el código de la Etapa 1)
print("\n[INFO] Cargando y procesando dataset...")
try:
    df = pd.read_csv('LSTM-Multivariate_pollution.csv')
    print(f"[OK] Dataset cargado exitosamente. Dimensiones: {df.shape}")
except FileNotFoundError:
    print("[ERROR] No se encontró el archivo 'LSTM-Multivariate_pollution.csv'")
    exit()
except Exception as e:
    print(f"[ERROR] Error al cargar el dataset: {e}")
    exit()

# Limpieza inicial (reutilizando código de Etapa 1)
df_clean = df.dropna()
print(f"[OK] Dataset limpio. Dimensiones: {df_clean.shape}")

# Procesar columna 'date' y extraerla
if 'date' in df_clean.columns:
    df_clean['date'] = pd.to_datetime(df_clean['date'])
    date_column = df_clean['date'].copy()
    df_clean = df_clean.drop('date', axis=1)
    print("[OK] Columna 'date' procesada y extraída")

# Aplicar muestreo si es necesario
if len(df_clean) > 10000:
    df_sample = df_clean.sample(n=10000, random_state=42)
    print(f"[OK] Muestreo aplicado. Nuevas dimensiones: {df_sample.shape}")
else:
    df_sample = df_clean.copy()
    print(f"[OK] No se aplicó muestreo. Dimensiones: {df_sample.shape}")

print(f"\n[INFO] Columnas disponibles: {list(df_sample.columns)}")

# 1. Definir las características (X) y la variable objetivo (y)
print("\n" + "="*60)
print("ETAPA 2: PREPROCESAMIENTO Y DIVISIÓN DE DATOS")
print("="*60)

print("\n[INFO] 1. Definiendo características y variable objetivo...")

# X serán todas las columnas excepto 'pollution'
X = df_sample.drop('pollution', axis=1)
y = df_sample['pollution']

print(f"[OK] Características (X): {X.shape}")
print(f"[OK] Variable objetivo (y): {y.shape}")
print(f"[INFO] Columnas en X: {list(X.columns)}")

# 2. Identificar tipos de columnas
print("\n[INFO] 2. Identificando tipos de columnas...")

# Identificar columnas numéricas y categóricas
numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_columns = X.select_dtypes(include=['object']).columns.tolist()

print(f"[OK] Columnas numéricas: {numeric_columns}")
print(f"[OK] Columnas categóricas: {categorical_columns}")

# Verificar que 'wnd_dir' está en las categóricas
if 'wnd_dir' in categorical_columns:
    print("[OK] Columna 'wnd_dir' identificada como categórica")
else:
    print("[WARNING] Columna 'wnd_dir' no encontrada en las categóricas")

# Mostrar información de tipos de datos
print(f"\n[INFO] Tipos de datos en X:")
print(X.dtypes)

# 3. Dividir los datos
print("\n[INFO] 3. Dividiendo datos en entrenamiento y prueba...")

# División 80% entrenamiento, 20% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42
)

print(f"[OK] División completada:")
print(f"  - X_train: {X_train.shape} (80%)")
print(f"  - X_test: {X_test.shape} (20%)")
print(f"  - y_train: {y_train.shape} (80%)")
print(f"  - y_test: {y_test.shape} (20%)")

# Verificar que la división es correcta
total_samples = len(X)
train_samples = len(X_train)
test_samples = len(X_test)
print(f"[INFO] Verificación de división:")
print(f"  - Total de muestras: {total_samples}")
print(f"  - Muestras entrenamiento: {train_samples} ({train_samples/total_samples*100:.1f}%)")
print(f"  - Muestras prueba: {test_samples} ({test_samples/total_samples*100:.1f}%)")

# 4. Crear pipeline de preprocesamiento
print("\n[INFO] 4. Creando pipeline de preprocesamiento...")

# Crear transformadores para cada tipo de columna
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(drop='first', sparse_output=False)

# Crear el ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_columns),
        ('cat', categorical_transformer, categorical_columns)
    ],
    remainder='passthrough'  # Mantener cualquier columna no especificada
)

print("[OK] Pipeline de preprocesamiento creado:")
print(f"  - StandardScaler para columnas numéricas: {numeric_columns}")
print(f"  - OneHotEncoder para columnas categóricas: {categorical_columns}")

# Aplicar el preprocesamiento a los datos de entrenamiento
print("\n[INFO] Aplicando preprocesamiento a los datos de entrenamiento...")
X_train_processed = preprocessor.fit_transform(X_train)
print(f"[OK] Datos de entrenamiento preprocesados: {X_train_processed.shape}")

# Aplicar el mismo preprocesamiento a los datos de prueba
print("[INFO] Aplicando preprocesamiento a los datos de prueba...")
X_test_processed = preprocessor.transform(X_test)
print(f"[OK] Datos de prueba preprocesados: {X_test_processed.shape}")

# Mostrar información sobre el preprocesamiento
print(f"\n[INFO] Información del preprocesamiento:")
print(f"  - Dimensiones originales X_train: {X_train.shape}")
print(f"  - Dimensiones procesadas X_train: {X_train_processed.shape}")
print(f"  - Dimensiones originales X_test: {X_test.shape}")
print(f"  - Dimensiones procesadas X_test: {X_test_processed.shape}")

# Mostrar estadísticas de las variables objetivo
print(f"\n[INFO] Estadísticas de la variable objetivo:")
print(f"  - y_train - Media: {y_train.mean():.4f}, Std: {y_train.std():.4f}")
print(f"  - y_test - Media: {y_test.mean():.4f}, Std: {y_test.std():.4f}")

# Verificar que no hay valores NaN después del preprocesamiento
print(f"\n[INFO] Verificación de valores nulos después del preprocesamiento:")
print(f"  - X_train_processed - NaN: {np.isnan(X_train_processed).sum()}")
print(f"  - X_test_processed - NaN: {np.isnan(X_test_processed).sum()}")

print(f"\n[OK] Etapa 2 completada exitosamente!")
print(f"Datos listos para el entrenamiento de modelos de machine learning")
print(f"Pipeline de preprocesamiento configurado y aplicado correctamente")
