# Etapa 3: Definición de Modelos y Entrenamiento
# Sistema de Machine Learning para Regresión - Predicción de Contaminación

# Importar las librerías necesarias
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tkinter as tk
from tkinter import ttk
import time

print("[OK] Librerías importadas correctamente")

# Cargar y procesar el dataset (reutilizando código de etapas anteriores)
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

# Limpieza inicial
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

# Definir características y variable objetivo
X = df_sample.drop('pollution', axis=1)
y = df_sample['pollution']

# Identificar tipos de columnas
numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_columns = X.select_dtypes(include=['object']).columns.tolist()

# Dividir los datos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Crear pipeline de preprocesamiento
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(drop='first', sparse_output=False)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_columns),
        ('cat', categorical_transformer, categorical_columns)
    ],
    remainder='passthrough'
)

print(f"\n[INFO] Datos preparados:")
print(f"  - X_train: {X_train.shape}")
print(f"  - X_test: {X_test.shape}")
print(f"  - y_train: {y_train.shape}")
print(f"  - y_test: {y_test.shape}")

print("\n" + "="*70)
print("ETAPA 3: DEFINICIÓN DE MODELOS Y ENTRENAMIENTO")
print("="*70)

# 1. Definir los 4 modelos con hiperparámetros por defecto
print("\n[INFO] 1. Definiendo modelos...")

# Caja Blanca 1: Regresión Lineal
linear_model = LinearRegression()

# Caja Blanca 2: Árbol de Decisión
tree_model = DecisionTreeRegressor(random_state=42)

# Caja Negra 1: Random Forest
forest_model = RandomForestRegressor(random_state=42)

# Caja Negra 2: Gradient Boosting
gradient_model = GradientBoostingRegressor(random_state=42)

print("[OK] Modelos definidos correctamente")

# 2. Crear diccionario de modelos
print("\n[INFO] 2. Creando diccionario de modelos...")

models = {
    'Regresión Lineal (Caja Blanca 1)': linear_model,
    'Árbol de Decisión (Caja Blanca 2)': tree_model,
    'Random Forest (Caja Negra 1)': forest_model,
    'Gradient Boosting (Caja Negra 2)': gradient_model
}

print(f"[OK] Diccionario creado con {len(models)} modelos:")
for name in models.keys():
    print(f"  - {name}")

# 3. Iterar y entrenar modelos
print("\n[INFO] 3. Iniciando entrenamiento y evaluación de modelos...")
print("="*70)

# Diccionario para almacenar resultados
results = {}

# Bucle principal de entrenamiento
for model_name, model in models.items():
    print(f"\n[INFO] Procesando: {model_name}")
    print("-" * 50)
    
    # Iniciar medición de tiempo total
    start_time_total = time.time()
    
    try:
        # Crear pipeline completo (preprocesador + modelo)
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('model', model)
        ])
        
        # Aplicar Validación Cruzada (K=5) en el conjunto de entrenamiento
        print("[INFO] Aplicando validación cruzada (K=5)...")
        start_time_cv = time.time()
        cv_scores = cross_val_score(
            pipeline, 
            X_train, y_train, 
            cv=5, 
            scoring='neg_mean_squared_error',
            n_jobs=-1  # Usar todos los núcleos disponibles
        )
        cv_time = time.time() - start_time_cv
        
        # Calcular RMSE promedio de la validación cruzada
        cv_rmse = np.sqrt(-cv_scores.mean())
        cv_std = np.sqrt(cv_scores.std())
        
        print(f"[OK] Validación cruzada completada en {cv_time:.2f} segundos:")
        print(f"  - RMSE promedio: {cv_rmse:.4f} ± {cv_std:.4f}")
        
        # Entrenar el modelo final con todos los datos de entrenamiento
        print("[INFO] Entrenando modelo final...")
        start_time_train = time.time()
        pipeline.fit(X_train, y_train)
        train_time = time.time() - start_time_train
        print(f"[OK] Modelo entrenado exitosamente en {train_time:.2f} segundos")
        
        # Realizar predicciones en el conjunto de prueba
        print("[INFO] Realizando predicciones en conjunto de prueba...")
        start_time_pred = time.time()
        y_pred = pipeline.predict(X_test)
        pred_time = time.time() - start_time_pred
        print(f"[OK] Predicciones completadas en {pred_time:.2f} segundos: {len(y_pred)} predicciones")
        
        # Calcular métricas de regresión finales
        print("[INFO] Calculando métricas de evaluación...")
        
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        # Tiempo total de procesamiento
        total_time = time.time() - start_time_total
        
        print(f"[OK] Métricas calculadas:")
        print(f"  - MAE: {mae:.4f}")
        print(f"  - MSE: {mse:.4f}")
        print(f"  - RMSE: {rmse:.4f}")
        print(f"  - R²: {r2:.4f}")
        print(f"  - Tiempo total: {total_time:.2f} segundos")
        
        # Almacenar resultados
        results[model_name] = {
            'cv_rmse_mean': cv_rmse,
            'cv_rmse_std': cv_std,
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'total_time': total_time,
            'cv_time': cv_time,
            'train_time': train_time,
            'pred_time': pred_time,
            'model_type': 'Caja Blanca' if 'Caja Blanca' in model_name else 'Caja Negra'
        }
        
        print(f"[OK] {model_name} procesado exitosamente")
        
    except Exception as e:
        total_time = time.time() - start_time_total
        print(f"[ERROR] Error procesando {model_name}: {str(e)}")
        results[model_name] = {
            'error': str(e),
            'total_time': total_time,
            'model_type': 'Caja Blanca' if 'Caja Blanca' in model_name else 'Caja Negra'
        }

# 4. Mostrar resultados organizados
print("\n" + "="*70)
print("RESULTADOS FINALES - COMPARACIÓN DE MODELOS")
print("="*70)

# Crear tabla de resultados
print(f"\n{'Modelo':<35} {'Tipo':<12} {'CV-RMSE':<12} {'MAE':<10} {'RMSE':<10} {'R²':<10} {'Tiempo(s)':<10}")
print("-" * 100)

for model_name, metrics in results.items():
    if 'error' not in metrics:
        print(f"{model_name:<35} {metrics['model_type']:<12} "
              f"{metrics['cv_rmse_mean']:<12.4f} {metrics['mae']:<10.4f} "
              f"{metrics['rmse']:<10.4f} {metrics['r2']:<10.4f} {metrics['total_time']:<10.2f}")
    else:
        print(f"{model_name:<35} {'ERROR':<12} {'N/A':<12} {'N/A':<10} {'N/A':<10} {'N/A':<10} {metrics.get('total_time', 'N/A'):<10.2f}")

# Encontrar el mejor modelo basado en RMSE
print(f"\n[INFO] Análisis de resultados:")
print("-" * 50)

valid_results = {k: v for k, v in results.items() if 'error' not in v}
if valid_results:
    # Mejor modelo por RMSE
    best_rmse_model = min(valid_results.items(), key=lambda x: x[1]['rmse'])
    print(f"[GANADOR] Mejor modelo por RMSE: {best_rmse_model[0]}")
    print(f"   RMSE: {best_rmse_model[1]['rmse']:.4f}")
    
    # Mejor modelo por R²
    best_r2_model = max(valid_results.items(), key=lambda x: x[1]['r2'])
    print(f"[GANADOR] Mejor modelo por R²: {best_r2_model[0]}")
    print(f"   R²: {best_r2_model[1]['r2']:.4f}")
    
    # Mejor modelo por validación cruzada
    best_cv_model = min(valid_results.items(), key=lambda x: x[1]['cv_rmse_mean'])
    print(f"[GANADOR] Mejor modelo por validación cruzada: {best_cv_model[0]}")
    print(f"   CV-RMSE: {best_cv_model[1]['cv_rmse_mean']:.4f}")
    
    # Mejor modelo por tiempo de procesamiento
    fastest_model = min(valid_results.items(), key=lambda x: x[1]['total_time'])
    print(f"[GANADOR] Modelo más rápido: {fastest_model[0]}")
    print(f"   Tiempo: {fastest_model[1]['total_time']:.2f} segundos")
    
    # Comparación de tipos de modelo
    caja_blanca_results = {k: v for k, v in valid_results.items() if v['model_type'] == 'Caja Blanca'}
    caja_negra_results = {k: v for k, v in valid_results.items() if v['model_type'] == 'Caja Negra'}
    
    if caja_blanca_results:
        avg_cb_rmse = np.mean([v['rmse'] for v in caja_blanca_results.values()])
        avg_cb_time = np.mean([v['total_time'] for v in caja_blanca_results.values()])
        print(f"\n[ESTADISTICA] Promedio RMSE Caja Blanca: {avg_cb_rmse:.4f}")
        print(f"[ESTADISTICA] Promedio Tiempo Caja Blanca: {avg_cb_time:.2f} segundos")
    
    if caja_negra_results:
        avg_cn_rmse = np.mean([v['rmse'] for v in caja_negra_results.values()])
        avg_cn_time = np.mean([v['total_time'] for v in caja_negra_results.values()])
        print(f"[ESTADISTICA] Promedio RMSE Caja Negra: {avg_cn_rmse:.4f}")
        print(f"[ESTADISTICA] Promedio Tiempo Caja Negra: {avg_cn_time:.2f} segundos")
    
    # Análisis de eficiencia (precisión vs tiempo)
    print(f"\n[INFO] Análisis de eficiencia (RMSE vs Tiempo):")
    print("-" * 50)
    for model_name, metrics in valid_results.items():
        efficiency = metrics['rmse'] / metrics['total_time']  # RMSE por segundo
        print(f"  - {model_name}: {efficiency:.4f} RMSE/seg")

print(f"\n[OK] Etapa 3 completada exitosamente!")
print(f"Se evaluaron {len(models)} modelos con validación cruzada y métricas finales")
print(f"Los datos están listos para la siguiente etapa del proyecto")
