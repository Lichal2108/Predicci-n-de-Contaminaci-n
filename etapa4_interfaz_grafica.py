# Etapa 4: Creación de la Interfaz Gráfica (GUI)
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

def mostrar_resultados():
    """
    Función que ejecuta toda la lógica de machine learning y devuelve los resultados.
    Integra las etapas 1, 2 y 3 del proyecto.
    """
    print("[INFO] Iniciando proceso de machine learning...")
    
    # ETAPA 1: Carga y limpieza de datos
    print("\n[ETAPA 1] Cargando y procesando dataset...")
    try:
        df = pd.read_csv('LSTM-Multivariate_pollution.csv')
        print(f"[OK] Dataset cargado: {df.shape}")
    except FileNotFoundError:
        print("[ERROR] No se encontró el archivo 'LSTM-Multivariate_pollution.csv'")
        return None
    except Exception as e:
        print(f"[ERROR] Error al cargar el dataset: {e}")
        return None

    # Limpieza inicial
    df_clean = df.dropna()
    print(f"[OK] Dataset limpio: {df_clean.shape}")

    # Procesar columna 'date' y extraerla
    if 'date' in df_clean.columns:
        df_clean['date'] = pd.to_datetime(df_clean['date'])
        date_column = df_clean['date'].copy()
        df_clean = df_clean.drop('date', axis=1)
        print("[OK] Columna 'date' procesada y extraída")

    # Aplicar muestreo si es necesario
    if len(df_clean) > 10000:
        df_sample = df_clean.sample(n=10000, random_state=42)
        print(f"[OK] Muestreo aplicado: {df_sample.shape}")
    else:
        df_sample = df_clean.copy()
        print(f"[OK] No se aplicó muestreo: {df_sample.shape}")

    # ETAPA 2: Preprocesamiento y división de datos
    print("\n[ETAPA 2] Preprocesamiento y división de datos...")
    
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

    print(f"[OK] Datos preparados - X_train: {X_train.shape}, X_test: {X_test.shape}")

    # ETAPA 3: Definición de modelos y entrenamiento
    print("\n[ETAPA 3] Entrenamiento de modelos...")

    # Definir modelos
    models = {
        'Regresión Lineal': LinearRegression(),
        'Árbol de Decisión': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42)
    }

    # Diccionario para almacenar resultados
    results = {}

    # Bucle de entrenamiento
    for model_name, model in models.items():
        print(f"[INFO] Procesando: {model_name}")
        
        start_time = time.time()
        
        try:
            # Crear pipeline completo
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('model', model)
            ])
            
            # Validación cruzada
            cv_scores = cross_val_score(
                pipeline, X_train, y_train, 
                cv=5, scoring='neg_mean_squared_error', n_jobs=-1
            )
            cv_rmse = np.sqrt(-cv_scores.mean())
            
            # Entrenar modelo final
            pipeline.fit(X_train, y_train)
            
            # Predicciones
            y_pred = pipeline.predict(X_test)
            
            # Calcular métricas
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            
            total_time = time.time() - start_time
            
            # Almacenar resultados
            results[model_name] = {
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'cv_rmse': cv_rmse,
                'time': total_time
            }
            
            print(f"[OK] {model_name} completado en {total_time:.2f}s")
            
        except Exception as e:
            print(f"[ERROR] Error en {model_name}: {str(e)}")
            results[model_name] = {
                'mae': 0, 'rmse': 0, 'r2': 0, 'cv_rmse': 0, 'time': 0
            }

    print(f"\n[OK] Proceso completado. {len(results)} modelos evaluados.")
    return results

def crear_interfaz_grafica():
    """
    Crea la interfaz gráfica principal para mostrar los resultados.
    """
    # Crear ventana principal
    window = tk.Tk()
    window.title("Reporte de Métricas de Regresión - Predicción de Contaminación")
    window.geometry("800x600")
    window.configure(bg='#f0f0f0')
    
    # Configurar estilo
    style = ttk.Style()
    style.theme_use('clam')
    
    # Título principal
    title_label = tk.Label(
        window, 
        text="Sistema de Machine Learning para Predicción de Contaminación",
        font=('Arial', 16, 'bold'),
        bg='#f0f0f0',
        fg='#2c3e50'
    )
    title_label.pack(pady=20)
    
    # Subtítulo
    subtitle_label = tk.Label(
        window,
        text="Comparación de Modelos de Regresión",
        font=('Arial', 12),
        bg='#f0f0f0',
        fg='#7f8c8d'
    )
    subtitle_label.pack(pady=(0, 20))
    
    # Frame para la tabla
    table_frame = tk.Frame(window, bg='#f0f0f0')
    table_frame.pack(pady=20, padx=20, fill='both', expand=True)
    
    # Crear Treeview para mostrar resultados
    columns = ('Modelo', 'MAE', 'RMSE (Test)', 'R²', 'Tiempo (s)')
    tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=8)
    
    # Configurar encabezados de columnas
    tree.heading('Modelo', text='Modelo')
    tree.heading('MAE', text='MAE')
    tree.heading('RMSE (Test)', text='RMSE (Test)')
    tree.heading('R²', text='R²')
    tree.heading('Tiempo (s)', text='Tiempo (s)')
    
    # Configurar ancho de columnas
    tree.column('Modelo', width=150, anchor='w')
    tree.column('MAE', width=100, anchor='center')
    tree.column('RMSE (Test)', width=120, anchor='center')
    tree.column('R²', width=100, anchor='center')
    tree.column('Tiempo (s)', width=100, anchor='center')
    
    # Scrollbar para la tabla
    scrollbar = ttk.Scrollbar(table_frame, orient='vertical', command=tree.yview)
    tree.configure(yscrollcommand=scrollbar.set)
    
    # Posicionar tabla y scrollbar
    tree.pack(side='left', fill='both', expand=True)
    scrollbar.pack(side='right', fill='y')
    
    # Frame para botones
    button_frame = tk.Frame(window, bg='#f0f0f0')
    button_frame.pack(pady=20)
    
    def actualizar_resultados():
        """Función para actualizar los resultados en la tabla"""
        # Limpiar tabla
        for item in tree.get_children():
            tree.delete(item)
        
        # Mostrar mensaje de carga
        loading_label = tk.Label(
            window,
            text="Procesando datos y entrenando modelos...",
            font=('Arial', 10),
            bg='#f0f0f0',
            fg='#e74c3c'
        )
        loading_label.pack(pady=10)
        window.update()
        
        # Obtener resultados
        resultados = mostrar_resultados()
        
        # Ocultar mensaje de carga
        loading_label.destroy()
        
        if resultados:
            # Poblar tabla con resultados
            for modelo, metricas in resultados.items():
                tree.insert('', 'end', values=(
                    modelo,
                    f"{metricas['mae']:.4f}",
                    f"{metricas['rmse']:.4f}",
                    f"{metricas['r2']:.4f}",
                    f"{metricas['time']:.2f}"
                ))
            
            # Resaltar el mejor modelo (menor RMSE)
            mejor_modelo = min(resultados.items(), key=lambda x: x[1]['rmse'])
            mejor_index = list(resultados.keys()).index(mejor_modelo[0])
            
            # Añadir etiqueta de mejor modelo
            best_label = tk.Label(
                window,
                text=f"🏆 Mejor modelo: {mejor_modelo[0]} (RMSE: {mejor_modelo[1]['rmse']:.4f})",
                font=('Arial', 10, 'bold'),
                bg='#f0f0f0',
                fg='#27ae60'
            )
            best_label.pack(pady=10)
            
        else:
            # Mostrar error
            error_label = tk.Label(
                window,
                text="❌ Error al procesar los datos. Verifique que el archivo CSV esté disponible.",
                font=('Arial', 10),
                bg='#f0f0f0',
                fg='#e74c3c'
            )
            error_label.pack(pady=10)
    
    # Botón para actualizar resultados
    update_button = tk.Button(
        button_frame,
        text="🔄 Actualizar Resultados",
        command=actualizar_resultados,
        font=('Arial', 12, 'bold'),
        bg='#3498db',
        fg='white',
        padx=20,
        pady=10,
        relief='raised',
        bd=2
    )
    update_button.pack(side='left', padx=10)
    
    # Botón para cerrar
    close_button = tk.Button(
        button_frame,
        text="❌ Cerrar",
        command=window.destroy,
        font=('Arial', 12, 'bold'),
        bg='#e74c3c',
        fg='white',
        padx=20,
        pady=10,
        relief='raised',
        bd=2
    )
    close_button.pack(side='left', padx=10)
    
    # Información adicional
    info_label = tk.Label(
        window,
        text="💡 Haga clic en 'Actualizar Resultados' para ejecutar el análisis de machine learning",
        font=('Arial', 9),
        bg='#f0f0f0',
        fg='#7f8c8d'
    )
    info_label.pack(pady=(0, 20))
    
    return window

def main():
    """
    Función principal que ejecuta la aplicación.
    """
    print("="*70)
    print("SISTEMA DE MACHINE LEARNING - INTERFAZ GRÁFICA")
    print("="*70)
    print("[INFO] Iniciando interfaz gráfica...")
    
    try:
        # Crear y mostrar la interfaz
        window = crear_interfaz_grafica()
        
        print("[OK] Interfaz gráfica creada exitosamente")
        print("[INFO] La ventana se abrirá en unos segundos...")
        
        # Iniciar el bucle principal de la GUI
        window.mainloop()
        
    except Exception as e:
        print(f"[ERROR] Error al crear la interfaz gráfica: {str(e)}")
        print("[INFO] Intentando ejecutar en modo consola...")
        
        # Fallback: ejecutar solo la función de resultados
        resultados = mostrar_resultados()
        if resultados:
            print("\n" + "="*50)
            print("RESULTADOS (Modo Consola)")
            print("="*50)
            print(f"{'Modelo':<20} {'MAE':<10} {'RMSE':<10} {'R²':<10} {'Tiempo':<10}")
            print("-" * 60)
            for modelo, metricas in resultados.items():
                print(f"{modelo:<20} {metricas['mae']:<10.4f} {metricas['rmse']:<10.4f} "
                      f"{metricas['r2']:<10.4f} {metricas['time']:<10.2f}")

if __name__ == "__main__":
    main()
