# Sistema de Machine Learning - Predicción de Contaminación

## 📋 Descripción del Proyecto

Este proyecto implementa un sistema completo de machine learning para la predicción de contaminación atmosférica utilizando múltiples algoritmos de regresión. El sistema incluye una interfaz gráfica intuitiva que permite visualizar y comparar el rendimiento de diferentes modelos.

## 🎯 Objetivos

- Implementar un pipeline completo de machine learning
- Comparar el rendimiento de 4 algoritmos de regresión diferentes
- Crear una interfaz gráfica para visualización de resultados
- Evaluar métricas de precisión y tiempo de procesamiento

## 🚀 Características

### Algoritmos Implementados
1. **Regresión Lineal** (Caja Blanca)
2. **Árbol de Decisión** (Caja Blanca)
3. **Random Forest** (Caja Negra)
4. **Gradient Boosting** (Caja Negra)

### Métricas de Evaluación
- **MAE** (Error Absoluto Medio)
- **RMSE** (Raíz del Error Cuadrático Medio)
- **R²** (Coeficiente de Determinación)
- **Tiempo de Procesamiento**

### Funcionalidades
- ✅ Carga y limpieza automática de datos
- ✅ Preprocesamiento inteligente (escalado + codificación)
- ✅ Validación cruzada (K=5)
- ✅ Interfaz gráfica interactiva
- ✅ Comparación visual de modelos
- ✅ Identificación automática del mejor modelo

## 📁 Estructura del Proyecto

```
proyecto/
├── LSTM-Multivariate_pollution.csv    # Dataset original
├── sistema_ml_completo.py             # Sistema completo integrado
├── etapa1_configuracion_datos.py      # Etapa 1: Carga y limpieza
├── etapa2_preprocesamiento.py         # Etapa 2: Preprocesamiento
├── etapa3_entrenamiento_modelos.py    # Etapa 3: Entrenamiento
├── etapa4_interfaz_grafica.py         # Etapa 4: Interfaz gráfica
├── demo_resultados.py                 # Demo en consola
└── README.md                          # Este archivo
```

## 🛠️ Instalación y Uso

### Requisitos
- Python 3.7+
- pandas
- numpy
- scikit-learn
- tkinter (incluido con Python)

### Instalación de Dependencias
```bash
pip install pandas numpy scikit-learn
```

### Ejecución

#### Opción 1: Sistema Completo (Recomendado)
```bash
python sistema_ml_completo.py
```

#### Opción 2: Ejecutar por Etapas
```bash
# Etapa 1: Carga y limpieza
python etapa1_configuracion_datos.py

# Etapa 2: Preprocesamiento
python etapa2_preprocesamiento.py

# Etapa 3: Entrenamiento
python etapa3_entrenamiento_modelos.py

# Etapa 4: Interfaz gráfica
python etapa4_interfaz_grafica.py
```

#### Opción 3: Demo en Consola
```bash
python demo_resultados.py
```

## 📊 Resultados Típicos

| Modelo | MAE | RMSE | R² | Tiempo(s) |
|--------|-----|------|----|-----------| 
| **Gradient Boosting** | 52.59 | **73.80** | **0.3178** | **1.45** |
| Random Forest | 52.08 | 74.54 | 0.3040 | 7.73 |
| Regresión Lineal | 58.42 | 78.85 | 0.2212 | 3.98 |
| Árbol de Decisión | 67.73 | 103.13 | -0.3323 | 2.97 |

**🏆 Mejor Modelo:** Gradient Boosting (mejor precisión y velocidad)

## 🔧 Configuración Avanzada

### Modificar Parámetros de Modelos
Edita el diccionario `models` en el archivo principal:

```python
models = {
    'Regresión Lineal': LinearRegression(),
    'Árbol de Decisión': DecisionTreeRegressor(random_state=42, max_depth=10),
    'Random Forest': RandomForestRegressor(random_state=42, n_estimators=100),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42, n_estimators=100)
}
```

### Cambiar Tamaño de Muestreo
Modifica la línea de muestreo en la función `ejecutar_machine_learning()`:

```python
# Cambiar de 10000 a otro valor
if len(df_clean) > 10000:
    df_sample = df_clean.sample(n=10000, random_state=42)
```

## 📈 Interpretación de Resultados

### Métricas de Precisión
- **MAE**: Error promedio en las mismas unidades que la variable objetivo
- **RMSE**: Penaliza más los errores grandes
- **R²**: Proporción de varianza explicada (0-1, mayor es mejor)

### Tiempo de Procesamiento
- **Entrenamiento**: Tiempo para ajustar el modelo
- **Predicción**: Tiempo para hacer predicciones
- **Total**: Tiempo completo del proceso

## 🐛 Solución de Problemas

### Error: "Archivo CSV no encontrado"
- Verifica que `LSTM-Multivariate_pollution.csv` esté en el directorio del proyecto
- Asegúrate de ejecutar el script desde el directorio correcto

### Error: "No se puede importar sklearn"
```bash
pip install --upgrade scikit-learn
```

### Error de Codificación (Windows)
- El sistema maneja automáticamente los problemas de codificación
- Si persisten, ejecuta en modo consola: `python demo_resultados.py`

## 📝 Notas Técnicas

### Pipeline de Preprocesamiento
1. **Eliminación de valores nulos**
2. **Conversión de fechas a datetime**
3. **Muestreo aleatorio** (si > 10,000 filas)
4. **Estandarización** de variables numéricas
5. **Codificación one-hot** de variables categóricas

### Validación Cruzada
- **K=5 folds** para estimación robusta del rendimiento
- **Scoring**: neg_mean_squared_error
- **Paralelización**: n_jobs=-1 (todos los núcleos)

## 🤝 Contribuciones

Este proyecto fue desarrollado como parte de un sistema educativo de machine learning. Las mejoras y sugerencias son bienvenidas.

## 📄 Licencia

Este proyecto es de uso educativo y de demostración.

---

**Desarrollado con ❤️ usando Python, scikit-learn y tkinter**
