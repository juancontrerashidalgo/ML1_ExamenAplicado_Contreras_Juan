# ML1_ExamenAplicado_Contreras_Juan

Examen aplicado de **Machine Learning I** Sesion: tIIAD1008-01 (Ingeniería en Inteligencia Artificial, Universidad Mayor).
Estudiante: Juan Contreras Hidalgo, Rut: 20.600.105-4 · Docente: Danilo Alberto Gómez.

## Dataset

- **Nombre:** California Housing Prices (censo de California de 1990)
- **Fuente / URL:** Kaggle — https://www.kaggle.com/datasets/camnugent/california-housing-prices
- **Tamaño:** 20.640 filas (distritos censales) × 10 columnas
- **Variable objetivo:** `median_house_value` (valor mediano de la vivienda del distrito, USD)
- **Tipo de tarea:** regresión
- El archivo está en `datos/housing.csv`. Si no está, el notebook lo descarga de un espejo público en GitHub con el mismo contenido.

## Metodología resumida

1. **EDA:** revisión de tipos y estadísticos, faltantes (1 % en `total_bedrooms`), outliers con IQR, distribución del objetivo (skewness 0,98, sin transformación), correlaciones, scatter, violin plot, mapa y pairplot.
2. **Preprocesamiento sin leakage:** split 80/20 (`random_state=42`) antes de transformar. Pipeline con ingeniería de variables (razones por hogar y tramos de antigüedad) y `ColumnTransformer`: imputación (mediana/moda), recorte IQR aprendido en train, `StandardScaler`, `OneHotEncoder` y `OrdinalEncoder`.
3. **No supervisado:** PCA (4 componentes, 82,4 % de varianza) y K-Means con K de 2 a 10 (codo + silhouette); K = 4 con perfil de clusters.
4. **Supervisado:** Ridge y Lasso (`alpha` en [0.001, 0.01, 0.1, 1, 10, 100], `GridSearchCV` cv=5) y Random Forest (`n_estimators`, `max_depth`, `min_samples_split`, `GridSearchCV` cv=5); regresión lineal como base.
5. **Evaluación:** RMSE, MAE, R² y MAPE sobre test; comparación train vs test; importancia de variables y análisis de los 10 mayores errores.

## Resultados (conjunto de prueba)

| Modelo | RMSE | MAE | R² | MAPE |
|---|---|---|---|---|
| **Random Forest (mejor modelo)** | **49.758,3270** | **32.158,2419** | **0,8111** | **0,1804** |
| Regresión lineal (base) | 67.079,2426 | 49.287,7346 | 0,6566 | 0,2955 |
| Ridge (alpha = 1) | 67.084,2209 | 49.291,6063 | 0,6566 | 0,2955 |
| Lasso (alpha = 10) | 67.093,9579 | 49.295,8367 | 0,6565 | 0,2955 |

Mejores hiperparámetros del Random Forest: `n_estimators=300`, `max_depth=None`, `min_samples_split=2`.
La tabla completa (con tiempos de entrenamiento e inferencia) está en `resultados/tabla_comparativa.csv`.

## Estructura del repositorio

```
├── ML1_ExamenAplicado_Contreras_Juan.ipynb   # notebook ejecutado
├── README.md
├── requirements.txt
├── datos/housing.csv
├── figures/        # todos los gráficos (dpi=150)
└── resultados/     # tabla_comparativa.csv y metricas_por_particion.csv
```

## Cómo reproducir

```bash
pip install -r requirements.txt
jupyter notebook ML1_ExamenAplicado_Contreras_Juan.ipynb
```

Ejecutar todas las celdas en orden (Kernel → Restart & Run All). La ejecución completa toma unos 7 minutos; la mayor parte es la búsqueda de hiperparámetros del Random Forest.

## Video

Enlace al video: **https://drive.google.com/file/d/14dDCYjV-9ptzppNvEuS-GBm5vNNpjp54/view?usp=sharing**

## Declaración de uso de IA generativa

En este trabajo utilicé IA generativa (Claude, de Anthropic) para la verificacion del código y en la redacción de las interpretaciones. La elección del dataset, la revisión de los resultados, la preparación del repositorio y la grabación del video fueron realizadas por mí, y asumo la responsabilidad sobre el contenido entregado.

