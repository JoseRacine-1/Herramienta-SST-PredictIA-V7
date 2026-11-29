# SST PredictIA V7 — Herramienta de estimación de riesgo laboral agregado

**Proyecto de investigación:** *Desarrollo y evaluación de una herramienta basada en redes neuronales para la estimación de accidentes laborales y la priorización exploratoria del riesgo agregado*.

**Autor:** José Miguel Racine Barón · Maestría en Ingeniería Industrial · Universidad de Córdoba (Montería, Colombia).

SST PredictIA V7 es una herramienta de investigación desarrollada en Python para analizar registros agregados de riesgos laborales, estimar conteos esperados de eventos y generar indicadores exploratorios de clasificación y priorización territorial-sectorial. **No predice accidentes individuales, no identifica causas, no sustituye la valoración del SG-SST y no demuestra efectos preventivos reales.**

## 1. Archivo de ejecución y estructura

El **script principal de referencia** es `Herramienta_IA_Riesgo_Laboral_V7_actualizada.py`. El notebook `.ipynb` se conserva como alternativa de consulta y ejecución manual, pero su equivalencia exacta con el script oficial debe comprobarse antes de emplearlo para reproducir cifras publicadas.

```text
Herramienta-SST-PredictIA-V7/
├── README.md
├── CHANGELOG.md
├── requirements.txt
├── .gitignore
├── Herramienta_IA_Riesgo_Laboral_V7_actualizada.py
├── Herramienta_IA_Riesgo_Laboral_V7.ipynb
├── archivos_proyecto/
│   └── base_limpia_postunificacion/
│       ├── README.md                       # Documentación de la base
│       └── Estadisticas_Riegos_Laborales_Positiva-_2025-2026.csv  # LOCAL, no publicar
├── docs/
│   └── README_datos.md                     # Guía breve de acceso a datos
├── scripts/
│   └── validacion/                         # Scripts de evaluación disponibles en el repositorio
└── resultados_herramienta_sst_v7_dashboard_FINAL/  # Generada localmente; no subir
    ├── excel/
    ├── graficas/
    ├── dashboard/
    └── logs/
```

La última carpeta se crea en la ejecución; no hace falta crearla ni subirla. El código detecta automáticamente la raíz del proyecto y la base. **No es necesario editar manualmente `FILE_PATH`** si se utiliza la estructura indicada. La existencia de carpetas y scripts complementarios puede variar según la copia local del repositorio.

## 2. Datos analizados

La investigación utilizó registros agregados asociados a Positiva Compañía de Seguros S. A. correspondientes a **tres cortes discontinuos**, no a una serie mensual completa:

| Corte | Registros utilizados |
| --- | ---: |
| Septiembre de 2025 | 44.310 |
| Noviembre de 2025 | 60.684 |
| Febrero de 2026 | 60.319 |
| **Total** | **165.313** |

La reconstrucción partió de 209.623 filas de origen; se retiraron 44.310 filas duplicadas identificadas en el corte de septiembre. Las unidades de análisis son **registros agregados por territorio, actividad económica y periodo**, no observaciones individuales de empresas ni trabajadores. Los detalles de la reconstrucción, las 14 columnas originales, el control de integridad y las limitaciones de calidad se encuentran en [la documentación de la base](archivos_proyecto/base_limpia_postunificacion/README.md).

**Archivo operativo esperado (solo almacenamiento local):**
`archivos_proyecto/base_limpia_postunificacion/Estadisticas_Riegos_Laborales_Positiva-_2025-2026.csv`

El programa admite determinados nombres alternativos de CSV, pero debe verificarse en la consola la ruta mostrada en **`Base de datos utilizada:`**. No subir el conjunto de datos completo al repositorio sin autorización y comprobación de condiciones de redistribución.

## 3. Instalación y ejecución

Se documentó una ejecución complementaria de evaluación con **Python 3.11.9 y TensorFlow 2.20.0**. Las versiones exactas del resto de dependencias de la corrida original no se documentan en este repositorio, por lo que instalar `requirements.txt` no garantiza por sí solo reproducibilidad bit a bit.

En PowerShell, desde la raíz del repositorio:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python Herramienta_IA_Riesgo_Laboral_V7_actualizada.py
```

El script localizará el CSV, imprimirá su ruta y guardará los resultados en `resultados_herramienta_sst_v7_dashboard_FINAL/`. Es necesario disponer del CSV operativo **antes** de ejecutar el entrenamiento. La ejecución puede ser intensiva en memoria y tiempo; los resultados y modelos pueden presentar variaciones entre equipos y versiones de bibliotecas.

Para usar el notebook:

```powershell
jupyter notebook Herramienta_IA_Riesgo_Laboral_V7.ipynb
```

El notebook no se suministra con resultados ejecutados: sus salidas locales se han retirado para proteger rutas de usuario y evitar confundirlas con evidencia verificada. Para reportar resultados de la investigación deben consultarse las métricas y protocolos de las ejecuciones documentadas, y comprobarse la coincidencia de script, datos y parámetros.

## 4. Variables de entrada y salidas del modelo

**Entradas categóricas:** `DPTO`, `MPIO`, `ACTIVEC`.

**Entradas numéricas:** `RELA_DEP`, `RELA_INDEP`, `AÑO_DE_INFORME`, `MES_DE_INFORME`, junto con `TRABAJADORES` y `LOG_TRABAJADORES`, calculadas durante el procesamiento. Las dos últimas son transformaciones de las variables de trabajadores; se detectó redundancia y se documentó un análisis complementario de sensibilidad, sin sustituir la configuración principal de seis entradas numéricas.

**Desenlaces modelados:**

| Columna | Significado en la fuente |
| --- | --- |
| `PRESUACCIDETRASUCE` | Presuntos accidentes de trabajo sucedidos |
| `MUERTES_REPOR_AT` | Muertes reportadas por accidente de trabajo |
| `NUEVAPENSIOINVA_R_AT` | Nuevas pensiones de invalidez por accidente de trabajo |
| `NUEVAPENSIOINVA_R_EL` | Nuevas pensiones de invalidez por enfermedad laboral |
| `INCAPERMAPARCIAR_AT` | Incapacidades permanentes parciales por accidente de trabajo |
| `INCAPERMAPARCIAR_EL` | Incapacidades permanentes parciales por enfermedad laboral |

Los modelos usan redes neuronales con representaciones *embedding* para variables categóricas y pérdida Poisson para predicción de conteos no negativos. Se aplican reglas de control de predicciones. El índice compuesto usa normalización por p99 y ponderaciones heurísticas; **no está validado como escala clínica o normativa de severidad**. Las categorías bajo, medio, alto y crítico son **clases percentilares relativas**. La puntuación por 1.000 trabajadores no debe confundirse con una tasa epidemiológica de accidentalidad.

## 5. Validación documentada y alcance de los resultados

Para la evaluación aleatoria del principal desenlace, la base analítica se distribuyó así:

| Conjunto | Registros | Uso |
| --- | ---: | --- |
| Ajuste de la red | 105.800 | Aprendizaje de parámetros y transformaciones |
| Validación interna | 26.450 | Selección de entrenamiento y parada temprana |
| Prueba reservada | 33.063 | Evaluación posterior al ajuste |

En la comparación equiparada para `PRESUACCIDETRASUCE` (cap 36), la red MLP obtuvo **MAE 0,150166**, **RMSE 1,865425** y **R² 0,423771**; Random Forest obtuvo **MAE 0,157352**, **RMSE 1,837627** y **R² 0,440817**. Por ello, **no se afirma superioridad global de la MLP**.

Una evaluación cronológica separada, con febrero de 2026 reservado, mostró **subestimación agregada del 58,11 %** en la MLP (R² 0,358585). Los resultados no acreditan calibración temporal satisfactoria. La evaluación del índice compuesto mostró AUC de 0,9216 en prueba aleatoria para la ocurrencia de accidentes, inferior al AUC de 0,9263 de una alternativa que excluye componentes graves cuestionados. **Estas AUC no constituyen validación integral del índice como escala de severidad.**

Los diagnósticos de correlación, VIF y sensibilidad de entradas complementan la justificación de predictores, pero sus métricas sobre **validación interna** no deben presentarse como nueva prueba independiente de generalización. Se conserva la arquitectura y el conjunto de entradas del modelo principal documentado en la investigación.

## 6. Resultados generados

La ejecución principal escribe automáticamente en:

```text
resultados_herramienta_sst_v7_dashboard_FINAL/
├── excel/       # Calidad de datos, particiones, métricas, predicciones, índices, rankings
├── graficas/    # Visualizaciones PNG
├── dashboard/   # Tablero HTML
└── logs/        # Resumen de ejecución y mensajes de trazabilidad
```

Los resultados son específicos de la ejecución y pueden sobrescribirse al volver a ejecutar la herramienta. Se recomienda conservar una copia inalterable de los productos usados para informar los resultados científicos. Esta carpeta está excluida del control de versiones mediante `.gitignore`.

## 7. Limitaciones y uso responsable

- En dos cortes de la fuente coinciden fila a fila campos distintos relacionados con presuntos accidentes, muertes e invalidez; **no existe validación administrativa de estos campos graves** para tratarlos como desenlaces independientes confirmados.
- Se identificaron **36.584 registros con trabajadores originalmente iguales a cero**, incluidos cinco con eventos. La regla computacional que utiliza un mínimo de una unidad no certifica la exposición real.
- Tres meses discontinuos impiden demostrar estacionalidad o estabilidad temporal sostenida.
- La unidad territorial-sectorial no permite atribuir resultados a empresas o trabajadores particulares.
- Ni el índice compuesto, ni los rankings, ni el tablero demuestran que una intervención reduzca accidentes o costos. Se requiere evaluación técnica y validación externa antes de aplicar decisiones preventivas.

La herramienta es un **prototipo de apoyo al análisis**, no un instrumento de diagnóstico individual ni una sustitución de evaluaciones exigidas en el SG-SST.

## 8. Documentación y trazabilidad

- [Guía detallada de la base y control de integridad](archivos_proyecto/base_limpia_postunificacion/README.md)
- [Guía breve de acceso a datos](docs/README_datos.md)
- [Registro de cambios documentales](CHANGELOG.md)
- Scripts adicionales de evaluación: consultar `scripts/validacion/` según los archivos efectivamente presentes en la copia del repositorio.

Para reproducir exactamente una cifra es indispensable conservar **datos originales y depurados, huellas SHA-256, versiones de código, parámetros, semilla, registros de ejecución y versión del entorno**; el README no sustituye esos comprobantes.
