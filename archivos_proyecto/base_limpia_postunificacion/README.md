# Base limpia postunificación — SST PredictIA V7

Esta carpeta contiene **el archivo CSV de entrada que utiliza la Herramienta SST PredictIA V7** para procesar información histórica agregada de riesgos laborales. El proyecto se desarrolla en el marco de una tesis de **Maestría en Ingeniería Industrial** y su objetivo es estimar conteos de eventos laborales y construir indicadores de clasificación y priorización territorial y sectorial.

> **Alcance:** esta carpeta almacena una **base de entrada**, no los resultados del entrenamiento ni los reportes de validación. El contenido del CSV corresponde a registros agregados, no a trabajadores individualmente identificados. La posibilidad de procesar los datos no constituye, por sí sola, una certificación de su exactitud administrativa.

## 1. Ubicación dentro del proyecto

```text
CODE/
├── README.md                              # Información general de la herramienta
├── Herramienta_IA_Riesgo_Laboral_V7_actualizada.py
├── archivos_proyecto/
│   └── base_limpia_postunificacion/
│       ├── README.md                      # Este documento (sí se sube a GitHub)
│       └── <archivo_operativo>.csv         # Base local (no se sube por defecto)
└── resultados_herramienta_sst_v7_dashboard_FINAL/
    ├── excel/
    ├── graficas/
    ├── dashboard/
    └── logs/
```

La herramienta también admite algunas variantes antiguas del nombre de las carpetas, pero **`archivos_proyecto/base_limpia_postunificacion`** es la organización recomendada. El directorio de resultados es diferente de esta carpeta.

## 2. Base documentada en la ejecución de la tesis

El conjunto reconstruido asociado a la ejecución y a los análisis de SST PredictIA V7 contiene **165.313 registros** distribuidos así:

| Periodo disponible | Registros conservados |
| --- | ---: |
| Septiembre de 2025 | 44.310 |
| Noviembre de 2025 | 60.684 |
| Febrero de 2026 | 60.319 |
| **Total** | **165.313** |

Estos son **tres meses específicos y discontinuos**: no representan todos los meses comprendidos entre septiembre de 2025 y febrero de 2026. El conjunto contiene **14 columnas originales** y registra 34 categorías en `DPTO`, 1.052 municipios en `MPIO` y 991 códigos de actividad económica en `ACTIVEC`.

La reconstrucción se obtuvo de **209.623 filas originales**: 88.620 de septiembre, 60.684 de noviembre y 60.319 de febrero. En septiembre se identificaron **44.310 pares duplicados** por combinación territorial, sectorial y temporal; se conservó de cada par la fila con trabajadores positivos, después de comprobar la coincidencia de sus seis desenlaces. En febrero se interpretaron separadores de miles presentes en campos de trabajadores. No se corrigieron arbitrariamente los valores de las seis variables objetivo.

> **Estado metodológico:** la reconstrucción generó originalmente el archivo `Base_Positiva_2025_2026_RECONSTRUIDA_PRELIMINAR_NO_ENTRENAR.csv` y un informe que lo identifica como **preliminar, no apto para entrenamiento definitivo sin verificación de los desenlaces**. El protocolo de evaluación posterior identifica un CSV operativo de 165.313 registros con la huella indicada más adelante; **la validación semántica de determinados eventos graves continúa pendiente**. Este README documenta la situación; no reemplaza la comprobación de la versión exacta del CSV utilizada en cada corrida.

## 3. Esquema de columnas de entrada

| Columna | Significado |
| --- | --- |
| `DPTO` | Departamento o categoría territorial equivalente. |
| `MPIO` | Municipio registrado. |
| `CODIGO_DE_LA_ARL` | Código de la administradora de riesgos laborales indicado en la fuente. |
| `AÑO_DE_INFORME` | Año del registro. |
| `MES_DE_INFORME` | Mes del registro. |
| `ACTIVEC` | Código de actividad económica; requiere consultar el diccionario de la fuente para asignarle una descripción. |
| `RELA_DEP` | Trabajadores dependientes reportados. |
| `RELA_INDEP` | Trabajadores independientes reportados. |
| `PRESUACCIDETRASUCE` | Presuntos accidentes de trabajo sucedidos. |
| `MUERTES_REPOR_AT` | Muertes reportadas por accidente de trabajo, según el campo de origen. |
| `NUEVAPENSIOINVA_R_AT` | Nuevas pensiones de invalidez por accidente de trabajo. |
| `NUEVAPENSIOINVA_R_EL` | Nuevas pensiones de invalidez por enfermedad laboral. |
| `INCAPERMAPARCIAR_AT` | Incapacidades permanentes parciales por accidente de trabajo. |
| `INCAPERMAPARCIAR_EL` | Incapacidades permanentes parciales por enfermedad laboral. |

En el procesamiento de V7 se generan, entre otras, las columnas derivadas `TRABAJADORES`, `LOG_TRABAJADORES` y `PERIODO`. **No deben confundirse con columnas originales del CSV.** La versión procesada de `TRABAJADORES` aplica un mínimo de una unidad para evitar denominadores iguales a cero; ese ajuste **no acredita la existencia de un trabajador real** cuando la fuente original reporta cero.

## 4. Hallazgos de calidad pendientes de aclaración

- **Registros sin trabajadores:** 36.584 observaciones tienen `RELA_DEP + RELA_INDEP = 0` en la base reconstruida; cinco de ellas presentan al menos un evento positivo.
- **Coincidencia de desenlaces:** en noviembre de 2025 y febrero de 2026 coinciden fila por fila los campos `PRESUACCIDETRASUCE`, `MUERTES_REPOR_AT` y `NUEVAPENSIOINVA_R_AT`. Son campos conceptualmente diferentes; su igualdad necesita verificación administrativa y **no autoriza interpretar automáticamente sus valores como muertes o invalideces confirmadas**.
- **Cobertura temporal limitada:** no hay una serie mensual completa para analizar estacionalidad o estabilidad predictiva sostenida.
- **Unidad agregada:** las filas no permiten identificar accidentes individuales, empresas únicas ni la cantidad de trabajadores distintos a lo largo de varios meses.

Estas alertas afectan particularmente la interpretación de los **modelos de desenlaces graves**, el **índice compuesto** y los **rankings**. No deben eliminarse del informe ni «corregirse» los eventos sin respaldo documental de la fuente.

## 5. Cómo debe utilizarse esta carpeta

1. Conservar aquí **solo un CSV operativo** de entrada y este `README.md`.
2. No guardar en esta ubicación archivos como `01_metricas_particiones.csv`, `01_resumen_sensibilidad.csv`, `03_niveles_escenarios.csv` ni exportaciones de auditorías. Ubicarlos en carpetas de documentación/validación, separadas de la base de entrada.
3. Antes de ejecutar V7, revisar el mensaje de consola **`Base de datos utilizada:`** y confirmar la ruta exacta del CSV.
4. Comprobar que el archivo contiene las columnas requeridas y la cantidad de registros prevista para la corrida que se desea reproducir. No mezclar archivos originales, reconstruidos y corregidos bajo un mismo nombre sin control de versiones.
5. Conservar una copia de seguridad inalterada de los datos, del script de reconstrucción y de los resultados utilizados en la tesis. Una nueva ejecución puede regenerar archivos dentro de `resultados_herramienta_sst_v7_dashboard_FINAL/`.

**Detección automática:** la función `detectar_archivo_csv()` busca primero los nombres de archivo previstos por el código. Si no encuentra uno de ellos, intenta identificar un único CSV que incluya `positiva`, `2025` y `2026` en el nombre; si existe un solo CSV en la carpeta, también puede seleccionarlo. La selección falla cuando hay candidatos ambiguos. Por ello, el nombre que aparece en la consola es la comprobación decisiva y **no conviene confiar únicamente en la denominación de la carpeta**.

## 6. Procedencia, reconstrucción y trazabilidad

Los datos proceden de archivos históricos atribuidos a **Positiva Compañía de Seguros S. A.**, obtenidos de la fuente pública de estadísticas de riesgos laborales utilizada en la investigación. Su reconstrucción documental se realizó sin modificar los archivos originales; las operaciones principales fueron homologación de columnas, normalización de formatos numéricos y eliminación trazada de duplicaciones de septiembre.

Para reproducir o auditar el procedimiento deben conservarse, en la documentación del proyecto o en un respaldo local controlado:

- Los **tres archivos CSV originales**, sin modificaciones.
- El script **`reconstruccion_controlada_v7.py`**.
- El archivo de trazabilidad **`Trazabilidad_pares_septiembre_2025.csv`** y el informe **`Informe_reconstruccion_preliminar_V7.txt`**.
- Los scripts de auditoría, validación temporal y por grupos y análisis de sensibilidad, junto con los metadatos de sus ejecuciones.
- La versión exacta del archivo operativo y de `Herramienta_IA_Riesgo_Laboral_V7_actualizada.py` utilizada para producir los resultados de la tesis.

**Control de integridad de referencia.** La huella SHA-256 utilizada como referencia en el protocolo de ejecución de la base analítica de 165.313 registros es:

```text
66e2ce3410fc1e1a1a5649648bfbe45ab85e3ab377a9578dbe77a8e86ba979c4
```

Esta huella identifica el **contenido exacto del archivo de referencia**, independientemente de su nombre. Si el CSV local tiene otra codificación o cambios de contenido, su hash puede ser distinto. Para saber si es el mismo archivo byte a byte, en Windows PowerShell puede ejecutarse:

```powershell
Get-FileHash -Algorithm SHA256 ".\nombre_real_del_archivo.csv"
```

Si la huella no coincide, documentar por separado la versión ejecutada; **no afirmar que ambas bases son idénticas únicamente porque tienen 165.313 filas**.

## 7. Publicación en GitHub

Se recomienda **versionar este README**, el código de la herramienta y los scripts de reconstrucción y validación, pero **no publicar automáticamente el CSV completo**. Antes de distribuir bases o registros detallados, verificar la licencia y condiciones de redistribución de la fuente, la posible presencia de información identificable y la pertinencia académica de su publicación.

En el `.gitignore` de la raíz del repositorio puede utilizarse esta regla, siempre que la carpeta conserve el nombre indicado:

```gitignore
/archivos_proyecto/base_limpia_postunificacion/*
!/archivos_proyecto/base_limpia_postunificacion/README.md
```

Esta regla no elimina archivos del computador ni retira de Git archivos que ya hubieran sido versionados previamente. Si el CSV ya está siendo seguido por Git, debe retirarse **solo del índice** después de confirmar que se dispone de un respaldo y de revisar el historial de publicación.

## 8. Interpretación y uso responsable

Los archivos de esta carpeta se utilizan para investigar **estimaciones y prioridades de riesgo laboral agregado**. Las predicciones no deben tratarse como diagnósticos individuales, demostraciones de causalidad, mediciones normativas del nivel de peligro o decisiones autónomas de intervención. El índice compuesto utiliza ponderaciones definidas en la investigación; la puntuación relativa por 1.000 trabajadores no es una tasa epidemiológica validada.

**Estado de la investigación:** ejecución y análisis documentados con 165.313 registros; persiste la necesidad de validación sustantiva de determinadas variables de severidad. Para asegurar la trazabilidad, comprobar el hash del CSV local antes de cada réplica.

Para la instalación, ejecución y descripción general del modelo, consultar el `README.md` de la raíz del proyecto.
