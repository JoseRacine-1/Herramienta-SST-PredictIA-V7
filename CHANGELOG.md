# Registro de cambios — SST PredictIA V7

Este archivo registra modificaciones incorporadas a la documentación y a los materiales de publicación del repositorio. **No es una matriz de evaluación académica ni atribuye resultados nuevos a la herramienta.** No se han creado etiquetas de versión ni lanzamientos formales de software por este documento.

## [Por publicar] — 2026-11-29

### Documentación
- Se reorganizó el `README.md` principal para diferenciar objetivos, alcance científico, uso del código, cobertura temporal y límites de interpretación.
- Se corrigió la ruta de salidas a `resultados_herramienta_sst_v7_dashboard_FINAL/` en los documentos de datos y en `.gitignore`, preservando también exclusiones de directorios históricos.
- Se actualizó la guía detallada de datos para describir la base de 165.313 registros de tres cortes discontinuos, su huella SHA-256 de referencia y anomalías persistentes de la fuente.
- Se amplió `docs/README_datos.md` con instrucciones de ubicación, comprobación de integridad y condiciones de acceso.
- Se armonizó la presentación de los resultados de comparación MLP/Random Forest y la delimitación del índice compuesto como exploratorio: las métricas de una prueba no demuestran superioridad general ni validez preventiva.
- Se dejó constancia del diagnóstico de predictores y de las pruebas de sensibilidad realizadas en el ámbito de la investigación, sin sustituir el modelo principal ni confundir validación interna con prueba reservada.

### Archivos y entorno
- Se revisó `requirements.txt` y se documentó TensorFlow 2.20.0 junto con Python 3.11.9 como entorno utilizado en una ejecución complementaria; el resto de dependencias permanece sin versiones fijadas por falta de registro verificable.
- Se eliminó del notebook el historial de salida de ejecución con rutas de usuario y se añadió una nota de uso. **No se alteró el código de sus celdas.**
- Se reforzó `.gitignore` para evitar publicación accidental de CSV, hojas de cálculo, archivos serializados y directorios de resultados locales.

### Integridad del método
- **Sin cambios** al archivo principal `Herramienta_IA_Riesgo_Laboral_V7_actualizada.py`, los algoritmos, parámetros de entrenamiento, ponderaciones, métricas o resultados científicos por esta actualización documental.
- Los análisis complementarios siguen siendo evidencia separada del entrenamiento principal; su inclusión como scripts en el repositorio requiere verificar cada archivo y su protocolo antes de publicarlo.

### Pendiente de comprobar antes de publicar
- Coincidencia exacta de código entre el notebook y el script principal.
- Existencia y coherencia de los scripts de evaluación dentro de `scripts/validacion/`.
- Versiones exactas de todas las dependencias empleadas para las corridas oficiales, si se pretende reproducibilidad estricta.
- Que no haya bases o resultados confidenciales ya rastreados por Git: `.gitignore` no elimina archivos del historial.
