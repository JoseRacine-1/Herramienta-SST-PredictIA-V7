# Acceso y preparación de datos

La herramienta utiliza un archivo CSV local de **165.313 registros agregados** de riesgos laborales correspondientes a septiembre y noviembre de 2025 y febrero de 2026. **Los archivos completos no están incluidos en GitHub**.

El archivo operativo debe situarse en:

```text
archivos_proyecto/base_limpia_postunificacion/Estadisticas_Riegos_Laborales_Positiva-_2025-2026.csv
```

La fuente de acceso indicada por el autor requiere autorización: [carpeta de Google Drive](https://drive.google.com/drive/folders/1VOcWtuReIb4u9ri0dq_wdfSZHJ_NbZ3v?usp=drive_link). Que exista una URL **no implica acceso público ni autorización para redistribuirla**.

Antes de ejecutar la herramienta, confirmar en consola la línea `Base de datos utilizada:` y verificar la huella SHA-256 de la base analítica de referencia:

```text
66e2ce3410fc1e1a1a5649648bfbe45ab85e3ab377a9578dbe77a8e86ba979c4
```

Comprobación en PowerShell:

```powershell
Get-FileHash -Algorithm SHA256 '.\archivos_proyecto\base_limpia_postunificacion\Estadisticas_Riegos_Laborales_Positiva-_2025-2026.csv'
```

**Advertencia de calidad:** determinadas columnas de eventos graves coinciden de forma anómala en dos cortes y existen registros sin trabajadores. La base no debe interpretarse como evidencia de riesgo individual ni se han confirmado administrativamente los desenlaces graves.

Para descripción completa de columnas, reconstrucción, limitaciones y precauciones, consultar [el README detallado](../archivos_proyecto/base_limpia_postunificacion/README.md).
