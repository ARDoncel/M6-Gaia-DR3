# M6 (NGC 6405) con Gaia DR3: de la consulta al dashboard

Proyecto 3, opción B, de Astrofísica Computacional (OAN). Es un pipeline completo para el cúmulo abierto M6, el cúmulo de la Mariposa:

1. Consulta a Gaia DR3 (TAP+), a las isócronas PARSEC y a VizieR.
2. Limpieza de los datos y base de datos SQLite propia.
3. Consultas SQL integradas con Pandas.
4. Análisis astrofísico y astrométrico: pertenencia, distancia, cinemática, estructura, edad, función de masa, dinámica y segregación.
5. Simulaciones y animaciones: modelo balístico, órbita galáctica y N cuerpos en la marea galáctica.
6. Dashboards estático e interactivo.

## Contenido

| Archivo | Descripción |
|---|---|
| `notebook.ipynb` | Notebook principal, ya ejecutado: teoría, ecuaciones, código, resultados e interpretación |
| `astro_project.db` | Base de datos SQLite generada por el notebook (tablas: stars, astrometry, photometry, astrophysics, membership, cluster_params, metadata, query_log) |
| `data/raw_gaia_M6.csv` | Datos descargados de Gaia DR3 (22 166 estrellas, 42 columnas) |
| `data/clean_gaia_M6.csv` | Catálogo tras los cortes de calidad (14 549 estrellas) |
| `data/M6_members.csv` | Catálogo de los 958 miembros, con masas y velocidades derivadas |
| `data/parsec_isochrones_gaiaEDR3.csv` | Isócronas PARSEC v1.2S descargadas |
| `data/literature_NGC6405.csv`, `data/members_HuntReffert2023.csv` | Valores de literatura (VizieR) |
| `dashboard.pdf` | Dashboard estático de 6 paneles |
| `dashboard.html` | Dashboard interactivo (se abre con doble clic; no necesita internet) |
| `figures/` | Figuras PNG y animaciones GIF |
| `informe/informe_M6.pdf` (y `.md`) | Informe escrito |
| `src/m6_tools.py` | Módulo con todas las funciones del pipeline (con docstrings) |
| `src/dashboard.py` | Construcción del dashboard interactivo |
| `requirements.txt` | Versiones exactas de las librerías |

## Cómo reproducir

```bash
python3 -m venv entorno-gaia
source entorno-gaia/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name entorno-gaia
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

El notebook usa los archivos ya descargados en `data/` como caché. Para repetir las consultas remotas, cambia `FORCE_DOWNLOAD = True` en la celda de configuración.

Nota técnica: el servidor de isócronas de Padova no envía su certificado SSL intermedio. `data/certs/ca_bundle_parsec.pem` contiene los certificados raíz de `certifi` más el intermedio de ZeroSSL, así que la conexión sigue verificándose.
