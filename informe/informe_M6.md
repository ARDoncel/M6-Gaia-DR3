# M6 (NGC 6405), el cúmulo de la Mariposa, con *Gaia* DR3: pertenencia, edad, masa y estado dinámico

**Astrofísica Computacional · OAN · Proyecto 3, Opción B (Poblaciones estelares en cúmulos abiertos)**

---

## Resumen

Construimos un *pipeline* completo, de la consulta al *dashboard*, para el cúmulo abierto M6 (NGC 6405) con *Gaia* DR3. Descargamos 22 166 fuentes en un cono de 1.2°, aplicamos cortes de calidad (RUWE, exceso de flujo BP/RP, punto cero del paralaje) y las guardamos en una base de datos SQLite normalizada. Un modelo de mezcla gaussiana en el espacio $(\mu_{\alpha*},\mu_\delta,\varpi)$ identifica **958 miembros** con una contaminación < 3 %. Obtenemos una distancia de **451.4 ± 2.1 pc**, una edad de **≈ 56 Myr** con isócronas PARSEC (28–56 Myr según la metalicidad), $E(B-V)\approx0.17$, una masa estelar de **≈ 930 $M_\odot$** y una función de masa compatible con la IMF de Kroupa. El radio de marea del perfil de King (13.7 pc) coincide con el radio de Jacobi (13.4 pc), y las estrellas más masivas están segregadas hacia el centro. La dispersión de velocidades (0.61 km/s) excede la virial. Combinada con la ausencia de expansión y con una simulación de N cuerpos en el campo de marea galáctico, indica que M6 está ligado y que la dispersión está inflada por binarias no resueltas.

## 1. Introducción

Los cúmulos abiertos son conjuntos de estrellas nacidas juntas: comparten distancia, movimiento, edad y composición química, y solo difieren en masa. Por eso son los laboratorios con los que se calibra la evolución estelar y se estudia la dinámica de sistemas autogravitantes inmersos en la marea galáctica. M6 ($\ell=356.6^\circ$, $b=-0.76^\circ$) está casi en la dirección del centro galáctico, en un campo muy denso y con mucho polvo, así que separar el cúmulo del campo es el reto central. *Gaia* DR3 aporta, para cada estrella, paralaje $\varpi$, movimiento propio $\boldsymbol{\mu}$, fotometría $G$, $G_{BP}$, $G_{RP}$, velocidades radiales y parámetros astrofísicos (Gaia Collaboration 2023).

## 2. Datos y métodos

**Adquisición (Etapa 1).** Consulta ADQL al archivo de la ESA (Gaia TAP+) en un cono de 1.2° alrededor de $(\alpha,\delta)=(265.069^\circ,-32.242^\circ)$ con $\varpi>1$ mas y $\varpi/\sigma_\varpi>5$. Los parámetros de `astrophysical_parameters` se unieron en un segundo paso subiendo la lista de `source_id` (*TAP upload*), porque el `JOIN` directo excedía el tiempo límite del servidor. Corregimos el punto cero del paralaje (Lindegren et al. 2021; mediana −34 µas) y aplicamos $\mathrm{RUWE}<1.4$ y $|C^*|<3\sigma_{C^*}$ (Riello et al. 2021). Quedan **14 549 estrellas** (65.6 %). También descargamos isócronas PARSEC v1.2S (Bressan et al. 2012) en el sistema de Gaia ($\log t=7.0$–8.55, $[\mathrm{M/H}]=-0.2$–+0.2) y, de VizieR, los catálogos de Cantat-Gaudin et al. (2020) y Hunt & Reffert (2023).

**Base de datos (Etapas 2–3).** Esquema SQLite normalizado con siete tablas: `stars`, `astrometry`, `photometry`, `astrophysics`, `membership`, `cluster_params`, `metadata` y `query_log`, relacionadas 1:1 por `source_id` con claves foráneas. Tiene índices en $G$, $\varpi$, la probabilidad de pertenencia y el radio. Una vista (`catalog`) une todas las tablas. El análisis lee los datos con consultas SQL parametrizadas, agregaciones (`GROUP BY`) y `JOIN`. El índice acelera los filtros en $G$ unas 12 veces.

**Análisis (Etapa 4).**

* **Pertenencia:** *ensemble* de modelos de mezcla gaussiana (EM, $K=5$–10) en $(\mu_{\alpha*},\mu_\delta,\varpi)$. El cúmulo es el componente de mínimo $|\Sigma|$ y la probabilidad de cada estrella es su responsabilidad en ese componente. Validamos con HDBSCAN 5D y con Hunt & Reffert (2023).
* **Distancia y movimientos:** máxima verosimilitud con errores individuales, $\varpi_i\sim\mathcal{N}(\bar\varpi,\sigma_\mathrm{int}^2+\varepsilon_i^2)$. Corregimos el efecto de perspectiva para obtener movimientos internos.
* **Estructura:** perfil de King (1962) con fondo.
* **Isócronas:** malla en $(\log t,[\mathrm{M/H}],E(B-V))$ con $\mu_0$ fijo por el paralaje y $\chi^2$ robusto ponderado por la probabilidad. Las incertidumbres vienen del perfil de $\chi^2$ y de un *bootstrap*.
* **Masas y FM:** masas por interpolación en la isócrona y pendiente de la FM por máxima verosimilitud (Maschberger & Kroupa 2009).
* **Dinámica:** teorema del virial, radio de Jacobi $r_J=[GM/4A(A-B)]^{1/3}$, tiempos de cruce y de relajación (Spitzer 1987) y segregación de masas (prueba KS).

**Simulaciones.**

1. Modelo balístico de los movimientos observados.
2. Órbita galáctica en un potencial bulbo + disco + halo integrada con *leapfrog*.
3. Simulación de N cuerpos por suma directa ($N=958$, $M=929\,M_\odot$, esfera de Plummer) en el sistema co-rotante con las ecuaciones de Hill, durante 100 Myr. La energía de Jacobi se conserva a $\sim10^{-4}$.

## 3. Resultados

![Figura 1. Pertenencia. (a) Diagrama de movimientos propios: M6 es el grumo compacto (azul, coloreado por probabilidad) sobre el campo (gris). (b) Paralaje vs. magnitud: los miembros forman una banda horizontal en ϖ ≈ 2.2 mas. (c) Los miembros, seleccionados solo con astrometría, se concentran en el cielo. (d) Criterio BIC y estabilidad del número de miembros con K.](../figures/03_pertenencia.png)

**Pertenencia y distancia.** El *ensemble* da 958 miembros con $p\ge0.7$ y recupera el 97 % de los miembros de Hunt & Reffert (2023) presentes en la muestra (Fig. 1). El paralaje medio es $\bar\varpi=2.2152\pm0.0031_\mathrm{est}\pm0.010_\mathrm{sist}$ mas, de donde $d=451.4\pm2.1$ pc y $\mu_0=8.273$ mag, en excelente acuerdo con los 451.9 pc de Hunt & Reffert. La anchura del histograma de paralajes (0.128 mas) es casi toda error de medida. La dispersión intrínseca (0.057 mas) es una cota superior de la profundidad, inflada por errores de Gaia subestimados.

**Movimiento.** $(\bar\mu_{\alpha*},\bar\mu_\delta)=(-1.394,-5.881)$ mas/yr y $\bar v_r=-11.1\pm0.4$ km/s. La velocidad peculiar respecto al LSR es de solo 3.4 km/s. La órbita es casi circular ($R=7.66$–7.97 kpc, $e=0.019$, $|z|_\mathrm{max}=51$ pc): M6 es una población joven del disco delgado.

![Figura 2. (a) Diagrama color-magnitud de los miembros coloreados por Teff (GSP-Phot) con la isócrona PARSEC de mejor ajuste (56 Myr) y dos edades vecinas. (b) Mapa de χ² en edad–extinción con las soluciones bootstrap. (c) Diagrama H-R físico con Teff de GSP-Phot y L de FLAME.](../figures/07_CMD_isocronas.png)

**Edad y extinción.** El mejor ajuste es $\log t=7.75$ (56 Myr), $E(B-V)=0.17$ ($A_V=0.53$) y $[\mathrm{M/H}]=+0.2$ (Fig. 2). Hay una degeneración edad–metalicidad importante: la mejor edad es 28, 32, 40, 45 y 56 Myr para $[\mathrm{M/H}]=-0.2,\ldots,+0.2$. El rango cubre los 35 Myr de Cantat-Gaudin et al. (2020) y los 52 Myr de Hunt & Reffert (2023). La secuencia muestra la secuencia de binarias (+0.75 mag) y la pre-secuencia principal de las enanas M. La gigante K **BM Sco** ($\approx6.5\,M_\odot$, ya fuera de la SP) aparece donde la isócrona sitúa la fase de gigante, lo que confirma la edad.

![Figura 3. Función de luminosidad (izquierda; gris = incompleto), función de masa con ajustes de máxima verosimilitud y la IMF de Kroupa (centro), y comparación de masas PARSEC con las masas FLAME de Gaia (derecha).](../figures/08_FL_FM.png)

**Población estelar.** Las masas van de 0.22 a 6.5 $M_\odot$ y la muestra es completa para $m\ge0.54\,M_\odot$. La pendiente de la FM es $\alpha=2.55\pm0.09$ (0.54–5.9 $M_\odot$) y $2.76\pm0.18$ para $m>1\,M_\odot$: compatible con Salpeter/Kroupa a ~2σ (Fig. 3). Integrando la IMF de Kroupa por debajo del límite, la masa estelar es $M\approx930\pm90\,M_\odot$ con $N\approx2\,300$ estrellas, un límite inferior porque no incluye compañeras binarias. Las masas concuerdan con las de FLAME (cociente 0.96).

![Figura 4. Perfil de densidad radial con el modelo de King (izquierda) y mapa de densidad de los miembros con los radios de núcleo, de media población y de marea (derecha).](../figures/06_perfil_king.png)

**Estructura y dinámica.** El perfil de King da $r_c=1.29\pm0.13$ pc y $r_t=13.7\pm3.3$ pc, y un fondo compatible con cero (≈25 contaminantes) (Fig. 4). Ese $r_t$ coincide con el radio de Jacobi calculado de forma independiente, $r_J=13.4$ pc: **M6 llena su lóbulo de marea**. Las estrellas con $m\ge1.5\,M_\odot$ están más concentradas (radio mediano 1.44 pc frente a 2.27 pc; KS $p=8\times10^{-5}$): hay **segregación de masas**, aunque la edad es solo ≈0.5 $t_{rh}$ ($t_{rh}\approx120$ Myr). Las más masivas sí han superado su tiempo de segregación (≈8 Myr). La dispersión interna de velocidades es $\sigma_{1D}=0.61\pm0.01$ km/s, frente a 0.41 km/s esperados en equilibrio virial ($Q_\mathrm{obs}\approx1.1$, $M_\mathrm{dyn}\approx2M_\star$). Sin embargo, no hay expansión ($\kappa=-30\pm15$ m s⁻¹ pc⁻¹) ni rotación significativa.

![Figura 5. Simulación de N cuerpos de M6 en la marea galáctica: fracción de masa ligada, radio de media masa, dispersión de velocidades y conservación de la energía de Jacobi, para el cúmulo en equilibrio virial (azul) y con la dispersión observada (rojo).](../figures/13_nbody_diagnosticos.png)

**Simulación.** Con $Q=0.5$ el cúmulo conserva >90 % de su masa y un $r_h\approx3$ pc como el observado. Con la dispersión medida ($Q\approx1.1$) se triplica en tamaño en ~15 Myr, forma colas de marea y retiene solo ~35 % de la masa (Fig. 5). Como M6 sigue compacto a sus ≈56 Myr, la $\sigma$ medida debe estar inflada por binarias no resueltas (Gieles et al. 2010) y M6 es un cúmulo ligado.

![Animación de la simulación de N cuerpos](../figures/A3_nbody.gif)

## 4. Conclusiones

1. Un GMM astrométrico aísla **958 miembros** de M6 con alta pureza (< 3 % de contaminación) y coincidencia del 97 % con la literatura.
2. $d=451.4\pm2.1$ pc; órbita galáctica casi circular, típica del disco delgado joven.
3. Edad **≈ 56 Myr** (28–56 Myr por la degeneración con la metalicidad), con $A_V\approx0.5$. La IMF es compatible con la de Kroupa. $M_\star\approx930\,M_\odot$.
4. M6 está limitado por la marea ($r_t\approx r_J\approx13.5$ pc) y muestra segregación de masas de sus estrellas más masivas.
5. La dispersión de velocidades supervirial se explica mejor por binarias no resueltas que por una expansión real: el cúmulo está ligado.

**Trabajo futuro:** metalicidad espectroscópica para romper la degeneración edad–metalicidad, corrección de completitud, búsqueda de colas de marea en un campo de 5° y modelos de N cuerpos con binarias primordiales.

**Entregables:** `notebook.ipynb` (pipeline completo, con teoría y ecuaciones), `astro_project.db`, `data/raw_gaia_M6.csv`, `dashboard.pdf`, `dashboard.html` (interactivo, con las tres animaciones) y `requirements.txt`.

## Referencias

Bastian N., Covey K., Meyer M. 2010, ARA&A 48, 339 · Bovy J. 2015, ApJS 216, 29 · Bovy J. 2017, MNRAS 468, L63 · Bressan A. et al. 2012, MNRAS 427, 127 · Cantat-Gaudin T. et al. 2020, A&A 640, A1 · Casagrande L., VandenBerg D. 2018, MNRAS 479, L102 · Gaia Collaboration, Vallenari A. et al. 2023, A&A 674, A1 · Gieles M., Sana H., Portegies Zwart S. 2010, MNRAS 402, 1750 · Hunt E., Reffert S. 2023, A&A 673, A114 · King I. 1962, AJ 67, 471 · Kroupa P. 2001, MNRAS 322, 231 · Lindegren L. et al. 2021, A&A 649, A2 y A4 · Maschberger T., Kroupa P. 2009, MNRAS 395, 931 · Portegies Zwart S., McMillan S., Gieles M. 2010, ARA&A 48, 431 · Riello M. et al. 2021, A&A 649, A3 · Salpeter E. 1955, ApJ 121, 161 · Schönrich R., Binney J., Dehnen W. 2010, MNRAS 403, 1829 · Spitzer L. 1987, *Dynamical Evolution of Globular Clusters*, Princeton UP.
