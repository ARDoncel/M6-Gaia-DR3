"""
m6_tools.py — Funciones del pipeline Gaia DR3 para el cúmulo abierto M6 (NGC 6405).

Este módulo agrupa todo el código reutilizable del proyecto para que el notebook
quede limpio y legible. Cada función tiene un docstring que explica qué hace,
qué recibe y qué devuelve. El notebook importa este módulo con:

    import sys; sys.path.insert(0, "src")
    import m6_tools as mt

Secciones del módulo
--------------------
1. Constantes físicas y del objeto
2. Etapa 1 — Adquisición (Gaia TAP+, PARSEC, VizieR)
3. Etapa 2 — Base de datos SQLite
4. Herramientas estadísticas (ajustes, máxima verosimilitud)
5. Modelos físicos (perfil de King, isócronas, masas)
6. Simulaciones (N-cuerpos con campo de marea, órbita galáctica)
"""
from __future__ import annotations

import datetime as _dt
import io
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# 1. CONSTANTES
# =============================================================================
#: Centro de M6 (NGC 6405) en grados (ICRS), SIMBAD/Cantat-Gaudin+2020
M6_RA, M6_DEC = 265.069, -32.242
#: Radio del cono de búsqueda [grados] (decisión del proyecto)
CONE_RADIUS_DEG = 1.2
#: Constante 4.74047: convierte (mas/yr)·(kpc) en km/s  — v_t = 4.74 μ d
K_PM = 4.740470446
#: G en unidades pc^3 / (Msun Myr^2)
G_PC_MSUN_MYR = 4.49850215e-3
#: 1 km/s expresado en pc/Myr
KMS_TO_PCMYR = 1.0227121650537077
#: Coeficientes de extinción para Gaia (Casagrande & VandenBerg 2018), A_X / E(B-V)
R_G, R_BP, R_RP = 2.740, 3.374, 2.035


# =============================================================================
# 2. ETAPA 1 — ADQUISICIÓN DE DATOS
# =============================================================================
class QueryError(RuntimeError):
    """Error lanzado cuando una consulta remota no devuelve datos válidos."""


GAIA_COLUMNS = [
    # identificación y posición
    "source_id", "ra", "dec", "l", "b", "ecl_lat",
    # astrometría
    "parallax", "parallax_error", "parallax_over_error",
    "pmra", "pmra_error", "pmdec", "pmdec_error", "pmra_pmdec_corr",
    "ruwe", "astrometric_params_solved", "nu_eff_used_in_astrometry",
    "pseudocolour", "astrometric_excess_noise",
    # fotometría
    "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp",
    "phot_g_mean_flux_over_error", "phot_bp_rp_excess_factor",
    # espectroscopía RVS
    "radial_velocity", "radial_velocity_error", "rv_nb_transits",
    # parámetros astrofísicos GSP-Phot (incluidos en la tabla principal)
    "teff_gspphot", "logg_gspphot", "mh_gspphot", "ag_gspphot",
    "ebpminrp_gspphot", "distance_gspphot", "non_single_star",
]
#: Columnas de la tabla gaiadr3.astrophysical_parameters (Apsis: FLAME, ESP-HS)
AP_COLUMNS = ["radius_gspphot", "lum_flame", "mass_flame", "age_flame",
              "radius_flame", "evolstage_flame", "spectraltype_esphs"]


def build_gaia_query(ra: float = M6_RA, dec: float = M6_DEC,
                     radius: float = CONE_RADIUS_DEG,
                     min_parallax: float = 1.0, min_poe: float = 5.0) -> str:
    """Construye la consulta ADQL (paso 1) para el cono alrededor de M6.

    Parameters
    ----------
    ra, dec : float
        Centro del cono en grados (ICRS).
    radius : float
        Radio del cono en grados.
    min_parallax : float
        Pre-selección en paralaje [mas]. ϖ > 1 mas equivale a d < 1 kpc:
        elimina el fondo lejano de la Vía Láctea (M6 está a ~460 pc, ϖ ≈ 2.2 mas)
        sin tocar al cúmulo, y mantiene la descarga en un tamaño manejable.
    min_poe : float
        Pre-selección ϖ/σ_ϖ > 5 (error relativo en distancia < 20 %). Además de
        quitar paralajes ruidosos, el servidor de la ESA necesita este filtro
        para resolver la consulta dentro de su tiempo límite (~60 s): sin él,
        el campo, muy denso por estar hacia el centro galáctico, da error 500.

    Returns
    -------
    str
        Consulta ADQL lista para ``Gaia.launch_job_async``.
    """
    cols = ", ".join(GAIA_COLUMNS)
    return f"""SELECT {cols}
FROM gaiadr3.gaia_source
WHERE 1 = CONTAINS(POINT(ra, dec), CIRCLE({ra}, {dec}, {radius}))
  AND parallax > {min_parallax}
  AND parallax_over_error > {min_poe}"""


def build_ap_query(upload_name: str = "m6ids") -> str:
    """Consulta ADQL (paso 2): parámetros astrofísicos para una lista de source_id subida.

    Unir ``astrophysical_parameters`` dentro de la búsqueda en cono excede el
    tiempo límite del servidor, así que se sube la tabla de identificadores
    (TAP upload) y se hace el JOIN por clave primaria, que es instantáneo.
    """
    cols = ", ".join("ap." + c for c in AP_COLUMNS)
    return f"""SELECT u.source_id, {cols}
FROM tap_upload.{upload_name} AS u
JOIN gaiadr3.astrophysical_parameters AS ap ON ap.source_id = u.source_id"""


def _run_gaia(query: str, retries: int = 3, wait: float = 20.0, **kw) -> pd.DataFrame:
    """Lanza un trabajo asíncrono en Gaia TAP+ con reintentos ante fallos de red."""
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1  # sin límite de filas
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            df = Gaia.launch_job_async(query, verbose=False, **kw).get_results().to_pandas()
            print(f"[Gaia] intento {attempt}: {len(df):,} filas en {time.time()-t0:.1f} s")
            df.columns = [c.lower() for c in df.columns]
            return df
        except Exception as err:  # errores de red / servidor
            last_err = err
            print(f"[Gaia] intento {attempt} falló: {err!r}. Reintentando en {wait} s…")
            time.sleep(wait)
    raise QueryError(f"La consulta a Gaia falló {retries} veces: {last_err!r}")


def query_gaia(cache: str | Path, force: bool = False, **query_kw) -> pd.DataFrame:
    """Descarga el catálogo de Gaia DR3 de M6 en dos pasos, con caché local.

    1. Búsqueda en cono en ``gaiadr3.gaia_source`` (astrometría, fotometría, RV, GSP-Phot).
    2. JOIN por ``source_id`` con ``gaiadr3.astrophysical_parameters`` (FLAME, ESP-HS)
       mediante una tabla subida al servidor.

    Si ``cache`` existe y ``force`` es False se lee el archivo local
    (reproducibilidad: el notebook corre aunque el servidor esté caído).

    Raises
    ------
    QueryError
        Si tras los reintentos no hay datos o la tabla está vacía.
    """
    cache = Path(cache)
    if cache.exists() and not force:
        df = pd.read_csv(cache)
        print(f"[cache] {len(df):,} filas leídas de {cache}")
        return df
    df = _run_gaia(build_gaia_query(**query_kw))
    if len(df) == 0:
        raise QueryError("No objects returned — check parameters")
    # Paso 2: tabla subida en formato VOTable
    from astropy.table import Table
    ids = Table({"source_id": df.source_id.values.astype("int64")})
    up = cache.parent / "_upload_ids.xml"
    up.parent.mkdir(parents=True, exist_ok=True)
    ids.write(up, format="votable", overwrite=True)
    ap = _run_gaia(build_ap_query(), upload_resource=str(up), upload_table_name="m6ids")
    up.unlink()
    df = df.merge(ap, on="source_id", how="left")
    df.to_csv(cache, index=False)
    return df


def check_columns(df: pd.DataFrame, expected: list[str]) -> None:
    """Verifica que todas las columnas esperadas estén en ``df``."""
    names = list(expected)
    missing = sorted(set(names) - set(df.columns))
    if missing:
        raise QueryError(f"Faltan columnas en la respuesta: {missing}")
    print(f"✔ Las {len(names)} columnas esperadas están presentes.")


def add_zero_point(df: pd.DataFrame) -> pd.DataFrame:
    """Añade la corrección de punto cero de paralaje de Lindegren et al. (2021).

    Gaia mide paralajes con un sesgo sistemático ϖ_0 (≈ −0.02 a −0.04 mas) que
    depende de la magnitud, el color (nu_eff o pseudocolour) y la latitud
    eclíptica. El paralaje corregido es  ϖ_corr = ϖ − ϖ_0.
    Solo es válido para 6 < G < 21 y soluciones de 5 o 6 parámetros.
    """
    from zero_point import zpt
    zpt.load_tables()
    df = df.copy()
    ok = (df.astrometric_params_solved.isin([31, 95]) &
          df.phot_g_mean_mag.between(6, 21))
    zp = np.full(len(df), np.nan)
    sub = df[ok]
    zp[ok.values] = zpt.get_zpt(sub.phot_g_mean_mag.values,
                                sub.nu_eff_used_in_astrometry.values,
                                sub.pseudocolour.values, sub.ecl_lat.values,
                                sub.astrometric_params_solved.values,
                                _warnings=False)
    df["zpt"] = zp
    df["parallax_corr"] = df.parallax - np.nan_to_num(zp, nan=-0.017)
    return df


def quality_cuts(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aplica los cortes de calidad y devuelve (df_limpio, tabla_de_cortes).

    Cortes (todos estándar en la literatura de Gaia DR3):
      1. Astrometría de 5/6 parámetros y fotometría G, BP, RP completas.
      2. ϖ/σ_ϖ > 5  → error relativo en distancia < 20 %.
      3. RUWE < 1.4 → solución astrométrica de estrella única confiable
         (Lindegren et al. 2021).
      4. Exceso de flujo BP/RP corregido |C*| < 3σ_C* (Riello et al. 2021):
         elimina fotometría contaminada por vecinas (campo muy denso).
    """
    log = [("Descargadas (cono 1.2°, ϖ > 1 mas)", len(df))]
    d = df.dropna(subset=["pmra", "pmdec", "parallax", "phot_g_mean_mag",
                          "phot_bp_mean_mag", "phot_rp_mean_mag"])
    log.append(("Astrometría 5p y fotometría G/BP/RP completas", len(d)))
    d = d[d.parallax_over_error > 5]
    log.append(("ϖ/σ_ϖ > 5", len(d)))
    d = d[d.ruwe < 1.4]
    log.append(("RUWE < 1.4", len(d)))
    c_star = corrected_bp_rp_excess(d.phot_bp_rp_excess_factor.values, d.bp_rp.values)
    sig = 0.0059898 + 8.817481e-12 * d.phot_g_mean_mag.values ** 7.618399
    d = d[np.abs(c_star) < 3 * sig].copy()
    log.append(("|C*| < 3σ_C* (exceso BP/RP)", len(d)))
    cuts = pd.DataFrame(log, columns=["Paso", "N_estrellas"])
    cuts["Fracción_retenida"] = cuts.N_estrellas / cuts.N_estrellas.iloc[0]
    if verbose:
        print(cuts.to_string(index=False))
    return d.reset_index(drop=True), cuts


def corrected_bp_rp_excess(C: np.ndarray, bp_rp: np.ndarray) -> np.ndarray:
    """Exceso de flujo corregido C* de Riello et al. (2021), ec. 6."""
    C_star = np.full_like(C, np.nan, dtype=float)
    m1, m2, m3 = bp_rp < 0.5, (bp_rp >= 0.5) & (bp_rp < 4.0), bp_rp >= 4.0
    x = bp_rp
    C_star[m1] = C[m1] - (1.154360 + 0.033772 * x[m1] + 0.032277 * x[m1] ** 2)
    C_star[m2] = C[m2] - (1.162004 + 0.011464 * x[m2] + 0.049255 * x[m2] ** 2
                          - 0.005879 * x[m2] ** 3)
    C_star[m3] = C[m3] - (1.057572 + 0.140537 * x[m3])
    return C_star


# ---------------------------------------------------------------- PARSEC ----
PARSEC_URL = "https://stev.oapd.inaf.it/cgi-bin/cmd_3.8"


def download_parsec(cache: str | Path, logage=(7.0, 8.6, 0.05),
                    mh=(-0.2, 0.2, 0.1), ca_bundle: str | Path | None = None,
                    force: bool = False) -> pd.DataFrame:
    """Descarga isócronas PARSEC v1.2S (Bressan et al. 2012) en el sistema Gaia EDR3/DR3.

    Usa el formulario web CMD 3.8 de Padova (L. Girardi). Las magnitudes son
    absolutas (Vega) y sin extinción; la extinción se aplica luego en el ajuste.

    Parameters
    ----------
    cache : ruta del archivo local donde guardar las isócronas.
    logage : (mín, máx, paso) en log10(edad/yr).
    mh : (mín, máx, paso) en metalicidad [M/H].
    ca_bundle : archivo de certificados CA (el servidor de Padova no envía su
        certificado intermedio; se añade a mano para mantener la verificación SSL).
    """
    import requests
    cache = Path(cache)
    if cache.exists() and not force:
        df = pd.read_csv(cache)
        df["logAge"] = df.logAge.round(2)  # 8.35001 → 8.35 (formato del servidor)
        print(f"[cache] isócronas PARSEC: {len(df):,} puntos, "
              f"{df.logAge.nunique()} edades × {df.MH.nunique()} metalicidades")
        return df
    form = dict(
        cmd_version="3.8", track_omegai="0.00", track_parsec="parsec_CAF09_v1.2S",
        track_colibri="parsec_CAF09_v1.2S_S_LMC_08_web", track_postagb="no",
        n_inTPC="10", eta_reimers="0.2", kind_interp="1", kind_postagb="-1",
        photsys_file="YBC_tab_mag_odfnew/tab_mag_gaiaEDR3.dat",
        photsys_version="YBCnewVega", dust_sourceM="dpmod60alox40",
        dust_sourceC="AMCSIC15", kind_mag="2", kind_dust="0",
        extinction_av="0.0", extinction_coeff="constant",
        extinction_curve="cardelli", kind_LPV="3",
        imf_file="tab_imf/imf_kroupa_orig.dat",
        isoc_isagelog="1", isoc_lagelow=str(logage[0]), isoc_lageupp=str(logage[1]),
        isoc_dlage=str(logage[2]), isoc_ismetlog="1", isoc_zlow="0.0152",
        isoc_zupp="0.03", isoc_dz="0.0", isoc_metlow=str(mh[0]),
        isoc_metupp=str(mh[1]), isoc_dmet=str(mh[2]), output_kind="0",
        output_evstage="1", output_gzip="0", submit_form="Submit")
    verify = str(ca_bundle) if ca_bundle else True
    r = requests.post(PARSEC_URL, data=form, timeout=600, verify=verify)
    r.raise_for_status()
    names = re.findall(r"output\d+\.dat", r.text)
    if not names:
        raise QueryError("El servidor CMD no devolvió un archivo de isócronas.")
    txt = requests.get("https://stev.oapd.inaf.it/tmp/" + names[0],
                       timeout=600, verify=verify).text
    header = [l for l in txt.splitlines() if l.startswith("# Zini")][0]
    cols = header[1:].split()
    rows = [l for l in txt.splitlines() if l.strip() and not l.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(rows)), sep=r"\s+", names=cols)
    df = df[["MH", "logAge", "Mini", "Mass", "logL", "logTe", "logg", "label",
             "Gmag", "G_BPmag", "G_RPmag"]].copy()
    df["logAge"] = df.logAge.round(2)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    print(f"[PARSEC] {len(df):,} puntos descargados")
    return df


VIZIER_MIRRORS = ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu"]


def _vizier_query(catalog: str, **constraints):
    """Consulta VizieR probando varios servidores espejo (CDS Estrasburgo, CfA Harvard)."""
    from astroquery.vizier import Vizier
    last = None
    for server in VIZIER_MIRRORS:
        try:
            v = Vizier(columns=["**"], row_limit=-1)
            v.VIZIER_SERVER = server
            t = v.query_constraints(catalog=catalog, **constraints)
            if len(t):
                return t[0].to_pandas()
        except Exception as err:
            last = err
            print(f"[VizieR] {server} no respondió ({type(err).__name__}); probando otro espejo…")
    raise QueryError(f"VizieR no devolvió {catalog}: {last!r}")


def query_literature(cache_dir: str | Path, force: bool = False):
    """Descarga de VizieR los parámetros de NGC 6405 y la lista de miembros de referencia.

    * Cantat-Gaudin et al. (2020), A&A 640, A1  — tabla J/A+A/640/A1/table1
    * Hunt & Reffert (2023), A&A 673, A114       — J/A+A/673/A114/clusters y /members

    Returns
    -------
    (pd.DataFrame, pd.DataFrame)
        Tabla de parámetros (una fila por catálogo) y miembros de Hunt & Reffert.
    """
    cache_dir = Path(cache_dir)
    f_par, f_mem = cache_dir / "literature_NGC6405.csv", cache_dir / "members_HuntReffert2023.csv"
    if f_par.exists() and f_mem.exists() and not force:
        return pd.read_csv(f_par), pd.read_csv(f_mem)
    cg = _vizier_query("J/A+A/640/A1/table1", Cluster="NGC_6405")
    cg["catalogo"] = "Cantat-Gaudin+2020"
    hr = _vizier_query("J/A+A/673/A114/clusters", Name="NGC_6405")
    hr["catalogo"] = "Hunt & Reffert 2023"
    par = pd.concat([cg, hr], ignore_index=True)
    mem = _vizier_query("J/A+A/673/A114/members", Name="NGC_6405")
    par.to_csv(f_par, index=False)
    mem.to_csv(f_mem, index=False)
    return par, mem


# =============================================================================
# 3. ETAPA 2 — BASE DE DATOS SQLITE
# =============================================================================
SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

-- Tabla maestra: una fila por estrella (fuente de Gaia)
CREATE TABLE IF NOT EXISTS stars (
    source_id   INTEGER PRIMARY KEY,   -- identificador único de Gaia DR3
    ra          REAL NOT NULL,         -- ascensión recta [deg] (ICRS, J2016.0)
    dec         REAL NOT NULL,         -- declinación [deg]
    l           REAL,                  -- longitud galáctica [deg]
    b           REAL,                  -- latitud galáctica [deg]
    r_deg       REAL,                  -- separación angular al centro de M6 [deg]
    retrieved_at TEXT                  -- fecha de descarga (UTC, ISO-8601)
);

-- Astrometría (paralaje y movimiento propio)
CREATE TABLE IF NOT EXISTS astrometry (
    source_id        INTEGER PRIMARY KEY REFERENCES stars(source_id),
    parallax         REAL,   -- [mas] tal como lo publica Gaia
    parallax_error   REAL,   -- [mas]
    parallax_corr    REAL,   -- [mas] corregido por punto cero (Lindegren+2021)
    zpt              REAL,   -- [mas] punto cero aplicado
    pmra             REAL,   -- μα* = μα cos δ [mas/yr]
    pmra_error       REAL,   -- [mas/yr]
    pmdec            REAL,   -- μδ [mas/yr]
    pmdec_error      REAL,   -- [mas/yr]
    pmra_pmdec_corr  REAL,   -- correlación entre μα* y μδ
    ruwe             REAL    -- renormalised unit weight error
);

-- Fotometría Gaia
CREATE TABLE IF NOT EXISTS photometry (
    source_id   INTEGER PRIMARY KEY REFERENCES stars(source_id),
    g_mag       REAL,   -- magnitud G [mag]
    bp_mag      REAL,   -- magnitud G_BP [mag]
    rp_mag      REAL,   -- magnitud G_RP [mag]
    bp_rp       REAL,   -- color BP−RP [mag]
    g_flux_snr  REAL    -- S/N del flujo G
);

-- Parámetros astrofísicos (Apsis: GSP-Phot, FLAME, ESP-HS) y espectroscopía RVS
CREATE TABLE IF NOT EXISTS astrophysics (
    source_id     INTEGER PRIMARY KEY REFERENCES stars(source_id),
    teff          REAL,   -- temperatura efectiva GSP-Phot [K]
    logg          REAL,   -- gravedad superficial [dex, cgs]
    mh            REAL,   -- metalicidad GSP-Phot [dex]
    ag            REAL,   -- extinción en G GSP-Phot [mag]
    radius        REAL,   -- radio GSP-Phot [Rsun]
    lum_flame     REAL,   -- luminosidad FLAME [Lsun]
    mass_flame    REAL,   -- masa FLAME [Msun]
    age_flame     REAL,   -- edad FLAME [Gyr]
    spectraltype  TEXT,   -- tipo espectral ESP-HS
    rv            REAL,   -- velocidad radial [km/s]
    rv_error      REAL    -- [km/s]
);

-- Pertenencia al cúmulo (resultado de NUESTRO análisis)
CREATE TABLE IF NOT EXISTS membership (
    source_id    INTEGER PRIMARY KEY REFERENCES stars(source_id),
    prob         REAL,     -- probabilidad de pertenencia (0–1)
    is_member    INTEGER,  -- 1 si prob ≥ umbral
    method       TEXT,     -- algoritmo usado
    mass_iso     REAL,     -- masa estimada con la isócrona PARSEC [Msun]
    abs_g        REAL      -- magnitud absoluta M_G corregida de extinción [mag]
);

-- Parámetros globales del cúmulo derivados en el notebook
CREATE TABLE IF NOT EXISTS cluster_params (
    param   TEXT PRIMARY KEY,
    value   REAL,
    error   REAL,
    unit    TEXT,
    method  TEXT
);

-- Metadatos: hacen la base de datos autodocumentada y trazable
CREATE TABLE IF NOT EXISTS metadata (
    key   TEXT PRIMARY KEY,
    value TEXT
);

-- Registro de consultas remotas ejecutadas
CREATE TABLE IF NOT EXISTS query_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    service     TEXT,
    query       TEXT,
    n_rows      INTEGER,
    executed_at TEXT
);

-- Índices para acelerar los filtros más usados
CREATE INDEX IF NOT EXISTS idx_phot_g      ON photometry(g_mag);
CREATE INDEX IF NOT EXISTS idx_astro_plx   ON astrometry(parallax_corr);
CREATE INDEX IF NOT EXISTS idx_memb_prob   ON membership(prob);
CREATE INDEX IF NOT EXISTS idx_stars_r     ON stars(r_deg);
"""


def angular_sep_deg(ra, dec, ra0=M6_RA, dec0=M6_DEC):
    """Separación angular (fórmula de haversine) entre (ra, dec) y el centro [deg]."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    h = (np.sin((dec - dec0) / 2) ** 2 +
         np.cos(dec) * np.cos(dec0) * np.sin((ra - ra0) / 2) ** 2)
    return np.degrees(2 * np.arcsin(np.sqrt(h)))


def create_database(db_path: str | Path, reset: bool = True) -> sqlite3.Connection:
    """Crea (o recrea) la base de datos con el esquema normalizado del proyecto."""
    db_path = Path(db_path)
    if reset and db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def ingest(conn: sqlite3.Connection, df: pd.DataFrame) -> dict:
    """Inserta el catálogo limpio en las tablas stars/astrometry/photometry/astrophysics.

    Usa ``executemany`` dentro de una única transacción (mucho más rápido que
    insertar fila por fila con commits individuales). Devuelve el número de
    filas insertadas por tabla.
    """
    now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    def rows(cols):
        sub = df[cols].astype(object).where(df[cols].notna(), None)
        return [tuple(r) for r in sub.itertuples(index=False, name=None)]

    df = df.copy()
    df["r_deg"] = angular_sep_deg(df.ra.values, df.dec.values)
    df["retrieved_at"] = now
    df["source_id"] = df.source_id.astype("int64")
    spec = {
        "stars": (["source_id", "ra", "dec", "l", "b", "r_deg", "retrieved_at"],
                  ["source_id", "ra", "dec", "l", "b", "r_deg", "retrieved_at"]),
        "astrometry": (["source_id", "parallax", "parallax_error", "parallax_corr", "zpt",
                        "pmra", "pmra_error", "pmdec", "pmdec_error", "pmra_pmdec_corr", "ruwe"],
                       None),
        "photometry": (["source_id", "phot_g_mean_mag", "phot_bp_mean_mag",
                        "phot_rp_mean_mag", "bp_rp", "phot_g_mean_flux_over_error"],
                       ["source_id", "g_mag", "bp_mag", "rp_mag", "bp_rp", "g_flux_snr"]),
        "astrophysics": (["source_id", "teff_gspphot", "logg_gspphot", "mh_gspphot",
                          "ag_gspphot", "radius_gspphot", "lum_flame", "mass_flame",
                          "age_flame", "spectraltype_esphs", "radial_velocity",
                          "radial_velocity_error"],
                         ["source_id", "teff", "logg", "mh", "ag", "radius", "lum_flame",
                          "mass_flame", "age_flame", "spectraltype", "rv", "rv_error"]),
    }
    counts = {}
    with conn:  # una sola transacción
        for table, (src, dst) in spec.items():
            dst = dst or src
            q = (f"INSERT OR REPLACE INTO {table} ({', '.join(dst)}) "
                 f"VALUES ({', '.join('?' * len(dst))})")
            data = rows(src)
            conn.executemany(q, data)
            counts[table] = len(data)
    return counts


def set_metadata(conn: sqlite3.Connection, items: dict) -> None:
    """Guarda pares clave-valor en la tabla ``metadata``."""
    with conn:
        conn.executemany("INSERT OR REPLACE INTO metadata VALUES (?, ?)",
                         [(k, str(v)) for k, v in items.items()])


def log_query(conn: sqlite3.Connection, service: str, query: str, n_rows: int) -> None:
    """Registra una consulta remota en ``query_log``."""
    now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    with conn:
        conn.execute("INSERT INTO query_log (service, query, n_rows, executed_at) "
                     "VALUES (?, ?, ?, ?)", (service, query, n_rows, now))


def save_param(conn, param, value, error=None, unit="", method=""):
    """Guarda (o actualiza) un parámetro global del cúmulo en ``cluster_params``."""
    with conn:
        conn.execute("INSERT OR REPLACE INTO cluster_params VALUES (?, ?, ?, ?, ?)",
                     (param, float(value),
                      None if error is None or not np.isfinite(error) else float(error),
                      unit, method))


# =============================================================================
# 4. HERRAMIENTAS ESTADÍSTICAS
# =============================================================================
def gaussian_ml(x: np.ndarray, err: np.ndarray, n_iter: int = 200):
    """Media y dispersión intrínseca por máxima verosimilitud con errores individuales.

    Modelo: x_i ~ N(μ, σ_int² + ε_i²). Se maximiza
        ln L = −½ Σ [ (x_i − μ)² / (σ_int² + ε_i²) + ln(σ_int² + ε_i²) ]
    Devuelve (μ, σ_μ, σ_int, σ_σint) con errores de la matriz hessiana.
    """
    from scipy.optimize import minimize
    x, err = np.asarray(x, float), np.asarray(err, float)

    def nll(p):
        mu, ls = p
        v = np.exp(2 * ls) + err ** 2
        return 0.5 * np.sum((x - mu) ** 2 / v + np.log(v))

    p0 = [np.median(x), np.log(max(np.std(x), 1e-3))]
    res = minimize(nll, p0, method="Nelder-Mead",
                   options=dict(maxiter=4000, xatol=1e-8, fatol=1e-8))
    mu, ls = res.x
    # hessiana numérica
    h = np.array([1e-4, 1e-4])
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * h[i], np.eye(2)[j] * h[j]
            H[i, j] = (nll(res.x + ei + ej) - nll(res.x + ei - ej)
                       - nll(res.x - ei + ej) + nll(res.x - ei - ej)) / (4 * h[i] * h[j])
    cov = np.linalg.inv(H)
    sig = np.exp(ls)
    return mu, np.sqrt(cov[0, 0]), sig, sig * np.sqrt(cov[1, 1])


def powerlaw_mle(m: np.ndarray, m_min: float, m_max: float):
    """Pendiente α de dN/dm ∝ m^(−α) por máxima verosimilitud (truncada en [m_min, m_max]).

    Evita los sesgos del ajuste lineal a un histograma en escala log-log
    (Maschberger & Kroupa 2009). Devuelve (α, σ_α, N).
    """
    from scipy.optimize import minimize_scalar
    m = np.asarray(m)
    m = m[(m >= m_min) & (m <= m_max)]
    lnm = np.log(m)

    def nll(a):
        if abs(a - 1) < 1e-6:
            norm = np.log(np.log(m_max / m_min))
        else:
            norm = np.log((m_max ** (1 - a) - m_min ** (1 - a)) / (1 - a))
        return a * lnm.sum() + len(m) * norm

    res = minimize_scalar(nll, bounds=(-2, 6), method="bounded")
    a = res.x
    d = 1e-3
    curv = (nll(a + d) - 2 * nll(a) + nll(a - d)) / d ** 2
    return a, 1 / np.sqrt(curv), len(m)


# =============================================================================
# 5. MODELOS FÍSICOS
# =============================================================================
def king_profile(r, k, rc, rt, bg):
    """Perfil de densidad superficial de King (1962).

    Σ(r) = k [ 1/√(1+(r/r_c)²) − 1/√(1+(r_t/r_c)²) ]² + Σ_bg   para r < r_t
    Σ(r) = Σ_bg                                                 para r ≥ r_t
    """
    r = np.asarray(r, float)
    term = 1 / np.sqrt(1 + (r / rc) ** 2) - 1 / np.sqrt(1 + (rt / rc) ** 2)
    return np.where(r < rt, k * term ** 2, 0.0) + bg


def isochrone_track(iso: pd.DataFrame, logage: float, mh: float, ebv: float,
                    dm: float, max_label: int = 7) -> pd.DataFrame:
    """Selecciona una isócrona y la lleva al espacio observado (color, G aparente).

    G = M_G + μ + R_G E(B−V);   (BP−RP) = (BP−RP)_0 + (R_BP − R_RP) E(B−V)
    Se conservan las fases evolutivas hasta ``max_label`` (7 = AGB temprana) para
    no mezclar pulsos térmicos.
    """
    s = iso[(np.isclose(iso.logAge, logage)) & (np.isclose(iso.MH, mh)) &
            (iso.label <= max_label)].copy()
    s["color"] = s.G_BPmag - s.G_RPmag + (R_BP - R_RP) * ebv
    s["G"] = s.Gmag + dm + R_G * ebv
    return s


def isochrone_distance(obs_c, obs_g, iso_c, iso_g, w_c=4.0):
    """Distancia mínima (en el plano color-magnitud) de cada estrella a la isócrona.

    La isócrona se densifica por interpolación lineal y se usa un KD-tree.
    El color se pondera ×w_c porque su rango es ~4 veces menor que el de G.
    """
    from scipy.spatial import cKDTree
    t = np.linspace(0, 1, len(iso_c))
    tt = np.linspace(0, 1, 20 * len(iso_c))
    ic = np.interp(tt, t, iso_c)
    ig = np.interp(tt, t, iso_g)
    tree = cKDTree(np.c_[w_c * ic, ig])
    d, _ = tree.query(np.c_[w_c * np.asarray(obs_c), np.asarray(obs_g)])
    return d


def fit_isochrone_grid(members: pd.DataFrame, iso: pd.DataFrame, dm: float,
                       ebv_grid=np.arange(0.0, 0.401, 0.01), weights=None,
                       d_clip: float = 0.5):
    """Ajuste de isócrona por búsqueda en malla (edad, [M/H], E(B−V)).

    El módulo de distancia μ = 5 log10(d/10 pc) se fija con el paralaje
    (independiente de la fotometría). Para cada combinación se calcula la
    distancia CMD de cada miembro a la isócrona y se minimiza un χ² robusto:
        χ² = Σ w_i · min(d_i, d_clip)²
    El recorte d_clip evita que binarias o contaminantes dominen el ajuste.
    Devuelve un DataFrame con el χ² de toda la malla, ordenado.
    """
    gcol = "g_mag" if "g_mag" in members else "phot_g_mean_mag"
    c, g = members.bp_rp.values, members[gcol].values
    w = np.ones(len(c)) if weights is None else np.asarray(weights)
    out = []
    for (la, mh), s in iso[iso.label <= 7].groupby(["logAge", "MH"]):
        s = s.sort_values("Mini")
        for ebv in ebv_grid:
            ic = s.G_BPmag - s.G_RPmag + (R_BP - R_RP) * ebv
            ig = s.Gmag + dm + R_G * ebv
            d = isochrone_distance(c, g, ic.values, ig.values)
            out.append((la, mh, ebv, np.sum(w * np.minimum(d, d_clip) ** 2)))
    res = pd.DataFrame(out, columns=["logAge", "MH", "EBV", "chi2"])
    return res.sort_values("chi2").reset_index(drop=True)


def mass_from_isochrone(abs_g0: np.ndarray, iso_sel: pd.DataFrame) -> np.ndarray:
    """Masa de cada estrella interpolando M_G,0 → M_ini sobre la secuencia principal.

    Solo se usan fases con label ≤ 1 (pre-secuencia y secuencia principal),
    donde la relación masa–luminosidad es monótona. Fuera de rango → NaN.
    """
    s = iso_sel[iso_sel.label <= 1].sort_values("Gmag")
    mg, mi = s.Gmag.values, s.Mini.values
    out = np.interp(abs_g0, mg, mi, left=np.nan, right=np.nan)
    return out


# =============================================================================
# 6. SIMULACIONES
# =============================================================================
def plummer_sphere(n: int, mass: np.ndarray, a: float, seed: int = 1,
                   virial_ratio: float = 0.5):
    """Genera posiciones y velocidades de una esfera de Plummer (Aarseth+1974).

    ρ(r) = (3M / 4πa³) (1 + r²/a²)^(−5/2).  Radio de media masa r_h ≈ 1.305 a.
    Las velocidades se muestrean de la función de distribución exacta y luego se
    reescalan para obtener el cociente virial Q = T/|W| pedido
    (Q = 0.5 equilibrio; Q > 0.5 supervirial → el cúmulo se expande).
    Unidades: pc, pc/Myr, Msun.
    """
    rng = np.random.default_rng(seed)
    M = mass.sum()
    X1 = rng.uniform(1e-3, 0.999, n)
    r = a / np.sqrt(X1 ** (-2 / 3) - 1)
    r = np.minimum(r, 10 * a)

    def iso_vec(rr):
        cth = rng.uniform(-1, 1, n)
        ph = rng.uniform(0, 2 * np.pi, n)
        sth = np.sqrt(1 - cth ** 2)
        return np.c_[rr * sth * np.cos(ph), rr * sth * np.sin(ph), rr * cth]

    pos = iso_vec(r)
    # muestreo por rechazo de q = v/v_esc con g(q) ∝ q² (1−q²)^(7/2)
    q = np.empty(n)
    i = 0
    while i < n:
        x, y = rng.uniform(0, 1, 2)
        if 0.1 * y < x ** 2 * (1 - x ** 2) ** 3.5:
            q[i] = x
            i += 1
    vesc = np.sqrt(2 * G_PC_MSUN_MYR * M / np.sqrt(r ** 2 + a ** 2))
    vel = iso_vec(q * vesc)
    pos -= np.average(pos, axis=0, weights=mass)
    vel -= np.average(vel, axis=0, weights=mass)
    # reescalar al cociente virial pedido
    T, W = energies(pos, vel, mass, eps=0.0)
    vel *= np.sqrt(virial_ratio * abs(W) / T)
    return pos, vel


def accelerations(pos, mass, eps):
    """Aceleración gravitatoria por suma directa con suavizado de Plummer ε.

    a_i = −G Σ_j m_j (r_i − r_j) / (|r_i − r_j|² + ε²)^{3/2}

    Implementación O(N²) vectorizada: con w_ij = m_j / (r_ij² + ε²)^{3/2},
    a_i = −G [ r_i Σ_j w_ij − Σ_j w_ij r_j ], que son dos productos matriciales
    (mucho más rápido que construir el arreglo N×N×3 de diferencias).
    """
    sq = np.einsum("ij,ij->i", pos, pos)
    r2 = sq[:, None] + sq[None, :] - 2.0 * pos @ pos.T
    np.maximum(r2, 0.0, out=r2)
    r2 += eps ** 2
    w = 1.0 / (r2 * np.sqrt(r2))   # = r2^(-3/2), pero ~3 veces más rápido que **-1.5
    np.fill_diagonal(w, 0.0)
    w *= mass[None, :]
    return -G_PC_MSUN_MYR * (pos * w.sum(1)[:, None] - w @ pos)


def energies(pos, vel, mass, eps):
    """Energía cinética T = ½ Σ m v² y potencial W = −G Σ_{i<j} m_i m_j / √(r_ij² + ε²)."""
    T = 0.5 * np.sum(mass * (vel ** 2).sum(1))
    sq = np.einsum("ij,ij->i", pos, pos)
    r2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * pos @ pos.T, 0.0) + eps ** 2
    inv = 1.0 / np.sqrt(r2)
    np.fill_diagonal(inv, 0.0)
    W = -0.5 * G_PC_MSUN_MYR * mass @ inv @ mass
    return T, W


def tidal_acc(pos, vel, A, B, nu2):
    """Aceleraciones de Hill en el sistema co-rotante con el cúmulo.

    Ecuaciones de Hill (aproximación de marea lineal, x → anticentro, y → rotación):
        ẍ =  2Ω ẏ + 4AΩ x
        ÿ = −2Ω ẋ
        z̈ = −ν² z
    con Ω = A − B (constantes de Oort) y ν² la frecuencia vertical al cuadrado.
    """
    Om = A - B
    ax = 2 * Om * vel[:, 1] + 4 * A * Om * pos[:, 0]
    ay = -2 * Om * vel[:, 0]
    az = -nu2 * pos[:, 2]
    return np.c_[ax, ay, az]


def jacobi_energy(pos, vel, mass, eps, tidal=None):
    """Energía total; con campo de marea, la energía de Jacobi (la que se conserva).

    E_J = T + W + Σ m_i Φ_eff(r_i),  Φ_eff = −2AΩ x² + ½ ν² z².
    La fuerza de Coriolis no realiza trabajo, por eso E_J es constante.
    """
    T, W = energies(pos, vel, mass, eps)
    E = T + W
    if tidal:
        A, B, nu2 = tidal
        Om = A - B
        E += np.sum(mass * (-2 * A * Om * pos[:, 0] ** 2 + 0.5 * nu2 * pos[:, 2] ** 2))
    return E


def run_nbody(pos, vel, mass, t_end, dt, eps=0.1, tidal=None, n_snap=100, verbose=True):
    """Integra el sistema de N cuerpos con el esquema leapfrog (kick-drift-kick).

    Leapfrog es simpléctico y reversible: conserva muy bien la energía a largo
    plazo, ideal para dinámica estelar. Si ``tidal=(A, B, ν²)`` se añade el campo
    de marea galáctico de Hill; como la fuerza de Coriolis depende de la velocidad,
    el último "kick" usa una velocidad predicha (esquema semi-implícito).
    Devuelve (tiempos, posiciones[n_snap+1, N, 3], velocidades, energía de Jacobi).
    """
    n_steps = int(np.ceil(t_end / dt))
    every = max(1, n_steps // n_snap)
    acc = accelerations(pos, mass, eps)
    if tidal:
        acc = acc + tidal_acc(pos, vel, *tidal)
    ts, P, V = [0.0], [pos.copy()], [vel.copy()]
    E = [jacobi_energy(pos, vel, mass, eps, tidal)]
    t0 = time.time()
    for step in range(1, n_steps + 1):
        vel_half = vel + 0.5 * dt * acc
        pos = pos + dt * vel_half
        acc_g = accelerations(pos, mass, eps)
        if tidal:
            v_pred = vel_half + 0.5 * dt * (acc_g + tidal_acc(pos, vel_half, *tidal))
            acc = acc_g + tidal_acc(pos, v_pred, *tidal)
        else:
            acc = acc_g
        vel = vel_half + 0.5 * dt * acc
        if step % every == 0:
            ts.append(step * dt)
            P.append(pos.copy())
            V.append(vel.copy())
            E.append(jacobi_energy(pos, vel, mass, eps, tidal))
    if verbose:
        print(f"  {n_steps} pasos, N={len(mass)}, {time.time()-t0:.0f} s; "
              f"|ΔE/E0| máx = {np.max(np.abs((np.array(E)-E[0])/E[0])):.2e}")
    return np.array(ts), np.array(P), np.array(V), np.array(E)


# ------------------------------------------------------ Órbita galáctica ----
#: Parámetros del potencial tipo MWPotential2014 (Bovy 2015), aproximado con
#: bulbo de Hernquist + disco de Miyamoto–Nagai + halo NFW. Unidades kpc, Msun.
MW_PARAMS = dict(M_b=5.0e9, a_b=0.6,             # bulbo
                 M_d=6.8e10, a_d=3.0, b_d=0.28,   # disco
                 rho0_h=1.07e7, r_s=16.0)         # halo NFW (rho0 en Msun/kpc^3), calibrado para v_c(R0)≈229 km/s
G_KPC = 4.49850215e-12  # G en kpc^3/(Msun Myr^2)
KPCMYR_TO_KMS = 977.792221  # 1 kpc/Myr en km/s


def mw_acceleration(x, y, z, p=MW_PARAMS):
    """Aceleración del potencial galáctico Φ = Φ_bulbo + Φ_disco + Φ_halo [kpc/Myr²].

    Φ_H(r)   = −G M_b / (r + a_b)                            (Hernquist 1990)
    Φ_MN(R,z)= −G M_d / √(R² + (a_d + √(z² + b_d²))²)        (Miyamoto & Nagai 1975)
    Φ_NFW(r) = −4πG ρ0 r_s³ ln(1 + r/r_s) / r                (Navarro, Frenk & White 1997)
    """
    r = np.sqrt(x * x + y * y + z * z)
    R2 = x * x + y * y
    # bulbo
    fb = -G_KPC * p["M_b"] / (r * (r + p["a_b"]) ** 2)
    # disco
    zb = np.sqrt(z * z + p["b_d"] ** 2)
    D = (R2 + (p["a_d"] + zb) ** 2) ** 1.5
    fdR = -G_KPC * p["M_d"] / D
    fdz = fdR * (p["a_d"] + zb) / zb
    # halo
    Mh = 4 * np.pi * p["rho0_h"] * p["r_s"] ** 3 * (np.log(1 + r / p["r_s"]) - r / (r + p["r_s"]))
    fh = -G_KPC * Mh / r ** 3
    ax = (fb + fh) * x + fdR * x
    ay = (fb + fh) * y + fdR * y
    az = (fb + fh) * z + fdz * z
    return ax, ay, az


def circular_velocity(R, p=MW_PARAMS):
    """Velocidad circular en el plano [km/s] a radio R [kpc]."""
    R = np.asarray(R, float)
    ax, _, _ = mw_acceleration(R, 0.0 * R, 0.0 * R, p)
    return np.sqrt(-ax * R) * KPCMYR_TO_KMS


def integrate_orbit(w0, t_end, dt=0.1):
    """Integra una órbita en el potencial galáctico con leapfrog.

    w0 = (x, y, z [kpc], vx, vy, vz [kpc/Myr]); t_end < 0 integra hacia el pasado.
    Devuelve (t [Myr], w[n, 6]).
    """
    n = int(abs(t_end) / dt)
    h = np.sign(t_end) * dt
    w = np.empty((n + 1, 6))
    w[0] = w0
    x, v = np.array(w0[:3], float), np.array(w0[3:], float)
    a = np.array(mw_acceleration(*x))
    for i in range(1, n + 1):
        v = v + 0.5 * h * a
        x = x + h * v
        a = np.array(mw_acceleration(*x))
        v = v + 0.5 * h * a
        w[i, :3], w[i, 3:] = x, v
    return np.arange(n + 1) * h, w
