"""
dashboard.py — Construye el dashboard interactivo de M6 como un único HTML autocontenido.

El archivo resultante incluye la librería plotly.js completa (funciona sin internet)
y un poco de JavaScript propio para enlazar la selección entre gráficas
("linked brushing"): lo que se selecciona en el diagrama de movimientos propios
se resalta en el mapa del cielo y en el diagrama color-magnitud.

Uso (desde el notebook):
    import dashboard as dash
    dash.build_dashboard("dashboard.html", mem=..., field=..., ...)
"""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import get_plotlyjs

C_MEM, C_FIELD, C_ISO, C_AQUA, C_VIOLET, C_RED = (
    "#257de0", "#b5b5b5", "#f47230", "#00b894", "#6a4ce2", "#ec4647")
FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=12, color="#222")
TEFF_SCALE = "RdBu"  # rojo = frío, azul = caliente (convención astronómica)


def _layout(fig, title, height=520):
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=15)), height=height,
                      font=FONT, template="plotly_white", margin=dict(l=60, r=20, t=60, b=50),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1))
    return fig


def _div(fig, div_id):
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id=div_id,
                       config=dict(displaylogo=False, responsive=True))


# --------------------------------------------------------------------------- figuras
def fig_linked(mem, field, iso_track):
    """VPD + cielo + CMD en una figura; las 3 trazas de miembros comparten el orden de filas."""
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=("Movimientos propios (selecciona aquí)", "Cielo", "Diagrama color-magnitud"))
    fs = field.sample(min(5000, len(field)), random_state=1)
    hover = ("<b>Gaia DR3 %{customdata[0]}</b><br>G = %{customdata[1]:.2f} mag<br>BP−RP = %{customdata[2]:.2f}"
             "<br>ϖ = %{customdata[3]:.3f} mas<br>Teff = %{customdata[4]:.0f} K<br>Masa = %{customdata[5]:.2f} M☉"
             "<br>p(miembro) = %{customdata[6]:.2f}<extra></extra>")
    cd = np.c_[mem.source_id.astype(str), mem.g_mag, mem.bp_rp, mem.parallax_corr,
               mem.teff.fillna(np.nan), mem.mass_iso, mem.prob]
    common = dict(mode="markers", customdata=cd, hovertemplate=hover,
                  selected=dict(marker=dict(color=C_RED, size=7, opacity=1)),
                  unselected=dict(marker=dict(opacity=0.25)))
    # campo
    fopts = dict(mode="markers", marker=dict(color=C_FIELD, size=3, opacity=0.35), hoverinfo="skip",
                 name="Campo (muestra 5 000)", legendgroup="f")
    fig.add_trace(go.Scattergl(x=fs.pmra, y=fs.pmdec, showlegend=True, **fopts), 1, 1)
    fig.add_trace(go.Scattergl(x=fs.ra, y=fs.dec, showlegend=False, **fopts), 1, 2)
    fig.add_trace(go.Scattergl(x=fs.bp_rp, y=fs.g_mag, showlegend=False, **fopts), 1, 3)
    # miembros (índices de traza 3, 4, 5)
    mk = dict(color=C_MEM, size=5)
    fig.add_trace(go.Scattergl(x=mem.pmra, y=mem.pmdec, marker=mk, name="Miembros de M6", legendgroup="m", **common), 1, 1)
    fig.add_trace(go.Scattergl(x=mem.ra, y=mem.dec, marker=mk, showlegend=False, legendgroup="m", **common), 1, 2)
    fig.add_trace(go.Scattergl(x=mem.bp_rp, y=mem.g_mag, marker=mk, showlegend=False, legendgroup="m", **common), 1, 3)
    fig.add_trace(go.Scatter(x=iso_track.color, y=iso_track.G, mode="lines", line=dict(color=C_ISO, width=2.5),
                             name="Isócrona PARSEC", hoverinfo="skip"), 1, 3)
    fig.update_xaxes(title_text="μα* [mas/yr]", range=[-6, 3], row=1, col=1)
    fig.update_yaxes(title_text="μδ [mas/yr]", range=[-11, 0], row=1, col=1)
    fig.update_xaxes(title_text="α [deg]", autorange="reversed", row=1, col=2)
    fig.update_yaxes(title_text="δ [deg]", scaleanchor="x2", scaleratio=1 / np.cos(np.radians(-32.24)), row=1, col=2)
    fig.update_xaxes(title_text="G_BP − G_RP [mag]", range=[-0.4, 4], row=1, col=3)
    fig.update_yaxes(title_text="G [mag]", autorange="reversed", row=1, col=3)
    fig.update_layout(dragmode="lasso")
    return _layout(fig, "Exploración enlazada: selecciona estrellas con el lazo en cualquier panel", 540)


def fig_3d(mem, D):
    z = 1000 / mem.parallax_corr - D
    fig = go.Figure(go.Scatter3d(
        x=mem.x_pc, y=mem.y_pc, z=z, mode="markers",
        marker=dict(size=np.clip(mem.mass_iso * 1.6, 1.5, 9), color=mem.teff, colorscale=TEFF_SCALE,
                    cmin=3500, cmax=12000, colorbar=dict(title="Teff [K]"), opacity=0.8),
        customdata=np.c_[mem.source_id.astype(str), mem.mass_iso],
        hovertemplate="Gaia DR3 %{customdata[0]}<br>Masa %{customdata[1]:.2f} M☉<extra></extra>"))
    fig.update_layout(scene=dict(xaxis_title="x este [pc]", yaxis_title="y norte [pc]",
                                 zaxis_title="Δd a lo largo de la visual [pc]", aspectmode="data"))
    return _layout(fig, "Distribución 3D (tamaño ∝ masa, color = Teff)", 600)


def fig_king(king):
    import m6_tools as mt
    R, s, e, popt, k = king["R"], king["sig"], king["err"], king["popt"], king["deg2pc"]
    rr = np.logspace(-2, np.log10(1.25), 200)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=R, y=s, error_y=dict(array=e), mode="markers", marker=dict(color=C_MEM, size=8),
                             name="Miembros", hovertemplate="R = %{x:.2f} pc<br>Σ = %{y:.0f} deg⁻²<extra></extra>"))
    fig.add_trace(go.Scatter(x=rr * k, y=mt.king_profile(rr, *popt), mode="lines", line=dict(color=C_ISO, width=2.5),
                             name=f"King: r_c={popt[1]*k:.1f} pc, r_t={popt[2]*k:.1f} pc"))
    fig.update_xaxes(type="log", title_text="R [pc]"); fig.update_yaxes(type="log", title_text="Σ [estrellas deg⁻²]")
    return _layout(fig, "Perfil de densidad radial", 430)


def fig_mf(mem, summary):
    m = mem.mass_iso.dropna().values
    mb = np.logspace(np.log10(0.1), np.log10(m.max() * 1.05), 18)
    N, _ = np.histogram(m, mb)
    c, d = np.sqrt(mb[1:] * mb[:-1]), np.diff(mb)
    ok = N > 0
    fig = go.Figure(go.Scatter(x=c[ok], y=(N / d)[ok], error_y=dict(array=(np.sqrt(N) / d)[ok]), mode="markers",
                               marker=dict(color=C_MEM, size=8), name="Miembros",
                               hovertemplate="m = %{x:.2f} M☉<br>dN/dm = %{y:.1f}<extra></extra>"))
    fig.update_xaxes(type="log", title_text="m [M☉]"); fig.update_yaxes(type="log", title_text="dN/dm [M☉⁻¹]")
    return _layout(fig, f"Función de masa (α para m>1 M☉ = {summary['ALPHA']:.2f} ± {summary['ALPHA_E']:.2f}; Salpeter 2.35)", 430)


def _anim_controls(frames_names, duration):
    return dict(
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=-0.08, xanchor="left", direction="left",
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=duration, redraw=False),
                                                         fromcurrent=True, transition=dict(duration=0))]),
                                   dict(label="❚❚ Pausa", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, y=-0.02, x=0.16, len=0.84, currentvalue=dict(prefix="t = "),
                      steps=[dict(label=n, method="animate",
                                  args=[[n], dict(mode="immediate", frame=dict(duration=0, redraw=False))])
                             for n in frames_names])])


def fig_ballistic(b):
    T, X0, Y0, VX, VY = b["T"], b["X0"], b["Y0"], b["VX"], b["VY"]
    th = np.linspace(0, 2 * np.pi, 200)
    base = go.Scatter(x=X0, y=Y0, mode="markers",
                      marker=dict(color=b["vR"], colorscale="RdBu_r", cmin=-1.5, cmax=1.5, size=6,
                                  colorbar=dict(title="v_R [km/s]")), hoverinfo="skip", name="Miembros")
    circ = go.Scatter(x=b["RT"] * np.cos(th), y=b["RT"] * np.sin(th), mode="lines",
                      line=dict(color=C_ISO, dash="dash"), name="r_t (King)", hoverinfo="skip")
    names = [f"{t:.1f} Myr" for t in T]
    frames = [go.Frame(name=n, data=[go.Scatter(x=np.round(X0 + VX * t, 2), y=np.round(Y0 + VY * t, 2))], traces=[0])
              for n, t in zip(names, T)]
    fig = go.Figure(data=[base, circ], frames=frames)
    fig.update_xaxes(range=[25, -25], title_text="x (este) [pc]")
    fig.update_yaxes(range=[-25, 25], title_text="y (norte) [pc]", scaleanchor="x")
    fig.update_layout(**_anim_controls(names, 120))
    return _layout(fig, "Animación 1 — Movimiento balístico (sin gravedad) de los miembros observados", 620)


def fig_orbit(o):
    t, wc, ws = o["t"], o["w_cl"], o["w_sun"]
    idx = np.linspace(len(t) - 1, 0, 80).astype(int)
    th = np.linspace(0, 2 * np.pi, 200)
    data = [go.Scatter(x=wc[:, 0], y=wc[:, 1], mode="lines", line=dict(color=C_MEM, width=1), opacity=0.25,
                       name="Órbita M6 (−250 Myr → hoy)", hoverinfo="skip"),
            go.Scatter(x=[wc[idx[0], 0]], y=[wc[idx[0], 1]], mode="markers", marker=dict(color=C_MEM, size=12), name="M6"),
            go.Scatter(x=[ws[idx[0], 0]], y=[ws[idx[0], 1]], mode="markers", marker=dict(color=C_ISO, size=12), name="Sol"),
            go.Scatter(x=[0], y=[0], mode="markers", marker=dict(symbol="star", size=14, color="#222"), name="Centro galáctico")]
    for Rc in [4, 8]:
        data.append(go.Scatter(x=Rc * np.cos(th), y=Rc * np.sin(th), mode="lines", line=dict(color="#ddd", width=1),
                               showlegend=False, hoverinfo="skip"))
    names = [f"{t[i]:.0f} Myr" for i in idx]
    frames = [go.Frame(name=n, data=[go.Scatter(x=[wc[i, 0]], y=[wc[i, 1]]), go.Scatter(x=[ws[i, 0]], y=[ws[i, 1]])],
                       traces=[1, 2]) for n, i in zip(names, idx)]
    fig = go.Figure(data=data, frames=frames)
    fig.update_xaxes(range=[-10, 10], title_text="X [kpc]")
    fig.update_yaxes(range=[-10, 10], title_text="Y [kpc]", scaleanchor="x")
    fig.update_layout(**_anim_controls(names, 100))
    return _layout(fig, f"Animación 2 — Órbita galáctica de M6 y del Sol (M6 nació hace ≈{o['age']:.0f} Myr)", 620)


def fig_nbody(nb, R_J, m_part):
    names_sim = list(nb)
    ts = nb[names_sim[0]][0]
    fig = make_subplots(rows=1, cols=2, subplot_titles=names_sim, horizontal_spacing=0.08)
    th = np.linspace(0, 2 * np.pi, 200)
    size = np.clip(m_part * 2.5, 2, 12)
    for j, (name, col) in enumerate(zip(names_sim, [C_MEM, C_RED])):
        P = nb[name][1]
        fig.add_trace(go.Scattergl(x=P[0, :, 1], y=P[0, :, 0], mode="markers", marker=dict(color=col, size=size, opacity=0.6),
                                   name=name, hoverinfo="skip"), 1, j + 1)
    for j in range(2):
        fig.add_trace(go.Scatter(x=R_J * np.cos(th), y=R_J * np.sin(th), mode="lines", line=dict(color="#555", dash="dash"),
                                 name="Radio de Jacobi", showlegend=(j == 0), hoverinfo="skip"), 1, j + 1)
    names = [f"{t:.0f} Myr" for t in ts]
    frames = [go.Frame(name=n, data=[go.Scattergl(x=np.round(nb[s][1][i, :, 1], 2), y=np.round(nb[s][1][i, :, 0], 2))
                                     for s in names_sim], traces=[0, 1])
              for i, n in enumerate(names)]
    fig.frames = frames
    for j in range(2):
        fig.update_xaxes(range=[-60, 60], title_text="y [pc] (rotación galáctica)", row=1, col=j + 1)
        fig.update_yaxes(range=[-60, 60], title_text="x [pc] (anticentro)", row=1, col=j + 1)
    fig.update_layout(**_anim_controls(names, 90))
    return _layout(fig, "Animación 3 — Simulación de N cuerpos en el campo de marea galáctico", 620)


# --------------------------------------------------------------------------- página
CSS = """
:root{color-scheme:light;--bg:#f6f7f9;--card:#fff;--ink:#1d1d1f;--ink2:#5f6368;--acc:#257de0;--line:#e3e5e8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 Inter,Segoe UI,Helvetica,Arial,sans-serif}
header{background:#0f2a4a;color:#fff;padding:28px 36px 22px}header h1{margin:0;font-size:26px}
header p{margin:6px 0 0;color:#c8d6e8;max-width:1100px}
nav{position:sticky;top:0;z-index:9;background:#fff;border-bottom:1px solid var(--line);padding:8px 30px;display:flex;gap:6px;flex-wrap:wrap}
nav a{color:var(--ink2);text-decoration:none;padding:6px 12px;border-radius:6px;font-size:14px}nav a:hover{background:#eef4fc;color:var(--acc)}
main{max-width:1320px;margin:0 auto;padding:24px 28px 60px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:0 0 22px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:24px;font-weight:650}.kpi .l{color:var(--ink2);font-size:13px}.kpi .u{font-size:14px;color:var(--ink2);font-weight:400}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 22px;margin:0 0 22px}
section h2{margin:4px 0 6px;font-size:20px}.note{color:var(--ink2);font-size:14px;margin:0 0 8px;max-width:1150px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:1000px){.grid2{grid-template-columns:1fr}}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left}
th{background:#f1f4f8}td.n{text-align:right;font-variant-numeric:tabular-nums}
.sel-info{font-size:14px;color:var(--ink2);margin:6px 0 0}
footer{color:var(--ink2);font-size:13px;text-align:center;padding:20px}
"""

LINK_JS = """
(function(){
  var gd = document.getElementById('linked');
  var MEM = [3, 4, 5];
  function upd(ev){
    if(!ev || !ev.points){return;}
    var ids = []; ev.points.forEach(function(p){ if(MEM.indexOf(p.curveNumber) >= 0){ ids.push(p.pointIndex); } });
    ids = Array.from(new Set(ids));
    Plotly.restyle(gd, {selectedpoints: [ids, ids, ids]}, MEM);
    var info = document.getElementById('selinfo');
    if(ids.length){
      var g = ids.map(function(i){ return +gd.data[3].customdata[i][1]; });
      var m = ids.map(function(i){ return +gd.data[3].customdata[i][5]; });
      var mean = function(a){ return a.reduce(function(s,x){return s+x;},0)/a.length; };
      info.textContent = ids.length + ' miembros seleccionados · G medio = ' + mean(g).toFixed(2) +
        ' mag · masa media = ' + mean(m).toFixed(2) + ' M☉ · masa total = ' + m.reduce(function(s,x){return s+x;},0).toFixed(0) + ' M☉';
    }
  }
  gd.on('plotly_selected', upd);
  gd.on('plotly_deselect', function(){
    Plotly.restyle(gd, {selectedpoints: [null, null, null]}, MEM);
    document.getElementById('selinfo').textContent = 'Sin selección (doble clic para limpiar).';
  });
})();
"""


def _kpi(label, value, unit=""):
    return f'<div class="kpi"><div class="v">{value} <span class="u">{unit}</span></div><div class="l">{label}</div></div>'


def _results_table(params: pd.DataFrame, lit: pd.DataFrame, s: dict) -> str:
    labels = {
        "parallax": "Paralaje medio", "distance": "Distancia", "distance_modulus": "Módulo de distancia",
        "pmra": "μα*", "pmdec": "μδ", "rv": "Velocidad radial", "age": "Edad (PARSEC)", "E_BV": "E(B−V)",
        "A_V": "A_V", "MH": "[M/H]", "r_core": "Radio del núcleo r_c", "r_tidal_king": "Radio de marea r_t (King)",
        "R50_projected": "Radio de media población R50", "mass_total": "Masa estelar total",
        "N_total": "N total de estrellas", "alpha_MF_high": "Pendiente FM α (m>1 M☉)",
        "alpha_MF_low": "Pendiente FM α (m<1 M☉)", "sigma_1D": "Dispersión de velocidades σ1D",
        "M_dyn": "Masa dinámica (virial)", "Q_virial": "Cociente virial Q", "r_Jacobi": "Radio de Jacobi",
        "t_cross": "Tiempo de cruce (virial)", "t_relax": "Tiempo de relajación t_rh",
        "expansion_kappa": "Gradiente de expansión κ", "rotation_vT": "Rotación ⟨v_T⟩",
        "R_peri": "Pericentro galáctico", "R_apo": "Apocentro galáctico", "eccentricity": "Excentricidad orbital",
        "z_max": "Altura máxima |z|", "n_contaminants": "Contaminantes esperados", "U": "U", "V": "V", "W": "W",
    }
    rows = []
    for _, r in params.iterrows():
        if r.param not in labels:
            continue
        err = "" if pd.isna(r.error) else f" ± {r.error:.3g}"
        rows.append(f"<tr><td>{html.escape(labels[r.param])}</td><td class='n'>{r.value:.4g}{err}</td>"
                    f"<td>{html.escape(str(r.unit))}</td><td>{html.escape(str(r.method))}</td></tr>")
    t1 = ("<table><tr><th>Parámetro</th><th>Valor</th><th>Unidad</th><th>Método</th></tr>" + "".join(rows) + "</table>")
    lrows = "".join(f"<tr><td>{html.escape(i)}</td>" + "".join(
        f"<td class='n'>{'' if pd.isna(v) else f'{v:.4g}'}</td>" for v in lit.loc[i].values) + "</tr>" for i in lit.index)
    t2 = ("<table><tr><th>Parámetro</th>" + "".join(f"<th>{html.escape(c)}</th>" for c in lit.columns) + "</tr>" + lrows + "</table>")
    return t1, t2


def build_dashboard(path, mem, field, iso_track, AGE_MYR, EBV, DM, params, lit, king, ballistic,
                    orbit, nbody, R_J, m_part, summary, interpretation: dict | None = None):
    """Genera el HTML del dashboard. Todos los datos llegan ya calculados desde el notebook."""
    s = summary
    figs = {
        "linked": fig_linked(mem, field, iso_track),
        "f3d": fig_3d(mem, s["D"]),
        "king": fig_king(king),
        "mf": fig_mf(mem, s),
        "ball": fig_ballistic(ballistic),
        "orbit": fig_orbit(orbit),
        "nbody": fig_nbody(nbody, R_J, m_part),
    }
    divs = {k: _div(f, k) for k, f in figs.items()}
    t_params, t_lit = _results_table(params, lit, s)
    it = interpretation or {}
    kpis = "".join([
        _kpi("Miembros (p ≥ 0.7)", f"{s['N']}"),
        _kpi("Distancia", f"{s['D']:.0f} ± {s['D_E']:.0f}", "pc"),
        _kpi("Edad (PARSEC)", f"{s['AGE']:.0f} ± {s['AGE_E']:.0f}", "Myr"),
        _kpi("Masa estelar", f"{s['M']:.0f} ± {s['M_E']:.0f}", "M☉"),
        _kpi("Dispersión σ1D", f"{s['SIG']:.2f} ± {s['SIG_E']:.2f}", "km/s"),
        _kpi("Radio de marea (King)", f"{s['RT']:.1f}", "pc"),
        _kpi("Cociente virial Q", f"{s['Q']:.1f}", "(0.5 = equilibrio)"),
        _kpi("E(B−V)", f"{s['EBV']:.2f}", "mag"),
    ])
    sec = lambda sid, title, note, body: (f'<section id="{sid}"><h2>{title}</h2><p class="note">{note}</p>{body}</section>')
    body = "".join([
        sec("explorar", "1. Exploración enlazada de los datos",
            it.get("linked", "Selecciona con el lazo (o el rectángulo) un grupo de estrellas en cualquier panel: "
                   "se resaltan en los tres. El grumo compacto en movimientos propios es M6; observa que esas "
                   "mismas estrellas forman una concentración en el cielo y una secuencia estrecha (isócrona) en el CMD, "
                   "mientras que las estrellas de campo se dispersan. Pasa el cursor sobre una estrella para ver sus datos."),
            divs["linked"] + '<p class="sel-info" id="selinfo">Sin selección.</p>'),
        sec("estructura", "2. Estructura y función de masa", it.get("structure", ""),
            f'<div class="grid2"><div>{divs["king"]}</div><div>{divs["mf"]}</div></div>'),
        sec("tresd", "3. Vista tridimensional", it.get("3d", "La dimensión a lo largo de la visual se calcula como 1/ϖ − d. "
            "El error típico de paralaje (≈0.05 mas en las estrellas débiles) equivale a ≈10 pc, así que el cúmulo "
            "aparece alargado artificialmente en esa dirección (el «dedo de Dios» astrométrico): la forma real es casi esférica."),
            divs["f3d"]),
        sec("anim1", "4. Cinemática interna observada (balística)", it.get("ballistic", ""), divs["ball"]),
        sec("anim2", "5. Órbita alrededor de la Galaxia", it.get("orbit", ""), divs["orbit"]),
        sec("anim3", "6. Simulación de N cuerpos", it.get("nbody", ""), divs["nbody"]),
        sec("resultados", "7. Resultados y comparación con la literatura", it.get("results", ""),
            f'<div class="grid2"><div>{t_params}</div><div>{t_lit}</div></div>'),
    ])
    page = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>M6 (NGC 6405) — Dashboard Gaia DR3</title><style>{CSS}</style>
<script type="text/javascript">{get_plotlyjs()}</script></head>
<body>
<header><h1>M6 — El cúmulo de la Mariposa (NGC 6405) visto por Gaia DR3</h1>
<p>Dashboard interactivo del proyecto: {s['N']} estrellas miembro seleccionadas de un cono de 1.2° con un modelo de mezcla
gaussiana en (μα*, μδ, ϖ). Distancia, edad, masa, estructura, cinemática, órbita galáctica y simulación de N cuerpos.</p></header>
<nav><a href="#explorar">Exploración</a><a href="#estructura">Estructura</a><a href="#tresd">3D</a>
<a href="#anim1">Cinemática</a><a href="#anim2">Órbita</a><a href="#anim3">N cuerpos</a><a href="#resultados">Resultados</a></nav>
<main><div class="kpis">{kpis}</div>{body}</main>
<footer>Datos: Gaia DR3 (ESA/DPAC), isócronas PARSEC v1.2S, catálogos de Cantat-Gaudin+2020 y Hunt &amp; Reffert 2023 (VizieR).
Generado por notebook.ipynb · Astrofísica Computacional, OAN.</footer>
<script>{LINK_JS}</script>
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path
