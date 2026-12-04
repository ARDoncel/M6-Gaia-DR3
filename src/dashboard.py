"""
dashboard.py — Construye el dashboard interactivo de M6 como un único HTML autocontenido.

El archivo resultante incluye la librería plotly.js completa (funciona sin internet),
un poco de JavaScript propio para enlazar la selección entre gráficas
("linked brushing") y una ficha de resultados ilustrada hecha con SVG.

Uso (desde el notebook):
    import dashboard as dash
    dash.build_dashboard("dashboard.html", d)      # d: diccionario con los resultados del notebook
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import get_plotlyjs
from scipy import stats

import m6_tools as mt

# --------------------------------------------------------------------------- estilo
C_MEM, C_FIELD, C_ISO, C_AQUA, C_VIOLET, C_RED = (
    "#257de0", "#b4bccb", "#f47230", "#00b894", "#6a4ce2", "#ec4647")
INK, INK2, INK3, PANEL, LINE = "#1f2633", "#4a5466", "#7d8799", "#f3f5f8", "#cfd5de"
FONT = dict(family="Lato, Inter, Segoe UI, Helvetica, Arial, sans-serif", size=12, color=INK)
SEQ = [[0, "#eef5fe"], [0.2, "#b6d5f8"], [0.4, "#6aabf1"], [0.6, "#257de0"], [0.8, "#1757ac"], [1, "#0e3d7e"]]
DIV = [[0, "#1757ac"], [0.25, "#6aabf1"], [0.5, "#e9ecf1"], [0.75, "#f08a8b"], [1, "#c93334"]]
TEFF = [[0, "#a3261b"], [0.2, "#e8622c"], [0.4, "#f4b13d"], [0.6, "#8fb6e8"], [0.8, "#3d6fd8"], [1, "#1f3f99"]]
TEFF_TICKS = [3500, 4000, 5000, 6000, 8000, 10000, 15000]

_AX = dict(gridcolor="white", gridwidth=1.2, zeroline=False, ticks="", linecolor=LINE,
           title=dict(font=dict(color=INK2, size=12)), tickfont=dict(color=INK3, size=11))
TEMPLATE = go.layout.Template(layout=dict(
    font=FONT, paper_bgcolor="white", plot_bgcolor=PANEL,
    colorway=[C_MEM, C_ISO, C_AQUA, C_VIOLET, C_RED],
    xaxis=dict(showline=True, **_AX), yaxis=dict(showline=False, **_AX),
    hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(family=FONT["family"], color=INK, size=12)),
    legend=dict(bgcolor="rgba(255,255,255,0.92)", font=dict(size=11)),
    title=dict(font=dict(size=15, color=INK), x=0.01, xanchor="left"),
))


def _layout(fig, title, height=480, legend_top=True):
    fig.update_layout(template=TEMPLATE, title=dict(text=f"<b>{title}</b>"), height=height,
                      margin=dict(l=60, r=24, t=112 if legend_top else 70, b=60))
    if legend_top:
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.09, xanchor="left", x=0))
    fig.update_xaxes(constrain="domain")          # con scaleanchor, encoge el panel en vez de estirar el eje
    fig.update_annotations(font=dict(color=INK, size=13))       # títulos de subpaneles
    return fig


def _div(fig, div_id):
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id=div_id,
                       config=dict(displaylogo=False, responsive=True))


def _teff_marker(teff, size=6, **kw):
    """Marcador coloreado por temperatura (escala logarítmica, rojo = frío, azul = caliente)."""
    return dict(color=np.log10(teff), colorscale=TEFF, cmin=np.log10(3500), cmax=np.log10(15000), size=size,
                line=dict(color="white", width=0.4), **kw)


def _teff_colorbar(**kw):
    return dict(title=dict(text="T<sub>eff</sub> [K]", side="right"), tickvals=np.log10(TEFF_TICKS),
                ticktext=[f"{t:,}".replace(",", " ") for t in TEFF_TICKS], thickness=12, outlinewidth=0, **kw)


def _circle(r, x0=0.0, y0=0.0, n=200):
    th = np.linspace(0, 2 * np.pi, n)
    return x0 + r * np.cos(th), y0 + r * np.sin(th)


# --------------------------------------------------------------------------- brazos espirales
#: Modelo de brazos de Reid et al. (2019, ApJ 885, 131), tabla 2: (β_kink [deg], R_kink [kpc],
#: ψ< [deg], ψ> [deg], rango de β [deg]). ln(R/R_kink) = −(β − β_kink) tan ψ. β = 0 hacia el Sol y
#: crece en el sentido de la rotación galáctica. Es un esquema: los brazos se dibujan como líneas.
ARMS = {
    "Norma–Exterior": (18, 4.46, -1.0, 19.5, (-20, 70)),
    "Escudo–Centauro": (23, 4.91, 14.1, 12.1, (-30, 105)),
    "Sagitario–Carina": (24, 6.04, 17.1, 1.0, (-50, 100)),
    "Local (Orión)": (9, 8.26, 11.4, 11.4, (-15, 30)),
    "Perseo": (40, 8.87, 10.3, 8.7, (-25, 115)),
    "Exterior": (18, 12.24, 3.0, 9.4, (-20, 75)),
}


def spiral_arms(n=400):
    """Coordenadas (x, y) [kpc] de los brazos en el sistema galactocéntrico de astropy (Sol en x < 0)."""
    out = {}
    for name, (bk, rk, psi_lo, psi_hi, (b0, b1)) in ARMS.items():
        beta = np.linspace(b0, b1, n)
        psi = np.where(beta < bk, psi_lo, psi_hi)
        R = rk * np.exp(-np.radians(beta - bk) * np.tan(np.radians(psi)))
        out[name] = (-R * np.cos(np.radians(beta)), R * np.sin(np.radians(beta)))
    return out


# =========================================================================== figuras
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
                  selected=dict(marker=dict(color=C_RED, size=8, opacity=1)),
                  unselected=dict(marker=dict(opacity=0.25)))
    fopts = dict(mode="markers", marker=dict(color=C_FIELD, size=3, opacity=0.45), hoverinfo="skip",
                 name="Campo (muestra de 5 000)", legendgroup="f")
    fig.add_trace(go.Scattergl(x=fs.pmra, y=fs.pmdec, showlegend=True, **fopts), 1, 1)
    fig.add_trace(go.Scattergl(x=fs.ra, y=fs.dec, showlegend=False, **fopts), 1, 2)
    fig.add_trace(go.Scattergl(x=fs.bp_rp, y=fs.g_mag, showlegend=False, **fopts), 1, 3)
    mk = dict(color=C_MEM, size=6, line=dict(color="white", width=0.4))
    fig.add_trace(go.Scattergl(x=mem.pmra, y=mem.pmdec, marker=mk, name="Miembros de M6", legendgroup="m", **common), 1, 1)
    fig.add_trace(go.Scattergl(x=mem.ra, y=mem.dec, marker=mk, showlegend=False, legendgroup="m", **common), 1, 2)
    fig.add_trace(go.Scattergl(x=mem.bp_rp, y=mem.g_mag, marker=mk, showlegend=False, legendgroup="m", **common), 1, 3)
    fig.add_trace(go.Scatter(x=iso_track.color, y=iso_track.G, mode="lines", line=dict(color=INK, width=2.5),
                             name="Isócrona PARSEC", hoverinfo="skip"), 1, 3)
    fig.update_xaxes(title_text="μα* [mas/yr]", range=[-6, 3], row=1, col=1)
    fig.update_yaxes(title_text="μδ [mas/yr]", range=[-11, 0], row=1, col=1)
    fig.update_xaxes(title_text="α [deg]", autorange="reversed", row=1, col=2)
    fig.update_yaxes(title_text="δ [deg]", scaleanchor="x2", scaleratio=1 / np.cos(np.radians(-32.24)), row=1, col=2)
    fig.update_xaxes(title_text="G<sub>BP</sub> − G<sub>RP</sub> [mag]", range=[-0.4, 4], row=1, col=3)
    fig.update_yaxes(title_text="G [mag]", autorange="reversed", row=1, col=3)
    fig.update_layout(dragmode="lasso")
    return _layout(fig, "Exploración enlazada: selecciona estrellas con el lazo en cualquier panel", 540)


def fig_membership(d):
    df_f, mem = d["field"], d["mem"]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.12,
                        subplot_titles=("Movimientos propios y probabilidad", "Paralajes de los miembros",
                                        "¿Cuántas componentes? (etiqueta: N miembros)"))
    fs = df_f.sample(min(6000, len(df_f)), random_state=2)
    fig.add_trace(go.Scattergl(x=fs.pmra, y=fs.pmdec, mode="markers", marker=dict(color=C_FIELD, size=3, opacity=0.5),
                               name="Campo", hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scattergl(x=mem.pmra, y=mem.pmdec, mode="markers", name="Miembros",
                               marker=dict(color=mem.prob, colorscale=SEQ, cmin=0.5, cmax=1, size=6,
                                           line=dict(color="white", width=0.3),
                                           colorbar=dict(title=dict(text="p", side="right"), thickness=10, len=0.8,
                                                         x=0.265, xanchor="left", outlinewidth=0)),
                               hovertemplate="μα* = %{x:.2f}<br>μδ = %{y:.2f}<br>p = %{marker.color:.3f}<extra></extra>"),
                  1, 1)
    fig.update_xaxes(range=[-8, 6], title_text="μα* [mas/yr]", row=1, col=1)
    fig.update_yaxes(range=[-14, 4], title_text="μδ [mas/yr]", row=1, col=1)
    # paralajes
    plx, e = d["plx"], d["plx_edges"]
    h, _ = np.histogram(plx.parallax_corr, e)
    c = 0.5 * (e[1:] + e[:-1])
    fig.add_trace(go.Bar(x=c, y=h, width=np.diff(e) * 0.9, marker=dict(color=C_MEM, line=dict(width=0)),
                         name="Miembros", showlegend=False,
                         hovertemplate="ϖ = %{x:.3f} mas<br>N = %{y}<extra></extra>"), 1, 2)
    xx = np.linspace(e[0], e[-1], 300)
    A, m_, s_ = d["plx_gauss"]
    fig.add_trace(go.Scatter(x=xx, y=A * np.exp(-0.5 * ((xx - m_) / s_) ** 2), mode="lines",
                             line=dict(color=C_ISO, width=2.5), name="Ajuste gaussiano", hoverinfo="skip"), 1, 2)
    fig.add_vline(x=d["plx_mu"], line=dict(color=INK, dash="dash", width=1.5), row=1, col=2)
    fig.add_annotation(x=d["plx_mu"], y=1, yref="y2 domain", text=f"ϖ̄ = {d['plx_mu']:.3f} mas<br>d = {d['D']:.0f} pc",
                       showarrow=False, xanchor="left", xshift=6, yanchor="top", font=dict(size=11, color=INK2), row=1, col=2)
    fig.update_xaxes(title_text="ϖ corregido [mas]", row=1, col=2)
    fig.update_yaxes(title_text="N estrellas", row=1, col=2)
    # BIC
    g = d["gmm_tab"]
    dbic = (g.BIC - g.BIC.min()) / 1e3
    ks = d["K_STABLE"]
    fig.add_vrect(x0=min(ks) - 0.4, x1=max(ks) + 0.4, fillcolor=C_AQUA, opacity=0.15, line_width=0, row=1, col=3)
    fig.add_trace(go.Scatter(x=g.K, y=dbic, mode="lines+markers+text", text=g.N_p07.astype(int), textposition=["top right"] * (len(g) - 1) + ["top center"],
                             textfont=dict(size=10, color=INK2), line=dict(color=C_MEM, width=2.5),
                             marker=dict(size=9, line=dict(color="white", width=1.5)), name="ΔBIC", showlegend=False,
                             hovertemplate="K = %{x}<br>ΔBIC = %{y:.1f}×10³<br>N = %{text}<extra></extra>"), 1, 3)
    fig.add_annotation(x=np.mean(ks), y=0.92, yref="y3 domain", text="cúmulo estable", showarrow=False,
                       font=dict(color="#00876c", size=11), row=1, col=3)
    fig.update_xaxes(title_text="Número de componentes K", row=1, col=3)
    fig.update_yaxes(title_text="ΔBIC [10³]", row=1, col=3)
    return _layout(fig, "Pertenencia: el cúmulo es el grupo compacto en movimiento y distancia", 460)


def fig_cmd(d):
    mem, fs = d["mem"], d["field"].sample(min(6000, len(d["field"])), random_state=3)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=fs.bp_rp, y=fs.g_mag, mode="markers", marker=dict(color=C_FIELD, size=3, opacity=0.45),
                               name="Campo", hoverinfo="skip"))
    noT = mem[mem.teff.isna()]
    fig.add_trace(go.Scattergl(x=noT.bp_rp, y=noT.g_mag, mode="markers", name="Miembro sin T<sub>eff</sub>",
                               marker=dict(color="rgba(0,0,0,0)", size=6, line=dict(color=INK3, width=1)),
                               hovertemplate="BP−RP = %{x:.2f}<br>G = %{y:.2f}<extra></extra>"))
    wT = mem[mem.teff.notna()]
    fig.add_trace(go.Scattergl(
        x=wT.bp_rp, y=wT.g_mag, mode="markers", name="Miembros (color = T<sub>eff</sub>)",
        marker=_teff_marker(wT.teff, 7, colorbar=_teff_colorbar(len=0.75)),
        customdata=np.c_[wT.teff, wT.mass_iso],
        hovertemplate="BP−RP = %{x:.2f}<br>G = %{y:.2f}<br>Teff = %{customdata[0]:.0f} K<br>"
                      "masa = %{customdata[1]:.2f} M☉<extra></extra>"))
    for trk, col, dash, lab, w in [(d["iso_lo"], C_AQUA, "dash", d["iso_labels"][0], 2),
                                   (d["iso_hi"], C_VIOLET, "dash", d["iso_labels"][2], 2),
                                   (d["iso_best"], INK, "solid", d["iso_labels"][1], 3)]:
        fig.add_trace(go.Scatter(x=trk.color, y=trk.G, mode="lines", line=dict(color=col, width=w, dash=dash),
                                 name=lab, hoverinfo="skip"))
    b = mem.loc[mem.g_mag.idxmin()]
    fig.add_annotation(x=b.bp_rp, y=b.g_mag, text="<b>BM Sco</b><br>gigante K", ax=60, ay=60, arrowcolor=INK3,
                       font=dict(size=11, color=INK2), bgcolor="rgba(255,255,255,0.85)")
    fig.add_annotation(x=3.25, y=17.2, text="pre-secuencia<br>principal", ax=55, ay=-45, arrowcolor=INK3,
                       font=dict(size=11, color=INK2), bgcolor="rgba(255,255,255,0.85)")
    fig.add_annotation(x=1.3, y=13.6, text="secuencia de<br>binarias", ax=-70, ay=-30, arrowcolor=INK3,
                       font=dict(size=11, color=INK2), bgcolor="rgba(255,255,255,0.85)")
    fig.update_xaxes(range=[-0.4, 4], title_text="G<sub>BP</sub> − G<sub>RP</sub> [mag]")
    fig.update_yaxes(range=[20.6, 4], title_text="G [mag]")
    fig.update_layout(legend=dict(orientation="v", x=0.01, y=0.01, xanchor="left", yanchor="bottom"))
    return _layout(fig, f"Diagrama color-magnitud con isócronas PARSEC: {d['AGE']:.0f} Myr, E(B−V) = {d['EBV']:.2f}",
                   720, legend_top=False)


def fig_age_fit(d):
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.12,
                        subplot_titles=(f"Mapa de χ² ([M/H] = {d['MH']:+.1f})", "Degeneración edad–metalicidad",
                                        "Diagrama H-R físico (Gaia GSP-Phot + FLAME)"))
    sub = d["chi2_map"]
    fig.add_trace(go.Heatmap(x=sub.columns, y=sub.index, z=np.log10(sub.values), colorscale=SEQ, reversescale=True,
                             colorbar=dict(title=dict(text="log χ²", side="right"), thickness=10, len=0.8, x=0.265, xanchor="left",
                                           outlinewidth=0),
                             hovertemplate="log t = %{x:.2f}<br>E(B−V) = %{y:.2f}<br>log χ² = %{z:.2f}<extra></extra>"),
                  1, 1)
    bt = d["boot"]
    fig.add_trace(go.Scatter(x=bt[:, 0], y=bt[:, 1], mode="markers", name="Bootstrap",
                             marker=dict(color=C_ISO, size=7, line=dict(color="white", width=1))), 1, 1)
    fig.add_trace(go.Scatter(x=[d["AGE_LOG"]], y=[d["EBV"]], mode="markers", name="Mejor ajuste",
                             marker=dict(symbol="star", color=C_RED, size=18, line=dict(color="white", width=1.5))), 1, 1)
    fig.update_xaxes(title_text="log₁₀(t / año)", row=1, col=1)
    fig.update_yaxes(title_text="E(B−V) [mag]", row=1, col=1)
    # degeneración
    t = d["mh_table"]
    age = 10 ** t.logAge / 1e6
    for lab, val, col in [("Cantat-Gaudin+2020", d["LIT"].loc["Edad [Myr]"].iloc[0], C_AQUA),
                          ("Hunt & Reffert 2023", d["LIT"].loc["Edad [Myr]"].iloc[1], C_VIOLET)]:
        fig.add_hline(y=val, line=dict(color=col, dash="dot", width=2), row=1, col=2)
        fig.add_annotation(x=0.02, xref="x2 domain", y=val, text=lab, showarrow=False, xanchor="left", yanchor="bottom",
                           font=dict(size=10, color=INK2), row=1, col=2)
    fig.add_trace(go.Scatter(x=t.MH, y=age, mode="lines+markers", line=dict(color=C_MEM, width=2.5),
                             marker=dict(size=11, line=dict(color="white", width=1.5)), name="Mejor edad por [M/H]",
                             customdata=t.EBV, showlegend=False,
                             hovertemplate="[M/H] = %{x:+.1f}<br>edad = %{y:.0f} Myr<br>E(B−V) = %{customdata:.2f}"
                                           "<extra></extra>"), 1, 2)
    fig.update_xaxes(title_text="[M/H] [dex]", row=1, col=2)
    fig.update_yaxes(title_text="Edad de mejor ajuste [Myr]", row=1, col=2, rangemode="tozero")
    # H-R físico
    hrd, ib = d["hrd"], d["iso_hr"]
    fig.add_trace(go.Scatter(x=np.log10(hrd.teff), y=np.log10(hrd.lum_flame), mode="markers", showlegend=False,
                             marker=_teff_marker(hrd.teff, 7),
                             hovertemplate="log Teff = %{x:.3f}<br>log L = %{y:.2f}<extra></extra>"), 1, 3)
    fig.add_trace(go.Scatter(x=ib.logTe, y=ib.logL, mode="lines", line=dict(color=INK, width=2.5),
                             name=f"PARSEC {d['AGE']:.0f} Myr", showlegend=False, hoverinfo="skip"), 1, 3)
    fig.update_xaxes(autorange="reversed", title_text="log₁₀(T<sub>eff</sub> / K)", row=1, col=3)
    fig.update_yaxes(title_text="log₁₀(L / L☉)", row=1, col=3)
    return _layout(fig, "Edad: ajuste de isócronas, su incertidumbre y una verificación independiente", 460)


def fig_masses(d):
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                        subplot_titles=("Función de luminosidad", "Función de masa", "Masas: PARSEC vs. Gaia FLAME"))
    cM, NL, comp = d["LF_c"], d["LF_N"], d["MG_COMP"]
    fig.add_trace(go.Bar(x=cM, y=NL, width=0.45, marker=dict(color=np.where(cM < comp, C_MEM, C_FIELD), line=dict(width=0)),
                         name="Miembros", showlegend=False,
                         hovertemplate="M<sub>G,0</sub> = %{x:.2f}<br>N = %{y}<extra></extra>"), 1, 1)
    sel = d["LF_sel"]
    fig.add_trace(go.Scatter(x=cM[sel], y=10 ** (d["LF_a"] + d["LF_b"] * cM[sel]), mode="lines", showlegend=False,
                             line=dict(color=C_ISO, width=2.5), hoverinfo="skip"), 1, 1)
    fig.add_vline(x=comp, line=dict(color=INK3, dash="dash", width=1.5), row=1, col=1)
    fig.add_annotation(x=comp, y=0.98, yref="y domain", text="límite de<br>completitud", showarrow=False, xanchor="left",
                       xshift=4, yanchor="top", font=dict(size=10, color=INK2), row=1, col=1)
    fig.update_yaxes(type="log", dtick=1, title_text="N por 0.5 mag", row=1, col=1)
    fig.update_xaxes(title_text="M<sub>G,0</sub> [mag]", row=1, col=1)
    # FM
    m, mlo, mmax = d["m_all"], d["mlo"], d["M_MAX"]
    mb = np.logspace(np.log10(0.1), np.log10(mmax * 1.05), 18)
    N, _ = np.histogram(m, mb)
    c, dm = np.sqrt(mb[1:] * mb[:-1]), np.diff(mb)
    ok = N > 0
    for msk, lab, mk in [(ok & (c >= mlo), "Completo", dict(color=C_MEM, size=10, line=dict(color="white", width=1.5))),
                         (ok & (c < mlo), "Incompleto", dict(color="white", size=9, line=dict(color=C_FIELD, width=2)))]:
        fig.add_trace(go.Scatter(x=c[msk], y=(N / dm)[msk], error_y=dict(array=(np.sqrt(N) / dm)[msk], thickness=1.5,
                                                                          width=0, color=mk["line"]["color"] if lab == "Incompleto" else C_MEM),
                                 mode="markers", marker=mk, name=lab,
                                 hovertemplate="m = %{x:.2f} M☉<br>dN/dm = %{y:.1f}<extra></extra>"), 1, 2)
    xm = np.logspace(np.log10(mlo), np.log10(mmax), 100)
    fig.add_trace(go.Scatter(x=xm, y=d["kroupa_norm"] * d["kroupa"](xm), mode="lines", line=dict(color=C_ISO, width=2.5),
                             name="Kroupa (2001)", hoverinfo="skip"), 1, 2)
    for lo, hi, al, col in [(1.0, mmax, d["alpha_hi"], C_RED), (mlo, 1.0, d["alpha_lo"], C_AQUA)]:
        x2 = np.logspace(np.log10(lo), np.log10(hi), 50)
        c2 = np.sum((m >= lo) & (m <= hi)) / np.trapezoid(x2 ** -al, x2)
        fig.add_trace(go.Scatter(x=x2, y=c2 * x2 ** -al, mode="lines", line=dict(color=col, width=2, dash="dash"),
                                 name=f"α = {al:.2f} [{lo:.2f}–{hi:.1f} M☉]", hoverinfo="skip"), 1, 2)
    fig.update_xaxes(type="log", tickvals=[0.2, 0.5, 1, 2, 5], title_text="Masa m [M☉]", row=1, col=2)
    fig.update_yaxes(type="log", dtick=1, title_text="dN/dm [M☉⁻¹]", row=1, col=2)
    # PARSEC vs FLAME
    fl = d["mem"][d["mem"].mass_flame.notna()]
    lim = [0.5, max(8, fl.mass_iso.max() * 1.1)]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=INK3, dash="dash", width=1.5), name="1:1",
                             showlegend=False, hoverinfo="skip"), 1, 3)
    fig.add_trace(go.Scatter(x=fl.mass_iso, y=fl.mass_flame, mode="markers", showlegend=False,
                             marker=dict(color=C_MEM, size=7, opacity=0.75, line=dict(color="white", width=0.6)),
                             hovertemplate="PARSEC = %{x:.2f} M☉<br>FLAME = %{y:.2f} M☉<extra></extra>"), 1, 3)
    fig.update_xaxes(type="log", range=np.log10(lim), tickvals=[0.5, 1, 2, 5], title_text="Masa PARSEC [M☉]", row=1, col=3)
    fig.update_yaxes(type="log", range=np.log10(lim), tickvals=[0.5, 1, 2, 5], title_text="Masa FLAME [M☉]", row=1, col=3)
    fig.update_layout(legend=dict(x=0.355, y=0.03, xanchor="left", yanchor="bottom", orientation="v"))
    return _layout(fig, "Población estelar: brillos, masas y la función inicial de masa", 460, legend_top=False)


def fig_structure(d):
    k = d["king"]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.12,
                        subplot_titles=("Perfil de densidad y modelo de King", "Mapa de densidad de los miembros",
                                        "Segregación de masas"))
    fig.add_trace(go.Scatter(x=k["R"], y=k["sig"], error_y=dict(array=k["err"], thickness=1.5, width=0, color=C_MEM),
                             mode="markers", marker=dict(color=C_MEM, size=9, line=dict(color="white", width=1.5)),
                             name="Miembros (anillos)", showlegend=False,
                             hovertemplate="R = %{x:.2f} pc<br>Σ = %{y:.0f} deg⁻²<extra></extra>"), 1, 1)
    rr = np.logspace(-2, np.log10(1.25), 200)
    fig.add_trace(go.Scatter(x=rr * k["deg2pc"], y=mt.king_profile(rr, *k["popt"]), mode="lines", showlegend=False,
                             line=dict(color=C_ISO, width=2.5), hoverinfo="skip"), 1, 1)
    for val, lab in [(d["RC"], "r<sub>c</sub>"), (d["R50"], "R<sub>50</sub>"), (d["RT"], "r<sub>t</sub>")]:
        fig.add_vline(x=val, line=dict(color=INK3, dash="dash", width=1.2), row=1, col=1)
        fig.add_annotation(x=np.log10(val), y=0.98, yref="y domain", text=lab, showarrow=False, xanchor="left", xshift=3,
                           font=dict(color=INK2, size=12), row=1, col=1)
    fig.update_xaxes(type="log", tickvals=[0.1, 0.3, 1, 3, 10], title_text="Radio proyectado R [pc]", row=1, col=1)
    fig.update_yaxes(type="log", dtick=1, title_text="Σ [estrellas deg⁻²]", row=1, col=1)
    # mapa de densidad (KDE)
    mem = d["mem"]
    kde = stats.gaussian_kde(np.vstack([mem.x_pc, mem.y_pc]), bw_method=0.18)
    g = np.linspace(-15, 15, 150)
    gx, gy = np.meshgrid(g, g)
    dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape) * len(mem)
    dens = np.where(dens < 0.5, np.nan, dens)           # sin estrellas: se ve el fondo del panel
    fig.add_trace(go.Contour(x=g, y=g, z=dens, colorscale=SEQ, ncontours=12, line=dict(width=0),
                             colorbar=dict(title=dict(text="estrellas pc⁻²", side="right"), thickness=10, len=0.8,
                                           x=0.64, xanchor="left", outlinewidth=0),
                             hovertemplate="x = %{x:.1f} pc<br>y = %{y:.1f} pc<br>densidad = %{z:.1f}<extra></extra>"),
                  1, 2)
    fig.add_trace(go.Scattergl(x=mem.x_pc, y=mem.y_pc, mode="markers", marker=dict(color=INK, size=2.5, opacity=0.35),
                               hoverinfo="skip", showlegend=False), 1, 2)
    for rad, dash, lab in [(d["RC"], "dash", "r<sub>c</sub>"), (d["R50"], "dashdot", "R<sub>50</sub>"),
                           (d["RT"], "solid", "r<sub>t</sub>")]:
        cx, cy = _circle(rad)
        fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", line=dict(color=C_ISO, width=2, dash=dash), showlegend=False,
                                 hoverinfo="skip"), 1, 2)
        sy = -1 if lab.startswith("r<sub>c") else 1          # r_c abajo para no pisar R50
        fig.add_annotation(x=-rad * 0.71, y=sy * rad * 0.71, text=lab, showarrow=False, bgcolor="rgba(255,255,255,0.85)",
                           font=dict(size=11, color=INK), row=1, col=2)
    fig.update_xaxes(range=[15.5, -15.5], title_text="x (este) [pc]", row=1, col=2)
    fig.update_yaxes(range=[-15.5, 15.5], title_text="y (norte) [pc]", scaleanchor="x2", row=1, col=2)
    # segregación
    for lab, R, col in d["seg_groups"]:
        r = np.sort(R)
        fig.add_trace(go.Scatter(x=r, y=np.arange(1, len(r) + 1) / len(r), mode="lines", line=dict(color=col, width=2.5,
                                 shape="hv"), name=f"{lab} (mediana {np.median(r):.2f} pc)",
                                 hovertemplate="R = %{x:.2f} pc<br>fracción = %{y:.2f}<extra></extra>"), 1, 3)
    fig.add_annotation(x=0.98, y=0.06, xref="x3 domain", yref="y3 domain", xanchor="right",
                       text=f"Prueba KS alta vs. baja masa: p = {d['KS_p']:.0e}", showarrow=False,
                       font=dict(size=11, color=INK2), bgcolor="rgba(255,255,255,0.85)")
    fig.update_xaxes(range=[0, 12], title_text="Radio proyectado R [pc]", row=1, col=3)
    fig.update_yaxes(range=[0, 1.02], title_text="Fracción acumulada", row=1, col=3)
    fig.update_layout(legend=dict(x=0.99, y=0.35, xanchor="right", yanchor="top", orientation="v"))
    return _layout(fig, "Estructura: un núcleo denso, un borde fijado por la marea y estrellas masivas en el centro",
                   470, legend_top=False)


def _arrow_traces(x, y, vx, vy, color_val, scale, bins, colors, legend=False):
    """Diagrama vectorial en Plotly: segmentos con punta de flecha, agrupados por intervalos de color."""
    out = []
    idx = np.digitize(color_val, bins[1:-1])
    for k, col in enumerate(colors):
        s = idx == k
        if not s.any():
            continue
        X = np.c_[x[s], x[s] + vx[s] * scale, np.full(s.sum(), np.nan)].ravel()
        Y = np.c_[y[s], y[s] + vy[s] * scale, np.full(s.sum(), np.nan)].ravel()
        sz = np.tile([0, 7, 0], s.sum())
        out.append(go.Scatter(x=X, y=Y, mode="lines+markers", line=dict(color=col, width=1.6),
                              marker=dict(symbol="arrow", size=sz, angleref="previous", color=col),
                              name=f"{bins[k]:+.1f} a {bins[k + 1]:+.1f} km/s", showlegend=legend, hoverinfo="skip"))
    return out


def fig_kinematics(d):
    gd = d["good"]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                        subplot_titles=("Movimientos internos (perspectiva corregida)", "¿Expansión o rotación?",
                                        "Distribución de velocidades internas"))
    bins = np.array([-np.inf, -0.9, -0.3, 0.3, 0.9, np.inf])
    cols = ["#1757ac", "#6aabf1", "#b9c2cf", "#f08a8b", "#c93334"]
    for tr in _arrow_traces(gd.x_pc.values, gd.y_pc.values, gd.vx.values, gd.vy.values, gd.vR.values, 1.6, bins, cols):
        fig.add_trace(tr, 1, 1)
    fig.add_trace(go.Scatter(x=[10.5, 10.5 - 1.6], y=[10.8, 10.8], mode="lines+markers+text", showlegend=False,
                             line=dict(color=INK, width=1.6), marker=dict(symbol="arrow", size=[0, 7], angleref="previous",
                                                                          color=INK),
                             text=["", "  1 km/s"], textposition="middle right", textfont=dict(size=11, color=INK2),
                             hoverinfo="skip"), 1, 1)
    fig.add_annotation(x=0.02, y=0.02, xref="x domain", yref="y domain", xanchor="left", yanchor="bottom",
                       text="azul: hacia adentro · rojo: hacia afuera", showarrow=False, font=dict(size=11, color=INK2),
                       bgcolor="rgba(255,255,255,0.85)")
    fig.update_xaxes(range=[11.5, -11.5], title_text="x (este) [pc]", row=1, col=1)
    fig.update_yaxes(range=[-11.5, 11.5], title_text="y (norte) [pc]", scaleanchor="x", row=1, col=1)
    # perfiles v_R y v_T
    Rb = np.array([0, 1, 2, 3, 4.5, 6, 8, 11])
    idx = np.digitize(gd.R_pc, Rb)
    rc_ = 0.5 * (Rb[1:] + Rb[:-1])
    for col_, lab, color, sh in [("vR", "v<sub>R</sub> (+ = expansión)", C_ISO, -0.12), ("vT", "v<sub>T</sub> (rotación)", C_AQUA, 0.12)]:
        med = [gd[col_][idx == i].median() for i in range(1, len(Rb))]
        err = [1.2533 * gd[col_][idx == i].std() / np.sqrt(max((idx == i).sum(), 1)) for i in range(1, len(Rb))]
        fig.add_trace(go.Scatter(x=rc_ + sh, y=med, error_y=dict(array=err, thickness=1.5, width=0, color=color),
                                 mode="markers", marker=dict(color=color, size=10, line=dict(color="white", width=1.5)),
                                 name=lab, hovertemplate="R = %{x:.1f} pc<br>mediana = %{y:+.2f} km/s<extra></extra>"), 1, 2)
    rr = np.linspace(0, 11, 10)
    fig.add_trace(go.Scatter(x=rr, y=d["kap"] * rr + d["kap_b0"], mode="lines", line=dict(color=C_ISO, width=2),
                             name=f"κ = {d['kap']*1000:.0f} ± {d['kap_e']*1000:.0f} m s⁻¹ pc⁻¹", hoverinfo="skip"), 1, 2)
    fig.add_hline(y=0, line=dict(color=INK3, width=1), row=1, col=2)
    fig.update_xaxes(title_text="Radio proyectado R [pc]", row=1, col=2)
    fig.update_yaxes(range=[-1, 1], title_text="Velocidad [km/s]", row=1, col=2)
    # distribución de velocidades
    vv = np.concatenate([gd.vx, gd.vy])
    e = np.arange(-4, 4.01, 0.2)
    h, _ = np.histogram(vv, e, density=True)
    fig.add_trace(go.Bar(x=0.5 * (e[1:] + e[:-1]), y=h, width=0.18, marker=dict(color=C_MEM, line=dict(width=0)),
                         name="Δv<sub>α*</sub> y Δv<sub>δ</sub>", showlegend=False,
                         hovertemplate="v = %{x:.1f} km/s<br>densidad = %{y:.2f}<extra></extra>"), 1, 3)
    xg = np.linspace(-4, 4, 300)
    eps = np.median(gd.sig_v)
    for s, col, dash, lab in [(d["SIG1D"], C_ISO, "solid", f"σ medida = {d['SIG1D']:.2f} km/s"),
                              (d["SIG_VIR"], C_AQUA, "dash", f"σ virial = {d['SIG_VIR']:.2f} km/s")]:
        fig.add_trace(go.Scatter(x=xg, y=stats.norm.pdf(xg, 0, np.hypot(s, eps)), mode="lines",
                                 line=dict(color=col, width=2.5, dash=dash), name=lab, hoverinfo="skip"), 1, 3)
    fig.update_xaxes(range=[-3, 3], title_text="Velocidad relativa [km/s]", row=1, col=3)
    fig.update_yaxes(title_text="Densidad de probabilidad", row=1, col=3)
    return _layout(fig, "Cinemática interna: movimiento aleatorio, sin expansión ni rotación", 480)


def fig_dynamics(d):
    """Balance dinámico (observado vs. modelo) y escalas de tiempo en eje logarítmico."""
    fig = make_subplots(rows=1, cols=4, horizontal_spacing=0.07, column_widths=[0.18, 0.18, 0.18, 0.46],
                        subplot_titles=("Dispersión σ<sub>1D</sub> [km/s]", "Masa [M☉]", "Tamaño del borde [pc]",
                                        "Relojes del cúmulo [Myr]"))
    pairs = [(["Gaia", "virial"], [d["SIG1D"], d["SIG_VIR"]], [d["SIG1D_E"], 0], [C_ISO, C_AQUA]),
             (["estelar", "dinámica"], [d["M_TOT"], d["M_DYN"]], [d["M_TOT_E"], 0], [C_MEM, C_ISO]),
             (["King r<sub>t</sub>", "Jacobi r<sub>J</sub>"], [d["RT"], d["R_J"]], [d["RT_E"], 0], [C_MEM, C_VIOLET])]
    for j, (x, y, e, c) in enumerate(pairs, start=1):
        fig.add_trace(go.Bar(x=x, y=y, error_y=dict(array=e, thickness=1.5, width=6, color=INK3), marker=dict(color=c),
                             text=[f"{v:.2f}" if v < 10 else f"{v:.0f}" if v > 100 else f"{v:.1f}" for v in y],
                             textposition="inside", insidetextanchor="start", textfont=dict(color="white", size=13),
                             showlegend=False, hovertemplate="%{x}: %{y:.3g}<extra></extra>", width=0.6), 1, j)
        fig.update_yaxes(range=[0, max(y) * 1.15], row=1, col=j, showticklabels=False)
    # escalas de tiempo
    ts = [("t<sub>cruce</sub>", d["T_CR_VIR"]), ("t<sub>seg</sub> (masivas)", d["T_SEG"]),
          ("oscilación vertical", d["P_Z"]), ("t<sub>relajación</sub>", d["T_RH"]), ("vuelta a la Galaxia", d["P_ORB"])]
    ys = [1, 2, 1, 2.1, 3]
    fig.add_vrect(x0=d["AGE_RANGE"][0], x1=d["AGE_RANGE"][1], fillcolor=C_ISO, opacity=0.12,
                  line_width=0, row=1, col=4)
    fig.add_vline(x=d["AGE"], line=dict(color=C_ISO, width=2.5), row=1, col=4)
    fig.add_annotation(x=np.log10(d["AGE"]), y=3.75, text=f"<b>edad ≈ {d['AGE']:.0f} Myr</b>", showarrow=False,
                       xanchor="right", xshift=-4, font=dict(color=C_ISO, size=12), row=1, col=4)
    fig.add_trace(go.Scatter(x=[v for _, v in ts], y=ys, mode="markers+text", text=[f"{n}<br>{v:.0f} Myr" for n, v in ts],
                             textposition="top center", textfont=dict(size=11, color=INK2), showlegend=False,
                             marker=dict(size=13, color=C_MEM, line=dict(color="white", width=2)),
                             hovertemplate="%{x:.1f} Myr<extra></extra>"), 1, 4)
    fig.update_xaxes(type="log", range=[0, np.log10(400)], tickvals=[1, 3, 10, 30, 100, 300], title_text="tiempo [Myr]",
                     row=1, col=4)
    fig.update_yaxes(range=[0.5, 4.0], showticklabels=False, showgrid=False, row=1, col=4)
    return _layout(fig, "Balance dinámico: lo que mide Gaia frente a lo que predice el equilibrio", 400, legend_top=False)


def fig_galaxy(d):
    """Mapa 2D del disco galáctico visto desde el polo norte: brazos espirales, Sol, M6 y su órbita."""
    arms = spiral_arms()
    arm_cols = ["#c2c9d6", "#8fa3c0", "#e8a87c", "#6aabf1", "#b9a6ef", "#c2c9d6"]
    t, wc, ws = d["t_orb"], d["w_cl"], d["w_sun"]
    ib = d["i_birth"]
    sun, m6 = ws[0], wc[0]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.07, column_widths=[0.5, 0.5],
                        subplot_titles=("La Vía Láctea vista desde arriba", "Acercamiento al vecindario solar (±2.5 kpc)"))
    for j in (1, 2):
        for (name, (x, y)), col in zip(arms.items(), arm_cols):
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=col, width=9 if j == 1 else 22),
                                     opacity=0.55, name=name, legendgroup=name, showlegend=(j == 1),
                                     hovertemplate=f"Brazo {name}<extra></extra>"), 1, j)
        if j == 1:
            for Rc in (4, 8, 12):
                cx, cy = _circle(Rc)
                fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", line=dict(color="white", width=1.2),
                                         showlegend=False, hoverinfo="skip"), 1, 1)
            fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text", text=["Centro galáctico"], textposition="bottom center",
                                     textfont=dict(size=11, color=INK2), marker=dict(symbol="star", size=16, color=INK),
                                     showlegend=False, hoverinfo="skip"), 1, 1)
        else:
            fig.add_trace(go.Scatter(x=[sun[0], 0.0], y=[sun[1], 0.0], mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=INK3, width=1, dash="dot")), 1, 2)
            fig.add_annotation(x=sun[0] + 2.0, y=sun[1] + 0.15, text="hacia el centro galáctico →", showarrow=False,
                               font=dict(size=11, color=INK3), row=1, col=2)
        # órbita reciente de M6 (desde su nacimiento) y del Sol
        fig.add_trace(go.Scatter(x=wc[:ib + 1, 0], y=wc[:ib + 1, 1], mode="lines", line=dict(color=C_MEM, width=2.5),
                                 name=f"Recorrido de M6 en sus {d['AGE']:.0f} Myr", legendgroup="trk", showlegend=(j == 1),
                                 hoverinfo="skip"), 1, j)
        fig.add_trace(go.Scatter(x=ws[:ib + 1, 0], y=ws[:ib + 1, 1], mode="lines", line=dict(color=C_ISO, width=2, dash="dot"),
                                 name="Recorrido del Sol en ese tiempo", legendgroup="trks", showlegend=(j == 1),
                                 hoverinfo="skip"), 1, j)
        fig.add_trace(go.Scatter(x=[wc[ib, 0]], y=[wc[ib, 1]], mode="markers", name="Lugar de nacimiento de M6",
                                 legendgroup="birth", showlegend=(j == 1),
                                 marker=dict(symbol="circle-open", size=12, color=C_MEM, line=dict(width=2.5)),
                                 hovertemplate=f"M6 hace {d['AGE']:.0f} Myr<extra></extra>"), 1, j)
        fig.add_trace(go.Scatter(x=[sun[0]], y=[sun[1]], mode="markers+text", text=["Sol"], textposition="bottom left",
                                 textfont=dict(color=C_ISO, size=13), legendgroup="sun", showlegend=False,
                                 marker=dict(size=13, color=C_ISO, line=dict(color="white", width=2)),
                                 hovertemplate="Sol: R = 8.12 kpc<extra></extra>"), 1, j)
        fig.add_trace(go.Scatter(x=[m6[0]], y=[m6[1]], mode="markers+text", text=["M6"], textposition="top right",
                                 textfont=dict(color=C_MEM, size=13), legendgroup="m6", showlegend=False,
                                 marker=dict(size=13, color=C_MEM, line=dict(color="white", width=2)),
                                 hovertemplate=f"M6: R = {d['Rg']:.2f} kpc, a {d['D']:.0f} pc del Sol<extra></extra>"), 1, j)
    fig.update_xaxes(range=[-15, 15], title_text="X [kpc]", row=1, col=1)
    fig.update_yaxes(range=[-15, 15], title_text="Y [kpc] (sentido de la rotación)", scaleanchor="x", row=1, col=1)
    fig.update_xaxes(range=[sun[0] - 2.5, sun[0] + 2.5], title_text="X [kpc]", row=1, col=2)
    fig.update_yaxes(range=[sun[1] - 2.5, sun[1] + 2.5], title_text="Y [kpc]", scaleanchor="x2", row=1, col=2)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.13, xanchor="left", x=0))
    return _layout(fig, "M6 en el disco de la Vía Láctea", 640, legend_top=False)


def _anim_controls(frames_names, duration):
    return dict(
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=-0.2, xanchor="left", direction="left",
                          bgcolor="white", bordercolor=LINE, font=dict(color=INK),
                          buttons=[dict(label="▶ Reproducir", method="animate",
                                        args=[None, dict(frame=dict(duration=duration, redraw=False),
                                                         fromcurrent=True, transition=dict(duration=0))]),
                                   dict(label="❚❚ Pausa", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, y=-0.13, x=0.2, len=0.8, currentvalue=dict(prefix="t = ", font=dict(color=INK2)),
                      bordercolor=LINE, tickcolor=LINE, font=dict(color=INK3, size=10),
                      steps=[dict(label=n, method="animate",
                                  args=[[n], dict(mode="immediate", frame=dict(duration=0, redraw=False))])
                             for n in frames_names])])


def fig_ballistic(b):
    T, X0, Y0, VX, VY = b["T"], b["X0"], b["Y0"], b["VX"], b["VY"]
    base = go.Scatter(x=X0, y=Y0, mode="markers",
                      marker=dict(color=b["vR"], colorscale=DIV, cmin=-1.5, cmax=1.5, size=7,
                                  line=dict(color="white", width=0.4),
                                  colorbar=dict(title=dict(text="v<sub>R</sub> [km/s]", side="right"), thickness=12,
                                                outlinewidth=0)),
                      hoverinfo="skip", name="Miembros")
    cx, cy = _circle(b["RT"])
    circ = go.Scatter(x=cx, y=cy, mode="lines", line=dict(color=C_ISO, dash="dash", width=2), name="r_t (King)",
                      hoverinfo="skip")
    names = [f"{t:.1f} Myr" for t in T]
    frames = [go.Frame(name=n, data=[go.Scatter(x=np.round(X0 + VX * t, 2), y=np.round(Y0 + VY * t, 2))], traces=[0])
              for n, t in zip(names, T)]
    fig = go.Figure(data=[base, circ], frames=frames)
    fig.update_xaxes(range=[25, -25], title_text="x (este) [pc]")
    fig.update_yaxes(range=[-25, 25], title_text="y (norte) [pc]", scaleanchor="x")
    fig.update_layout(**_anim_controls(names, 120))
    fig.update_layout(margin=dict(b=130))
    _layout(fig, "Animación 1 — Movimiento de los miembros si no hubiera gravedad", 620)
    return fig.update_xaxes(constrain="range")


def fig_orbit(o):
    t, wc, ws = o["t"], o["w_cl"], o["w_sun"]
    idx = np.linspace(len(t) - 1, 0, 80).astype(int)
    data = [go.Scatter(x=wc[:, 0], y=wc[:, 1], mode="lines", line=dict(color=C_MEM, width=1.5), opacity=0.35,
                       name="Órbita de M6 (−250 Myr → hoy)", hoverinfo="skip"),
            go.Scatter(x=[wc[idx[0], 0]], y=[wc[idx[0], 1]], mode="markers", name="M6",
                       marker=dict(color=C_MEM, size=14, line=dict(color="white", width=2))),
            go.Scatter(x=[ws[idx[0], 0]], y=[ws[idx[0], 1]], mode="markers", name="Sol",
                       marker=dict(color=C_ISO, size=14, line=dict(color="white", width=2))),
            go.Scatter(x=[0], y=[0], mode="markers", marker=dict(symbol="star", size=16, color=INK), name="Centro galáctico")]
    for name, (x, y) in spiral_arms().items():
        data.append(go.Scatter(x=x, y=y, mode="lines", line=dict(color="#c2c9d6", width=6), opacity=0.5,
                               showlegend=False, hoverinfo="skip"))
    names = [f"{t[i]:.0f} Myr" for i in idx]
    frames = [go.Frame(name=n, data=[go.Scatter(x=[wc[i, 0]], y=[wc[i, 1]]), go.Scatter(x=[ws[i, 0]], y=[ws[i, 1]])],
                       traces=[1, 2]) for n, i in zip(names, idx)]
    fig = go.Figure(data=data, frames=frames)
    fig.update_xaxes(range=[-10, 10], title_text="X [kpc]")
    fig.update_yaxes(range=[-10, 10], title_text="Y [kpc]", scaleanchor="x")
    fig.update_layout(**_anim_controls(names, 100))
    fig.update_layout(margin=dict(b=130))
    _layout(fig, f"Animación 2 — Órbita galáctica de M6 y del Sol (M6 nació hace ≈{o['age']:.0f} Myr)", 660, legend_top=False)
    fig.update_layout(legend=dict(orientation="v", x=0.01, y=0.99, xanchor="left", yanchor="top"))
    return fig.update_xaxes(constrain="range")


def fig_nbody(nb, R_J, m_part):
    names_sim = list(nb)
    ts = nb[names_sim[0]][0]
    fig = make_subplots(rows=1, cols=2, subplot_titles=names_sim, horizontal_spacing=0.08)
    size = np.clip(m_part * 2.5, 3, 12)
    for j, (name, col) in enumerate(zip(names_sim, [C_MEM, C_RED])):
        P = nb[name][1]
        fig.add_trace(go.Scattergl(x=P[0, :, 1], y=P[0, :, 0], mode="markers",
                                   marker=dict(color=col, size=size, opacity=0.65, line=dict(color="white", width=0.3)),
                                   name=name, hoverinfo="skip"), 1, j + 1)
    cx, cy = _circle(R_J)
    for j in range(2):
        fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", line=dict(color=INK3, dash="dash", width=1.5),
                                 name="Radio de Jacobi", showlegend=(j == 0), hoverinfo="skip"), 1, j + 1)
    names = [f"{t:.0f} Myr" for t in ts]
    fig.frames = [go.Frame(name=n, data=[go.Scattergl(x=np.round(nb[s][1][i, :, 1], 2), y=np.round(nb[s][1][i, :, 0], 2))
                                         for s in names_sim], traces=[0, 1])
                  for i, n in enumerate(names)]
    for j in range(2):
        fig.update_xaxes(range=[-60, 60], title_text="y [pc] (sentido de la rotación galáctica)", row=1, col=j + 1)
        fig.update_yaxes(range=[-60, 60], title_text="x [pc] (hacia el anticentro)", row=1, col=j + 1)
    fig.update_layout(**_anim_controls(names, 90))
    fig.update_layout(margin=dict(b=130))
    return _layout(fig, "Animación 3 — Simulación de N cuerpos en el campo de marea galáctico", 620)


def fig_nbody_diag(d):
    fig = make_subplots(rows=1, cols=4, horizontal_spacing=0.07,
                        subplot_titles=("Masa ligada (r < r<sub>J</sub>)", "Radio de media masa [pc]",
                                        "σ<sub>1D</sub> en el plano del cielo [km/s]", "Error de energía |ΔE<sub>J</sub>/E<sub>J</sub>|"))
    for (name, (ts, E)), col in zip(d["nb_energy"].items(), [C_MEM, C_RED]):
        dg = d["diag"][name]
        for j, y in enumerate([dg[:, 0], dg[:, 1], dg[:, 2]], start=1):
            fig.add_trace(go.Scatter(x=ts, y=y, mode="lines", line=dict(color=col, width=2.5), name=name,
                                     legendgroup=name, showlegend=(j == 1),
                                     hovertemplate="t = %{x:.0f} Myr<br>%{y:.3g}<extra></extra>"), 1, j)
        fig.add_trace(go.Scatter(x=ts[1:], y=np.abs((E[1:] - E[0]) / E[0]), mode="lines", line=dict(color=col, width=1.5),
                                 legendgroup=name, showlegend=False,
                                 hovertemplate="t = %{x:.0f} Myr<br>%{y:.1e}<extra></extra>"), 1, 4)
    for j, val, lab in [(2, d["R_H3D"], "observado"), (3, d["SIG1D"], "Gaia")]:
        fig.add_hline(y=val, line=dict(color=INK3, dash="dash", width=1.3), row=1, col=j)
        fig.add_annotation(x=0.98, xref=f"x{j} domain", y=val, text=lab, showarrow=False, xanchor="right", yanchor="bottom",
                           font=dict(size=10, color=INK2), row=1, col=j)
    fig.update_yaxes(type="log", dtick=1, exponentformat="power", row=1, col=4)
    fig.update_yaxes(range=[0, 1.02], row=1, col=1)
    for j in range(1, 5):
        fig.update_xaxes(title_text="t [Myr]", row=1, col=j)
    return _layout(fig, "Evolución simulada: ¿qué escenario se parece al M6 de hoy?", 400)


# =========================================================================== ficha ilustrada (SVG)
def _svg(w, h, body):
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
            f'style="font-family:Lato,Inter,sans-serif;display:block">{body}</svg>')


def _t(x, y, s, size=11, color=INK2, anchor="middle", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>')


def _axis(x0, x1, y, ticks, fmt=lambda v: f"{v:g}", tick_pos=None):
    out = f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="{LINE}" stroke-width="1.5"/>'
    for v, xp in zip(ticks, tick_pos):
        out += f'<line x1="{xp:.1f}" y1="{y}" x2="{xp:.1f}" y2="{y + 4}" stroke="{LINE}" stroke-width="1.5"/>'
        out += _t(xp, y + 16, fmt(v), 10, INK3)
    return out


def _card(icon, title, big, unit, svg, foot):
    return (f'<div class="fcard"><div class="fhead"><span class="ficon">{icon}</span>{title}</div>'
            f'<div class="fbig">{big} <span>{unit}</span></div>{svg}<div class="ffoot">{foot}</div></div>')


def _card_distance(s, lit):
    sc = lambda v: 24 + (v - 0) / 500 * 272
    b = _axis(24, 296, 70, range(0, 501, 100), tick_pos=[sc(v) for v in range(0, 501, 100)])
    b += f'<line x1="{sc(0)}" y1="52" x2="{sc(s["D"])}" y2="52" stroke="{C_MEM}" stroke-width="2.5" stroke-dasharray="5 4"/>'
    b += f'<circle cx="{sc(0)}" cy="52" r="9" fill="{C_ISO}"/>' + _t(sc(0), 33, "Sol", 11, C_ISO)
    rng = np.random.default_rng(4)
    for dx, dy in rng.normal(0, 4, (14, 2)):
        b += f'<circle cx="{sc(s["D"]) + dx:.1f}" cy="{52 + dy:.1f}" r="2.2" fill="{C_MEM}"/>'
    b += _t(sc(s["D"]), 33, "M6", 11, C_MEM, weight="bold")
    for name, v, sym in [("CG20", lit["Cantat-Gaudin+2020"], "▲"), ("HR23", lit["Hunt & Reffert 2023"], "◆")]:
        b += _t(sc(v), 100, sym, 10, C_VIOLET if sym == "◆" else C_AQUA) + _t(sc(v) + (14 if sym == "▲" else -14), 100, name, 9,
                                                                               INK3, "start" if sym == "▲" else "end")
    return _card("◎", "¿A qué distancia está?", f"{s['D']:.0f} ± {s['D_E']:.0f}", "pc", _svg(320, 108, b),
                 f"≈ {s['D'] * 3.2616:,.0f} años luz · ▲ ◆ valores publicados".replace(",", " "))


def _card_age(s, lit):
    sc = lambda v: 20 + v / 100 * 280
    b = _axis(20, 300, 66, range(0, 101, 20), tick_pos=[sc(v) for v in range(0, 101, 20)])
    lo, hi = s["AGE_RANGE"]
    b += f'<rect x="{sc(lo):.1f}" y="40" width="{sc(hi) - sc(lo):.1f}" height="16" rx="8" fill="{C_MEM}" opacity="0.18"/>'
    b += _t((sc(lo) + sc(hi)) / 2, 34, "rango por metalicidad", 10, INK3)
    b += (f'<line x1="{sc(s["AGE"] - s["AGE_E"]):.1f}" y1="48" x2="{sc(s["AGE"] + s["AGE_E"]):.1f}" y2="48" '
          f'stroke="{C_MEM}" stroke-width="2"/><circle cx="{sc(s["AGE"]):.1f}" cy="48" r="7" fill="{C_MEM}" '
          f'stroke="white" stroke-width="2"/>')
    for name, v, col, sym in [("CG20", lit["Cantat-Gaudin+2020"], C_AQUA, "▲"), ("HR23", lit["Hunt & Reffert 2023"], C_VIOLET, "◆")]:
        b += _t(sc(v), 98, sym, 10, col) + _t(sc(v), 110, name, 9, INK3)
    return _card("⧗", "¿Qué edad tiene?", f"≈ {s['AGE']:.0f}", "millones de años", _svg(320, 116, b),
                 "El Sol tiene 4 600 Myr: M6 es ~80 veces más joven")


def _card_size(s):
    cx, cy, k = 72, 66, 56 / max(s["RT"], s["RJ"])
    b = ""
    for r, col, dash, lab, val in [(s["RJ"], C_VIOLET, "2 3", "Jacobi r<tspan baseline-shift='sub' font-size='8'>J</tspan>", s["RJ"]),
                                   (s["RT"], C_ISO, "6 4", "marea r<tspan baseline-shift='sub' font-size='8'>t</tspan>", s["RT"]),
                                   (s["R50"], C_MEM, "", "media población R<tspan baseline-shift='sub' font-size='8'>50</tspan>", s["R50"]),
                                   (s["RC"], "#0e3d7e", "", "núcleo r<tspan baseline-shift='sub' font-size='8'>c</tspan>", s["RC"])]:
        fill = f'fill="{col}" fill-opacity="0.18"' if not dash else 'fill="none"'
        b += (f'<circle cx="{cx}" cy="{cy}" r="{max(r * k, 2.5):.1f}" {fill} stroke="{col}" stroke-width="2" '
              f'stroke-dasharray="{dash}"/>')
    rows = [(C_VIOLET, "Jacobi", s["RJ"]), (C_ISO, "marea (King)", s["RT"]), (C_MEM, "media población", s["R50"]),
            ("#0e3d7e", "núcleo", s["RC"])]
    for i, (col, lab, val) in enumerate(rows):
        y = 30 + i * 22
        b += f'<rect x="150" y="{y - 9}" width="10" height="10" rx="2" fill="{col}"/>' + _t(166, y, lab, 11, INK2, "start")
        b += _t(312, y, f"{val:.1f} pc", 11, INK, "end", "bold")
    return _card("◉", "¿Qué tamaño tiene?", f"r<sub>t</sub> ≈ {s['RT']:.1f}", "pc", _svg(320, 132, b),
                 "A escala. El borde de King coincide con el radio de Jacobi")


def _card_mass(s):
    sc = lambda v: 20 + v / 2000 * 280
    b = _axis(20, 300, 96, range(0, 2001, 500), tick_pos=[sc(v) for v in range(0, 2001, 500)])
    b += (f'<rect x="{sc(0)}" y="22" width="{sc(s["M_OBS"]) - sc(0):.1f}" height="20" rx="4" fill="{C_MEM}"/>'
          f'<rect x="{sc(s["M_OBS"]) + 1:.1f}" y="22" width="{sc(s["M"]) - sc(s["M_OBS"]) - 1:.1f}" height="20" rx="4" '
          f'fill="{C_MEM}" opacity="0.35"/>')
    b += _t(sc(s["M_OBS"] / 2), 36, f"vista {s['M_OBS']:.0f}", 10, "white", weight="bold")
    b += _t((sc(s["M_OBS"]) + sc(s["M"])) / 2, 36, f"+{s['M_UNSEEN']:.0f}", 10, "#0e3d7e", weight="bold")
    b += _t(sc(s["M"]) + 6, 36, f"= {s['M']:.0f}", 11, INK, "start", "bold")
    b += (f'<rect x="{sc(0)}" y="54" width="{sc(s["M_DYN"]) - sc(0):.1f}" height="20" rx="4" fill="none" '
          f'stroke="{C_ISO}" stroke-width="2" stroke-dasharray="5 3"/>')
    b += _t(sc(0) + 6, 68, f"masa dinámica (virial) ≈ {s['M_DYN']:.0f}", 10, C_ISO, "start", "bold")
    return _card("⚖", "¿Cuánta masa tiene?", f"≈ {s['M']:.0f}", "M☉", _svg(320, 116, b),
                 f"≈ {s['N_TOT']:,.0f} estrellas; la parte clara son enanas que Gaia no detecta".replace(",", " "))


def _card_imf(s):
    sc = lambda v: 30 + (v - 1.5) / 2.0 * 270
    b = _axis(30, 300, 92, [1.5, 2, 2.5, 3, 3.5], tick_pos=[sc(v) for v in [1.5, 2, 2.5, 3, 3.5]])
    b += (f'<line x1="{sc(2.35):.1f}" y1="10" x2="{sc(2.35):.1f}" y2="92" stroke="{C_ISO}" stroke-width="2" '
          f'stroke-dasharray="4 3"/>') + _t(sc(2.35) - 4, 18, "Salpeter", 10, C_ISO, "end")
    for i, (lab, a, e) in enumerate([("m > 1 M☉", s["ALPHA"], s["ALPHA_E"]), ("0.54–1 M☉", s["ALPHA_LO"], s["ALPHA_LO_E"]),
                                     ("todo", s["ALPHA_ALL"], s["ALPHA_ALL_E"])]):
        y = 32 + i * 22
        b += (f'<line x1="{sc(a - e):.1f}" y1="{y}" x2="{sc(a + e):.1f}" y2="{y}" stroke="{C_MEM}" stroke-width="2"/>'
              f'<circle cx="{sc(a):.1f}" cy="{y}" r="5.5" fill="{C_MEM}" stroke="white" stroke-width="1.5"/>')
        b += _t(sc(a + e) + 6, y + 4, lab, 10, INK3, "start")
    return _card("▲", "¿Cómo se reparte la masa?", f"α = {s['ALPHA_ALL']:.2f} ± {s['ALPHA_ALL_E']:.2f}", "",
                 _svg(320, 112, b), "Pendiente dN/dm ∝ m<sup>−α</sup>: compatible con la IMF universal")


def _card_bound(s):
    cx, cy, R = 100, 92, 70
    ang = lambda q: np.pi * (1 - q / 1.5)                                     # Q de 0 a 1.5 sobre la semicircunferencia
    pt = lambda q, r: (cx + r * np.cos(ang(q)), cy - r * np.sin(ang(q)))

    def arc(q0, q1, col):
        (x0, y0), (x1, y1) = pt(q0, R), pt(q1, R)
        return (f'<path d="M{x0:.1f},{y0:.1f} A{R},{R} 0 0 1 {x1:.1f},{y1:.1f}" stroke="{col}" stroke-width="14" '
                f'fill="none"/>')
    b = arc(0, 0.45, "#dfe4ec") + arc(0.45, 0.55, C_AQUA) + arc(0.55, 1.5, "#f6d2c0")
    for q, lab in [(0, "0"), (0.5, "0.5"), (1, "1"), (1.5, "1.5")]:
        x, y = pt(q, R + 16)
        b += _t(x, y + 4, lab, 10, INK3)
    x, y = pt(min(s["Q"], 1.5), R - 16)
    b += f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="{INK}" stroke-width="3" stroke-linecap="round"/>'
    b += f'<circle cx="{cx}" cy="{cy}" r="6" fill="{INK}"/>'
    xe, ye = pt(0.5, R - 24)
    b += _t(xe, ye, "equilibrio", 9, "#00876c")
    ev = [f"κ ≈ 0: no se expande", f"r<tspan baseline-shift='sub' font-size='8'>t</tspan> ≈ r<tspan baseline-shift='sub' font-size='8'>J</tspan>: llena su lóbulo",
          f"N cuerpos: con Q = {s['Q']:.1f} ya", f"se habría deshecho"]
    for i, e in enumerate(ev):
        b += _t(196, 34 + i * 17, ("✓ " if i < 3 else "   ") + e, 10.5, INK2, "start")
    return _card("⚓", "¿Está ligado?", "Sí", f"· Q medido = {s['Q']:.1f}", _svg(360, 112, b),
                 f"σ medida {s['SIG']:.2f} vs. {s['SIG_VIR']:.2f} km/s esperada: la inflan las binarias")


def _card_clocks(s):
    lg = lambda v: 20 + (np.log10(v) - 0) / np.log10(400) * 280
    ticks = [1, 10, 100]
    b = _axis(20, 300, 74, ticks, tick_pos=[lg(v) for v in ticks])
    b += f'<line x1="{lg(s["AGE"]):.1f}" y1="12" x2="{lg(s["AGE"]):.1f}" y2="74" stroke="{C_ISO}" stroke-width="2.5"/>'
    b += _t(lg(s["AGE"]) + 4, 18, f"edad {s['AGE']:.0f}", 10.5, C_ISO, "start", "bold")
    for i, (lab, v) in enumerate([("cruce", s["T_CR"]), ("segregación", s["T_SEG"]), ("relajación", s["T_RH"]),
                                  ("vuelta a la Galaxia", s["P_ORB"])]):
        y = 44 if i % 2 == 0 else 60
        b += f'<circle cx="{lg(v):.1f}" cy="74" r="5.5" fill="{C_MEM}" stroke="white" stroke-width="1.5"/>'
        b += _t(lg(v), y, f"{lab} {v:.0f}", 9.5, INK2)
    return _card("◷", "Relojes del cúmulo", f"{s['AGE'] / s['T_RH']:.1f}", "tiempos de relajación vividos",
                 _svg(320, 100, b), "Escala logarítmica en Myr: aún no se relaja, pero sus estrellas masivas ya se hundieron")


def _card_motion(s):
    sc = lambda R: 20 + (R - 7.3) / 1.1 * 280
    ticks = [7.4, 7.6, 7.8, 8.0, 8.2, 8.4]
    b = _axis(20, 300, 74, ticks, fmt=lambda v: f"{v:.1f}", tick_pos=[sc(v) for v in ticks])
    b += (f'<rect x="{sc(s["R_PERI"]):.1f}" y="44" width="{sc(s["R_APO"]) - sc(s["R_PERI"]):.1f}" height="14" rx="7" '
          f'fill="{C_MEM}" opacity="0.25"/>') + _t((sc(s["R_PERI"]) + sc(s["R_APO"])) / 2, 38, "órbita de M6", 10, INK3)
    b += f'<circle cx="{sc(s["Rg"]):.1f}" cy="51" r="6" fill="{C_MEM}" stroke="white" stroke-width="1.5"/>'
    b += f'<circle cx="{sc(8.122):.1f}" cy="51" r="6" fill="{C_ISO}" stroke="white" stroke-width="1.5"/>'
    b += _t(sc(8.122), 38, "Sol", 10, C_ISO)
    b += _t(160, 102, "distancia al centro galáctico [kpc]", 9.5, INK3)
    return _card("➶", "¿Cómo se mueve?", f"v<sub>r</sub> = {s['RV']:.1f}", "km/s (se acerca)", _svg(320, 108, b),
                 f"Órbita casi circular (e = {s['ECC']:.3f}, |z| ≤ {s['Z_MAX']:.0f} pc); solo {s['V_PEC']:.1f} km/s de "
                 f"velocidad peculiar")


def _card_literature(s, lit):
    rows = [("Distancia", s["D"], lit.loc["d [pc]"], "pc"),
            ("Edad", s["AGE"], lit.loc["Edad [Myr]"], "Myr"),
            ("R₅₀", s["R50"], lit.loc["r50 [deg]"] * s["deg2pc"], "pc"),
            ("r_c", s["RC"], lit.loc["r_c [deg]"] * s["deg2pc"], "pc"),
            ("r_t", s["RT"], lit.loc["r_t [deg]"] * s["deg2pc"], "pc"),
            ("A_V", s["AV"], lit.loc["A_V [mag]"], "mag"),
            ("v_r", s["RV"], lit.loc["RV [km/s]"], "km/s"),
            ("N miembros", s["N"], lit.loc["N miembros"], "")]
    X0, Y0, H = 190, 26, 21                       # eje central, primera fila, alto de fila
    sc = lambda f: X0 + np.clip(f, -0.6, 0.6) / 0.6 * 95
    yb = Y0 + H * len(rows) - 6
    b = (f'<rect x="4" y="{Y0 - 11}" width="372" height="{H * len(rows) + 1}" rx="6" fill="white"/>')
    for i in range(0, len(rows), 2):
        b += f'<rect x="4" y="{Y0 - 11 + i * H}" width="372" height="{H}" rx="4" fill="{PANEL}"/>'
    for v, lab in [(-0.5, "−50 %"), (0.5, "+50 %")]:
        b += (f'<line x1="{sc(v):.1f}" y1="{Y0 - 11}" x2="{sc(v):.1f}" y2="{yb}" stroke="{LINE}" '
              f'stroke-dasharray="3 3"/>') + _t(sc(v), yb + 12, lab, 9.5, INK3)
    b += f'<line x1="{X0}" y1="{Y0 - 11}" x2="{X0}" y2="{yb}" stroke="{INK}" stroke-width="1.6"/>'
    b += _t(X0, Y0 - 16, "este trabajo", 9.5, INK, "middle", "bold")
    for i, (lab, ours, lv, unit) in enumerate(rows):
        y = Y0 + i * H
        b += _t(10, y + 4, lab, 11, INK2, "start")
        for (cat, v), col, sym in zip(lv.items(), [C_AQUA, C_VIOLET], ["▲", "◆"]):
            if pd.notna(v):
                b += _t(sc((v - ours) / abs(ours)), y + 4, sym, 12, col)
        val = f"{ours:.0f}" if abs(ours) >= 100 else f"{ours:.2f}" if abs(ours) < 10 else f"{ours:.1f}"
        b += _t(370, y + 4, f"{val} {unit}", 11, INK, "end", "bold")
    return _card("⇄", "Frente a la literatura", "", "", _svg(380, Y0 + H * len(rows) + 14, b),
                 "Diferencia relativa con nuestro valor (línea central) · ▲ Cantat-Gaudin+2020 · ◆ Hunt &amp; Reffert 2023")


def _results_table(params: pd.DataFrame) -> str:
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
    return "<table><tr><th>Parámetro</th><th>Valor</th><th>Unidad</th><th>Método</th></tr>" + "".join(rows) + "</table>"


def _validation(d):
    """Lista de comprobaciones del modelado cinemático y dinámico (cada una con su número)."""
    items = [
        ("Perspectiva corregida", f"El movimiento en bloque produce hasta {d['PERSP_KMS']:.2f} km/s de falsa expansión en el "
         f"borde; se resta a cada estrella antes de medir movimientos internos."),
        ("Dispersión robusta", f"σ<sub>1D</sub> = {d['SIG1D']:.2f} km/s con todos los miembros y {d['SIG1D_BR']:.2f} km/s solo "
         f"con estrellas brillantes (G &lt; 16): no la dominan los errores de las débiles."),
        ("Errores de paralaje bien descritos", f"Los residuos normalizados tienen desviación {d['Z_STD']:.2f} "
         f"(1 si el modelo de errores es correcto)."),
        ("Dos tamaños independientes coinciden", f"El borde del perfil de King (r<sub>t</sub> = {d['RT']:.1f} pc) y el radio de "
         f"Jacobi calculado con la masa y la marea (r<sub>J</sub> = {d['R_J']:.1f} pc)."),
        ("Equilibrio analítico ≈ simulado", f"La simulación en equilibrio mantiene σ<sub>1D</sub> ≈ {d['SIG_SIM_EQ']:.2f} km/s, "
         f"como predice el teorema del virial ({d['SIG_VIR']:.2f} km/s)."),
        ("Condiciones iniciales realistas", f"La esfera de Plummer arranca con r<sub>h</sub> = {d['RH_SIM0']:.2f} pc, frente a "
         f"{d['R_H3D']:.2f} pc deducido de las observaciones."),
        ("Integración confiable", f"La energía de Jacobi de la simulación de N cuerpos se conserva a "
         f"{d['EJ_MAX']:.0e} y el potencial galáctico da v<sub>c</sub>(R☉) = {d['VC_SUN']:.0f} km/s (observado ≈ 229)."),
        ("Sin expansión ni rotación", f"κ = {d['kap']*1000:.0f} ± {d['kap_e']*1000:.0f} m s⁻¹ pc⁻¹ y ⟨v<sub>T</sub>⟩ = "
         f"{d['vT']:+.2f} ± {d['vT_e']:.2f} km/s: compatibles con cero."),
    ]
    caveats = [
        "Las binarias no resueltas inflan σ; ni el análisis ni la simulación las incluyen.",
        "La masa es un límite inferior (sin compañeras de binarias ni estrellas fuera del campo).",
        f"La simulación usa {d['N_PART']} partículas para ≈{d['N_TOT']:.0f} estrellas, así que se relaja ~2 veces más rápido.",
        "Las constantes de Oort (marea) son observadas y el potencial de la órbita es un modelo: difieren un ~10 % en Ω.",
        "El potencial galáctico es axisimétrico: no incluye brazos espirales ni barra.",
    ]
    ok = "".join(f'<li><span class="chk">✓</span><b>{a}.</b> {b}</li>' for a, b in items)
    cv = "".join(f"<li>{c}</li>" for c in caveats)
    return (f'<div class="valid"><div><h3>Comprobaciones</h3><ul class="checks">{ok}</ul></div>'
            f'<div><h3>Supuestos y limitaciones</h3><ul class="cav">{cv}</ul></div></div>')


# --------------------------------------------------------------------------- página
CSS = """
:root{color-scheme:light;--bg:#f3f5f8;--card:#fff;--ink:#1f2633;--ink2:#4a5466;--ink3:#7d8799;--acc:#257de0;--line:#e1e5eb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 Lato,Inter,Segoe UI,Helvetica,Arial,sans-serif}
header{background:linear-gradient(120deg,#0e2340,#183a66);color:#fff;padding:30px 36px 24px}
header h1{margin:0;font-size:27px;letter-spacing:.2px}header p{margin:8px 0 0;color:#c8d6e8;max-width:1100px}
nav{position:sticky;top:0;z-index:9;background:#fff;border-bottom:1px solid var(--line);padding:8px 30px;display:flex;gap:4px;flex-wrap:wrap}
nav a{color:var(--ink2);text-decoration:none;padding:6px 11px;border-radius:6px;font-size:14px}nav a:hover{background:#eef4fc;color:var(--acc)}
main{max-width:1360px;margin:0 auto;padding:24px 28px 60px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(148px,1fr));gap:10px;margin:0 0 22px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.kpi .v{font-size:22px;font-weight:700;white-space:nowrap}.kpi .l{color:var(--ink2);font-size:13px}.kpi .u{font-size:14px;color:var(--ink3);font-weight:400}
section{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 24px;margin:0 0 22px}
section h2{margin:2px 0 6px;font-size:21px}.note{color:var(--ink2);font-size:14.5px;margin:0 0 10px;max-width:1180px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:1000px){.grid2{grid-template-columns:1fr}}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left}
th{background:#f1f4f8}td.n{text-align:right;font-variant-numeric:tabular-nums}
.sel-info{font-size:14px;color:var(--ink2);margin:6px 0 0}
.fgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));gap:16px}
.fcard{border:1px solid var(--line);border-radius:12px;padding:14px 16px 12px;background:#fff}
.fcard.wide{grid-column:span 2}@media(max-width:700px){.fcard.wide{grid-column:span 1}}
.fhead{font-size:13px;color:var(--ink3);text-transform:uppercase;letter-spacing:.6px;font-weight:700;display:flex;align-items:center;gap:8px}
.ficon{display:inline-flex;width:24px;height:24px;border-radius:7px;background:#e8f1fc;color:var(--acc);align-items:center;justify-content:center;font-size:14px}
.fbig{font-size:26px;font-weight:700;margin:4px 0 6px}.fbig span{font-size:14px;color:var(--ink3);font-weight:400}
.ffoot{font-size:12.5px;color:var(--ink2);margin-top:6px}
details{margin-top:16px}summary{cursor:pointer;color:var(--acc);font-weight:600}
.valid{display:grid;grid-template-columns:1.4fr 1fr;gap:22px;margin-top:12px}@media(max-width:1000px){.valid{grid-template-columns:1fr}}
.valid h3{margin:4px 0 8px;font-size:16px}.valid ul{margin:0;padding:0;list-style:none}
.checks li{padding:7px 0 7px 30px;position:relative;border-bottom:1px solid var(--line);font-size:14px;color:var(--ink2)}
.checks li b{color:var(--ink)}.chk{position:absolute;left:0;top:7px;width:20px;height:20px;border-radius:50%;background:#dff5ee;color:#00876c;
display:inline-flex;align-items:center;justify-content:center;font-size:12px;font-weight:700}
.cav li{padding:7px 0 7px 18px;position:relative;font-size:14px;color:var(--ink2);border-bottom:1px solid var(--line)}
.cav li:before{content:"!";position:absolute;left:2px;color:#d97706;font-weight:700}
footer{color:var(--ink3);font-size:13px;text-align:center;padding:20px}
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


def build_dashboard(path, d: dict):
    """Genera el HTML del dashboard. Todos los datos llegan ya calculados desde el notebook en el diccionario ``d``."""
    figs = {
        "linked": fig_linked(d["mem"], d["field"], d["iso_best"]),
        "memb": fig_membership(d),
        "cmd": fig_cmd(d),
        "agefit": fig_age_fit(d),
        "masses": fig_masses(d),
        "struct": fig_structure(d),
        "kin": fig_kinematics(d),
        "dyn": fig_dynamics(d),
        "galaxy": fig_galaxy(d),
        "ball": fig_ballistic(d["ballistic"]),
        "orbit": fig_orbit(dict(t=d["t_orb"], w_cl=d["w_cl"], w_sun=d["w_sun"], age=d["AGE"])),
        "nbody": fig_nbody(d["nbody"], d["R_J"], d["m_part"]),
        "nbdiag": fig_nbody_diag(d),
    }
    dv = {k: _div(f, k) for k, f in figs.items()}
    s = d
    lit = d["LIT"]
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
    cards = "".join([
        _card_distance(s, lit.loc["d [pc]"]), _card_age(s, lit.loc["Edad [Myr]"]), _card_size(s),
        _card_mass(s), _card_imf(s), _card_bound(s), _card_motion(s), _card_clocks(s),
        _card_literature(s, lit).replace('class="fcard"', 'class="fcard"'),
    ])
    sec = lambda sid, title, note, body: (f'<section id="{sid}"><h2>{title}</h2><p class="note">{note}</p>{body}</section>')
    body = "".join([
        sec("ficha", "Resultados de un vistazo",
            "Cada tarjeta responde una pregunta sobre M6 con un esquema a escala. Los marcadores ▲ y ◆ son los valores "
            "publicados por Cantat-Gaudin et al. (2020) y Hunt &amp; Reffert (2023).",
            f'<div class="fgrid">{cards}</div><details><summary>Ver la tabla completa de parámetros '
            f'(tabla cluster_params de la base de datos)</summary>{_results_table(d["params"])}</details>'),
        sec("explorar", "1. Exploración enlazada de los datos",
            "Selecciona con el lazo (o el rectángulo) un grupo de estrellas en cualquier panel y se resaltan en los tres. "
            "El grumo compacto en movimientos propios es M6: esas mismas estrellas forman una concentración en el cielo "
            "y una secuencia estrecha en el CMD. Pasa el cursor sobre una estrella para ver sus datos.",
            dv["linked"] + '<p class="sel-info" id="selinfo">Sin selección.</p>'),
        sec("pertenencia", "2. ¿Quién pertenece al cúmulo?",
            f"Un modelo de mezcla gaussiana separa el grupo compacto de M6 del campo en (μα*, μδ, ϖ). Los {s['N']} miembros "
            f"comparten distancia (banda en ϖ ≈ {d['plx_mu']:.2f} mas) y el resultado es estable para K = "
            f"{min(d['K_STABLE'])}–{max(d['K_STABLE'])} componentes. Coincidimos con el {d['HR_FRAC']:.0%} de los "
            f"miembros de Hunt &amp; Reffert (2023).", dv["memb"]),
        sec("isocronas", "3. Diagrama color-magnitud e isócronas",
            f"Los miembros trazan una secuencia limpia desde estrellas B calientes hasta enanas M frías. La isócrona PARSEC de "
            f"{d['AGE']:.0f} Myr (negro) describe la secuencia, la pre-secuencia principal de las enanas M y la gigante BM Sco; "
            f"las isócronas de {d['iso_labels'][0]} y {d['iso_labels'][2]} (discontinuas) se separan justo en esas zonas. "
            f"Pasa el cursor para ver la temperatura y la masa de cada estrella.", dv["cmd"]),
        sec("edad", "4. ¿Qué tan segura es la edad?",
            "Izquierda: el mínimo del χ² en edad y enrojecimiento, con las soluciones bootstrap. Centro: la edad de mejor "
            "ajuste cambia con la metalicidad supuesta (degeneración); el rango cubre los valores publicados. Derecha: las "
            "temperaturas y luminosidades que Gaia calcula de forma independiente siguen la misma isócrona.", dv["agefit"]),
        sec("masas", "5. Masas y función de masa",
            f"La isócrona convierte brillos en masas. La función de masa tiene pendiente α ≈ {d['ALPHA_ALL']:.2f}, "
            f"compatible con la IMF de Kroupa (naranja). Las barras grises y los círculos huecos están por debajo del límite "
            f"de completitud. Nuestras masas coinciden con las de Gaia FLAME (cociente mediano {d['FLAME_RATIO']:.2f}).",
            dv["masses"]),
        sec("estructura", "6. Estructura y segregación de masas",
            f"El perfil de King da un núcleo de {d['RC']:.1f} pc y un borde de marea de {d['RT']:.1f} pc. Las estrellas "
            f"masivas (≥ 1.5 M☉) están más concentradas que las ligeras: M6 está segregado en masa.", dv["struct"]),
        sec("cinematica", "7. Cinemática interna",
            f"Movimientos de cada estrella respecto al centro, ya sin el efecto de perspectiva. Las flechas apuntan en "
            f"direcciones al azar: no hay expansión (κ ≈ 0) ni rotación. La dispersión medida ({d['SIG1D']:.2f} km/s) es "
            f"mayor que la del equilibrio virial ({d['SIG_VIR']:.2f} km/s).", dv["kin"]),
        sec("dinamica", "8. Estado dinámico y validación del modelado",
            "Comparamos lo observado con lo que predice un cúmulo en equilibrio. La dispersión y la masa dinámica salen "
            "~1.5 y ~2 veces mayores que lo esperado, pero los dos tamaños independientes coinciden y no hay expansión: "
            "la explicación más simple son las binarias no resueltas. Abajo, las comprobaciones que respaldan el modelado.",
            dv["dyn"] + _validation(d)),
        sec("galaxia", "9. M6 en el disco de la Vía Láctea",
            f"Vista desde el polo norte galáctico. M6 está {d['D']:.0f} pc hacia el centro galáctico desde el Sol, en la "
            f"región entre el brazo Local (Orión) y el de Sagitario–Carina. En azul, el recorrido de M6 desde su nacimiento "
            f"hace {d['AGE']:.0f} Myr; nació a ≈{d['DIST_BIRTH'] / 1000:.1f} kpc de donde estaba entonces el Sol. Los brazos "
            f"son un esquema basado en Reid et al. (2019) y se dibujan fijos (en realidad giran más despacio que las estrellas).",
            dv["galaxy"]),
        sec("anim1", "10. Animación: el cúmulo sin gravedad",
            f"Cada estrella se mueve en línea recta con su velocidad medida. El cúmulo se dispersaría en pocas decenas de Myr, "
            f"pero M6 tiene {d['AGE']:.0f} Myr y sigue compacto: su propia gravedad lo mantiene unido.", dv["ball"]),
        sec("anim2", "11. Animación: órbita alrededor de la Galaxia",
            f"Órbita integrada 250 Myr hacia el pasado en un potencial de bulbo + disco + halo. Es casi circular "
            f"(e = {d['ECC']:.3f}) entre {d['R_PERI']:.2f} y {d['R_APO']:.2f} kpc del centro y oscila hasta "
            f"|z| = {d['Z_MAX']:.0f} pc del plano.", dv["orbit"]),
        sec("anim3", "12. Simulación de N cuerpos",
            f"{d['N_PART']} estrellas ({d['M']:.0f} M☉) que se atraen entre sí, en un sistema que gira con el cúmulo alrededor "
            f"de la Galaxia. Izquierda: en equilibrio, el cúmulo sigue compacto. Derecha: con la dispersión medida por Gaia se "
            f"infla y forma colas de marea. Como M6 sigue compacto, su dispersión real debe ser menor que la medida.",
            dv["nbody"] + dv["nbdiag"]),
    ])
    page = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>M6 (NGC 6405) — Dashboard Gaia DR3</title><style>{CSS}</style>
<script type="text/javascript">{get_plotlyjs()}</script></head>
<body>
<header><h1>M6 — El cúmulo de la Mariposa (NGC 6405) visto por Gaia DR3</h1>
<p>Dashboard interactivo del proyecto: {s['N']} estrellas miembro seleccionadas en un círculo de 1.2° alrededor del cúmulo.
Pertenencia, edad, masas, estructura, cinemática, dinámica, lugar en la Galaxia y simulaciones.</p></header>
<nav><a href="#ficha">Resumen</a><a href="#explorar">Exploración</a><a href="#pertenencia">Pertenencia</a>
<a href="#isocronas">Isócronas</a><a href="#edad">Edad</a><a href="#masas">Masas</a><a href="#estructura">Estructura</a>
<a href="#cinematica">Cinemática</a><a href="#dinamica">Dinámica</a><a href="#galaxia">Galaxia</a>
<a href="#anim1">Sin gravedad</a><a href="#anim2">Órbita</a><a href="#anim3">N cuerpos</a></nav>
<main><div class="kpis">{kpis}</div>{body}</main>
<footer>Datos: Gaia DR3 (ESA/DPAC), isócronas PARSEC v1.2S, catálogos de Cantat-Gaudin+2020 y Hunt &amp; Reffert 2023 (VizieR);
brazos espirales según Reid et al. 2019. Generado por notebook.ipynb · Astrofísica Computacional, OAN.</footer>
<script>{LINK_JS}</script>
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path
