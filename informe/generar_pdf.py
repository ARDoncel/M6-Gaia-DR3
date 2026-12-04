import re, sys, hashlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
import markdown
from weasyprint import HTML

src = Path(sys.argv[1]); out = Path(sys.argv[2])
eqdir = Path(sys.argv[3]); eqdir.mkdir(parents=True, exist_ok=True)
md = src.read_text()

# Las animaciones GIF no se pueden mostrar en PDF: se sustituyen por una nota
md = re.sub(r"!\[([^\]]*)\]\(([^)]+\.gif)\)",
            lambda m: f"*(Animación en la versión digital: `{m.group(2)}`. {m.group(1)})*", md)

# Emojis que la fuente del PDF no tiene
md = md.replace("✅", "✔ Sí").replace("⚠️", "⚠")
# Sublistas: python-markdown necesita 4 espacios de sangría
md = re.sub(r"(?m)^ {2,3}(- )", r"    \1", md)
# Línea en blanco antes de listas que siguen a un párrafo (requisito de python-markdown)
lineas = md.split("\n"); nuevo = []
es_item = lambda l: re.match(r"^\s*([-*]|\d+\.)\s", l) is not None
for i, l in enumerate(lineas):
    if es_item(l) and i > 0 and lineas[i-1].strip() and not es_item(lineas[i-1]) and not lineas[i-1].startswith(" "):
        nuevo.append("")
    nuevo.append(l)
md = "\n".join(nuevo)

def latex_fix(s):
    s = re.sub(r"\\tfrac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\mathbf\s*([A-Za-z])", r"\\mathbf{\1}", s)
    s = re.sub(r"\\boldsymbol\\(\w+)", r"\\boldsymbol{\\\1}", s)
    s = re.sub(r"\\ge(?![a-z])", r"\\geq", s); s = re.sub(r"\\le(?![a-z])", r"\\leq", s)
    s = s.replace("\\tfrac", "\\frac").replace("\\lvert", "|").replace("\\rvert", "|")
    return s.strip()

maths = []
def render(tex, display):
    tex = latex_fix(tex)
    size = 13 if display else 10.5
    name = hashlib.md5((tex + str(display)).encode()).hexdigest()[:12] + ".svg"
    f = eqdir / name
    depth = mathtext.math_to_image(f"${tex}$", str(f), prop=FontProperties(size=size, family="DejaVu Sans"), format="svg")
    if display:
        return f'<div class="eq"><img src="{f.resolve().as_uri()}"></div>'
    return f'<img class="im" style="vertical-align:-{depth:.2f}pt" src="{f.resolve().as_uri()}">'

def protect(m, display):
    maths.append(render(m.group(1), display))
    return f"@@MATH{len(maths)-1}@@"

md = re.sub(r"\$\$(.+?)\$\$", lambda m: protect(m, True), md, flags=re.S)
md = re.sub(r"(?<!\$)\$([^$\n]+?)\$", lambda m: protect(m, False), md)

html = markdown.markdown(md, extensions=["tables", "sane_lists", "nl2br"])
html = re.sub(r"<p>(@@MATH\d+@@)</p>", r"\1", html)
html = re.sub(r"@@MATH(\d+)@@", lambda m: maths[int(m.group(1))], html)
# Figuras: imagen + pie con el texto alternativo
html = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>',
              r'<figure><img src="\2"><figcaption>\1</figcaption></figure>', html)
# Las figuras que van seguidas en la misma línea de markdown
html = re.sub(r'<img alt="([^"]*)" src="(\.\./figures/[^"]+)" ?/?>', r'<figure><img src="\2"><figcaption>\1</figcaption></figure>', html)

from PIL import Image as PILImage
def ancho(m):
    ruta = src.parent / m.group(1)
    w = PILImage.open(ruta).size[0] if ruta.suffix == ".png" else 1500
    pct = min(100, max(45, round(100 * w / 1650)))       # figuras pequeñas no se amplían
    return f'<figure><img style="width:{pct}%" src="{m.group(1)}">'
html = re.sub(r'<figure><img src="([^"]+)">', ancho, html)

css = """
@page { size: A4; margin: 2cm 1.8cm 2.2cm 1.8cm;
        @bottom-center { content: "M6 (NGC 6405) con Gaia DR3 — página " counter(page) " de " counter(pages);
                         font: 8pt 'DejaVu Sans'; color: #777; } }
body { font-family: 'DejaVu Sans', sans-serif; font-size: 10pt; line-height: 1.45; color: #1d1d1b; }
h1 { font-size: 20pt; color: #104281; margin: 0 0 6pt 0; line-height: 1.2; }
h2 { font-size: 14pt; color: #104281; border-bottom: 1.5px solid #86b6ef; padding-bottom: 3pt; margin-top: 18pt; page-break-after: avoid; }
h3 { font-size: 11.5pt; color: #1c5cab; margin-top: 12pt; page-break-after: avoid; }
p, li { text-align: justify; }
hr { border: none; border-top: 1px solid #ccc; margin: 14pt 0; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.5pt; background: #f2f4f7; padding: 0 2pt; border-radius: 2pt; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 10pt 0; font-size: 8.5pt; page-break-inside: avoid; }
th { background: #e8f0fb; color: #104281; text-align: left; }
th, td { border: 0.6pt solid #b9c7d8; padding: 3pt 5pt; vertical-align: middle; }
tr:nth-child(even) td { background: #f8fafc; }
figure { margin: 8pt 0 12pt 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; max-height: 18cm; object-fit: contain; }
figcaption { font-size: 8.5pt; color: #555; font-style: italic; margin-top: 3pt; }
.eq { text-align: center; margin: 6pt 0; }
img.im { height: auto; }
blockquote { border-left: 3px solid #eda100; margin: 6pt 0; padding: 2pt 10pt; background: #fff8e8; }
h2:nth-of-type(n+5) { }
"""
doc = f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{html}</body></html>"
(out.with_suffix(".html")).write_text(doc)
HTML(string=doc, base_url=str(src.parent)).write_pdf(str(out))
print("PDF:", out, "| fórmulas:", len(maths))
