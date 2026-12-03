import io
import time
import base64
import hashlib
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image, ImageOps
from streamlit_paste_button import paste_image_button as pbutton

st.set_page_config(page_title="Lens AI", page_icon="👁️", layout="wide")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@st.cache_resource
def load_model():
    return torch.jit.load("artifacts/effnet_b0_ts.pt", map_location="cpu").eval()


def predict(img: Image.Image) -> float:
    img = img.convert("RGB").resize((224, 224), Image.BICUBIC)
    a = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    x = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        return torch.sigmoid(load_model()(x)).item()


def thumb_key(img: Image.Image) -> str:
    return hashlib.md5(img.convert("RGB").resize((32, 32)).tobytes()).hexdigest()


def preview_html(img: Image.Image) -> str:
    t = img.copy()
    t.thumbnail((800, 800))
    buf = io.BytesIO()
    t.convert("RGB").save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<div class="preview"><img src="data:image/jpeg;base64,{b64}"></div>'


def run_script(html: str):
    # st.components.v1.html is deprecated in newer Streamlit; use st.iframe when it exists
    if hasattr(st, "iframe"):
        st.iframe(html, height=1)
    else:
        components.html(html, height=0)


def confidence(p: float) -> str:
    # based on how far the probability is from 0.5 (a heuristic, not a calibrated confidence)
    d = abs(p - 0.5) * 2
    return "High" if d >= 0.8 else "Medium" if d >= 0.4 else "Low"


# ------------------------------------------------------------------ styling
# Dark theme: near-black navy surfaces, red accent, pink outline text
CSS = """
<style>
:root{--bg:#0d0e13;--bar:#13151c;--panel:#16181f;--panel2:#12141a;--line:#272a33;--dash:#363a46;
--ink:#f2f3f5;--muted:#a3a7b3;--red:#d63d4f;--red2:#e0566b;--pink:#ff8a9a;--green:#4cc38a;}
.stApp{background:var(--bg);color:var(--ink);}
#MainMenu,footer,header[data-testid="stHeader"]{visibility:hidden;height:0;}
[data-testid="stDecoration"]{display:none !important;}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{padding-top:0 !important;background:var(--bg);}
.block-container,[data-testid="stMainBlockContainer"]{max-width:100%;padding:0 1.4rem 1.2rem !important;position:relative;}
/* fallback: fill any gap above the header with the header color */
[data-testid="stMainBlockContainer"]::before{content:"";position:absolute;top:-120px;left:-1.4rem;right:-1.4rem;height:120px;background:var(--bar);}
/* the element that holds this <style> block takes up a row + gap: hide it */
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style),
div.element-container:has(style){display:none !important;}
.stSpinner,.stSpinner *{color:var(--ink) !important;}
.st-key-inputs{position:relative;gap:0;}

/* top bar */
.topbar{display:flex;align-items:center;height:64px;box-sizing:border-box;padding:0 1.4rem;background:var(--bar);border-bottom:1px solid var(--line);margin:0 -1.4rem 28px;}
.brand{display:flex;align-items:center;}
.brand .name{font-size:1.5rem;font-weight:700;color:var(--ink);}
.brand .name span{color:var(--red);}
.brand .sub{border-left:1px solid var(--line);padding-left:16px;margin-left:16px;color:var(--muted);font-size:1rem;}

/* page title */
.page-title{font-size:1.9rem;font-weight:700;color:var(--ink);line-height:1.2;}
.page-sub{color:var(--muted);font-size:1.05rem;margin:4px 0 20px;}

/* cards */
.st-key-inspect_card,.st-key-result_card{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:22px 24px 26px;margin-bottom:22px;}
.card-h{display:flex;align-items:center;justify-content:space-between;margin-bottom:16px;}
.card-h .t{display:flex;align-items:center;gap:12px;font-size:1.25rem;font-weight:600;color:var(--ink);}
.pill{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:999px;background:rgba(214,61,79,.14);border:1px solid rgba(214,61,79,.35);color:var(--pink);font-size:.85rem;}
.pill i{width:9px;height:9px;border-radius:50%;background:var(--red);display:inline-block;}
.pill.wait{background:#1d2028;border-color:var(--line);color:var(--muted);}
.pill.wait i{background:var(--muted);}

/* drop zone */
[data-testid="stFileUploader"] *{color:var(--muted);}
[data-testid="stFileUploaderDropzone"]{border:1.5px dashed var(--dash);background:var(--panel2);border-radius:12px;padding:46px 20px 104px;position:relative;display:flex;flex-direction:column;align-items:center;gap:8px;text-align:center;}
[data-testid="stFileUploaderDropzoneInstructions"]{display:none;}
[data-testid="stFileUploaderDropzone"]::before{content:"Drop an image here";order:0;font-size:1.35rem;font-weight:600;color:var(--ink);}
[data-testid="stFileUploaderDropzone"]::after{content:"Or click Paste from clipboard. PNG, JPG and WebP work best.";order:1;color:var(--muted);font-size:1rem;}
/* keep the layout stable: the chosen file is shown as a preview instead of a file chip */
[data-testid="stFileUploaderFile"],[data-testid="stFileUploaderFileList"],[data-testid="stFileUploaderPagination"]{display:none !important;}

/* Upload button */
[data-testid="stFileUploaderDropzone"] button{position:absolute;bottom:34px;right:calc(50% + 6px);margin:0;width:170px;height:44px;min-height:44px;padding:0;display:flex;align-items:center;justify-content:center;background:var(--red) !important;border:1px solid var(--red) !important;border-radius:10px;font-weight:600;}
[data-testid="stFileUploaderDropzone"] button *{display:none !important;}
[data-testid="stFileUploaderDropzone"] button::after{content:"Upload image";color:#ffffff;font-size:.95rem;font-weight:600;}
[data-testid="stFileUploaderDropzone"] button:hover{background:var(--red2) !important;border-color:var(--red2) !important;}

/* Paste button: drawn by CSS (outlined); the real one sits on top, invisible */
.st-key-inputs::after{content:"Paste from clipboard";position:absolute;bottom:34px;left:calc(50% + 6px);width:170px;height:44px;box-sizing:border-box;display:flex;align-items:center;justify-content:center;background:transparent;color:var(--pink);border:1px solid var(--red2);border-radius:10px;font-size:.95rem;font-weight:600;pointer-events:none;z-index:1;}
.st-key-inputs:has(iframe:hover)::after{background:rgba(214,61,79,.14);}
.st-key-inputs iframe{position:absolute !important;bottom:31px;left:calc(50% + 2px);width:178px !important;height:50px !important;border:0;opacity:0;z-index:5;cursor:pointer;}

/* preview */
.preview{display:flex;justify-content:center;width:100%;margin-top:18px;}
.preview img{max-height:260px;max-width:100%;width:auto;border-radius:10px;border:1px solid var(--line);object-fit:contain;display:block;}
.st-key-scroller{position:absolute;height:0;overflow:hidden;}
[data-testid="stElementToolbar"],[data-testid="stImage"] button,button[title="View fullscreen"]{display:none !important;}

/* pop animation on scan */
@keyframes pop{
  0%{transform:scale(1);box-shadow:0 0 0 0 rgba(214,61,79,0);}
  35%{transform:scale(1.12);box-shadow:0 0 0 6px rgba(214,61,79,.35),0 0 38px 8px rgba(214,61,79,.55);}
  65%{transform:scale(.97);}
  100%{transform:scale(1);box-shadow:0 0 0 0 rgba(214,61,79,0);}
}
[class*="st-key-pop_"] .preview img{
  animation:pop .7s cubic-bezier(.34,1.56,.64,1);
  position:relative;z-index:2;
}
[class*="st-key-pop_"]{overflow:visible;}

/* scan button */
.st-key-detect{margin-top:18px;width:100%;display:flex;justify-content:center;}
.st-key-detect [data-testid="stButton"]{width:240px;}
.st-key-detect button{width:100%;height:46px;border:0;border-radius:10px;background:var(--red);color:#ffffff;font-weight:600;}
.st-key-detect button p,.st-key-detect button span,.st-key-detect button div{font-size:1.05rem !important;color:#ffffff !important;}
.st-key-detect button:hover{background:var(--red2);color:#ffffff;}
.st-key-detect button:disabled{opacity:.4;background:var(--red);}

/* results */
.res-grid{display:grid;grid-template-columns:1.25fr 1fr;gap:20px;align-items:stretch;}
@media (max-width:900px){.res-grid{grid-template-columns:1fr;}}
.verdict{border:1px solid var(--line);border-left:6px solid var(--red);border-radius:12px;padding:20px 26px 24px;background:var(--panel2);}
.verdict.real{border-left-color:var(--green);}
.verdict .lab{font-size:1.05rem;color:var(--muted);}
.verdict .v{font-size:2.2rem;font-weight:800;letter-spacing:.5px;color:var(--red);line-height:1.15;margin-top:2px;}
.verdict.real .v{color:var(--green);}
.verdict .p{display:flex;align-items:baseline;gap:14px;margin-top:8px;}
.verdict .p b{font-size:3.6rem;line-height:1.1;color:var(--ink);}
.verdict .p span{color:var(--muted);font-size:1.2rem;}
.bar{height:12px;border-radius:8px;background:#262932;overflow:hidden;margin-top:14px;}
.bar i{display:block;height:100%;border-radius:8px;background:linear-gradient(90deg,var(--red),var(--pink));}
.verdict.real .bar i{background:linear-gradient(90deg,#2f9d6c,var(--green));}
.stats{display:flex;flex-direction:column;border:1px solid var(--line);border-radius:12px;background:var(--panel2);}
.stat{display:flex;align-items:center;gap:16px;flex:1;padding:14px 22px;}
.stat+.stat{border-top:1px solid var(--line);}
.stat small{display:block;color:var(--muted);font-size:.9rem;}
.stat b{font-size:1.15rem;color:var(--ink);}
.foot{color:var(--muted);font-size:.85rem;margin-top:6px;text-align:center;}

/* top bar with nav on the right (built from keyed containers, no reliance on st.tabs internals) */
.st-key-topbar{background:var(--bar);border-bottom:1px solid var(--line);margin:0 -1.4rem 28px !important;padding:0 1.4rem;gap:0;width:calc(100% + 2.8rem) !important;max-width:none !important;box-sizing:border-box;}
.st-key-topbar [data-testid="stHorizontalBlock"]{align-items:center;flex-wrap:nowrap !important;gap:0;min-height:64px;}
.st-key-topbar [data-testid="stColumn"],.st-key-topbar [data-testid="column"]{min-width:0 !important;}
.st-key-topbar [data-testid="stColumn"]:not(:first-child),.st-key-topbar [data-testid="column"]:not(:first-child){flex:0 0 auto !important;width:auto !important;}
.st-key-topbar [data-testid="stMarkdown"] p,.st-key-topbar [data-testid="stMarkdownContainer"]{margin:0;}
.st-key-topbar [data-testid="stElementContainer"],.st-key-topbar div.element-container{width:auto;}
.st-key-topbar [data-testid="stButton"]{width:auto;}
.st-key-topbar button{height:64px;min-height:64px;padding:0 18px;background:transparent !important;border:0 !important;border-bottom:3px solid transparent !important;border-radius:0 !important;box-shadow:none !important;}
.st-key-topbar button p{color:var(--muted) !important;font-size:1.05rem !important;font-weight:600 !important;}
.st-key-topbar button:hover p{color:var(--ink) !important;}
.st-key-nav_detector_on button,.st-key-nav_about_on button{border-bottom-color:var(--red) !important;}
.st-key-nav_detector_on button p,.st-key-nav_about_on button p{color:var(--ink) !important;}
@media (max-width:700px){.brand .sub{display:none;}}
/* avoid a stray horizontal scrollbar from the full-bleed bar */
[data-testid="stMain"],[data-testid="stAppViewContainer"]{overflow-x:hidden;}

/* about page */
.about{max-width:1180px;padding:0 4px 24px;}
.about .a-h2{font-size:1.9rem;font-weight:700;color:var(--ink);line-height:1.2;margin:0 0 8px;}
.about .a-h3{font-size:1.25rem;font-weight:700;color:var(--ink);line-height:1.3;margin:30px 0 8px;}
/* hide the hover "link" icon Streamlit adds next to headings */
[data-testid="stHeaderActionElements"],a.anchor,[data-testid="StyledLinkIconContainer"] > a:not([href^="http"]){display:none !important;}
.about p{color:var(--muted);font-size:1.05rem;line-height:1.65;max-width:720px;margin:0 0 14px;}
.ds-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:18px 0 6px;max-width:1180px;}
@media (max-width:900px){.ds-grid{grid-template-columns:1fr;}}
.ds-card{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:20px 22px 22px;display:flex;flex-direction:column;}
.ds-card .n{font-size:2rem;font-weight:800;color:var(--red);line-height:1.1;}
.ds-card .h{font-size:1.1rem;font-weight:700;color:var(--ink);margin:6px 0 10px;line-height:1.35;}
.ds-card p{font-size:.98rem;line-height:1.55;margin:0 0 16px;max-width:none;flex:1;}
.ds-card a{color:var(--red);font-weight:600;text-decoration:underline;}
.ds-card a:hover{color:var(--red2);}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ icons
def svg(inner, size=26, color="#ff8a9a", fill="none"):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="{fill}" stroke="{color}" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{inner}</svg>')

SHIELD = '<path d="M12 2l8 3v6c0 5-3.4 9.4-8 11-4.6-1.6-8-6-8-11V5z"/>'
I_SEARCH = svg('<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/>', 26)
I_CHART = svg('<rect x="3" y="12" width="4" height="9" rx="1"/><rect x="10" y="6" width="4" height="15" rx="1"/>'
              '<rect x="17" y="3" width="4" height="18" rx="1"/>', 26, fill="#d63d4f")
I_IMAGE = svg('<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="1.6"/>'
              '<path d="M4 18l5-5 4 4 3-3 4 4"/>', 32)
I_CHECK = svg(SHIELD + '<path d="M8.5 12l2.5 2.5L16 9.5"/>', 32)
I_CLOCK = svg('<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>', 32)


def card_header(icon, title, right=""):
    return f'<div class="card-h"><div class="t">{icon}<span>{title}</span></div>{right}</div>'


def verdict_html(p: float) -> str:
    ai = p >= 0.5
    cls, text = ("", "LIKELY AI-GENERATED") if ai else ("real", "LIKELY REAL")
    return (f'<div class="verdict {cls}"><div class="lab">Verdict</div><div class="v">{text}</div>'
            f'<div class="p"><b>{p * 100:.1f}%</b><span>AI Probability</span></div>'
            f'<div class="bar"><i style="width:{p * 100:.1f}%"></i></div></div>')


def stats_html(p: float, secs: float) -> str:
    kind = "Synthetic" if p >= 0.5 else "Authentic"
    return (f'<div class="stats">'
            f'<div class="stat">{I_IMAGE}<div><small>Image Type</small><b>{kind}</b></div></div>'
            f'<div class="stat">{I_CHECK}<div><small>Confidence</small><b>{confidence(p)}</b></div></div>'
            f'<div class="stat">{I_CLOCK}<div><small>Analyzed In</small><b>~ {secs:.1f}s</b></div></div>'
            f'</div>')


BRAND = ('<div class="brand"><div class="name">Lens <span>AI</span></div>'
         '<div class="sub">AI-image detector</div></div>')


def _go(p):
    st.session_state["page"] = p


page = st.session_state.get("page", "detector")

with st.container(key="topbar"):
    c_brand, c_det, c_about = st.columns([1, 0.0001, 0.0001])
    with c_brand:
        st.markdown(BRAND, unsafe_allow_html=True)
    with c_det:
        st.button("Detector", key="nav_detector_" + ("on" if page == "detector" else "off"),
                  on_click=_go, args=("detector",))
    with c_about:
        st.button("About", key="nav_about_" + ("on" if page == "about" else "off"),
                  on_click=_go, args=("about",))

if page == "detector":
    st.markdown('<div class="page-title">Check whether an image was AI-generated</div>'
                '<div class="page-sub">Add an image, then scan it. You will get a likelihood score below.</div>',
                unsafe_allow_html=True)


    # bump a counter BEFORE the rerun so the preview container gets a fresh key
    # (new key -> remount -> the CSS pop animation replays on every scan)
    def _on_scan():
        st.session_state["scans"] = st.session_state.get("scans", 0) + 1
    st.session_state["pop_now"] = True


    # ------------------------------------------------------------------ inspection zone (top)
    with st.container(key="inspect_card"):
        img = st.session_state.get("img")
        pill = ('<span class="pill"><i></i>Ready to scan</span>' if img is not None
                else '<span class="pill wait"><i></i>Waiting for image</span>')
        st.markdown(card_header(I_SEARCH, "Inspection Zone", pill), unsafe_allow_html=True)

        with st.container(key="inputs"):
            up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
            paste = pbutton("Paste from clipboard", background_color="#d63d4f",
                            hover_background_color="#e0566b", text_color="#FFFFFF")

        # keep the most recently added image (upload or paste) in session state
        new = None
        if paste.image_data is not None:
            k = ("paste", thumb_key(paste.image_data))
            if st.session_state.get("last_paste") != k:
                st.session_state["last_paste"] = k
                new = paste.image_data.convert("RGB")
        if up is not None:
            k = ("up", up.name, up.size)
            if st.session_state.get("last_up") != k:
                st.session_state["last_up"] = k
                new = ImageOps.exif_transpose(Image.open(up)).convert("RGB")
        if new is not None:
            st.session_state["img"] = new
            st.session_state["scroll"] = "scan"      # bring the Scan button into view
            st.session_state["result"] = None

        img = st.session_state.get("img")
        if img is not None:
            n = st.session_state.get("scans", 0)
            with st.container(key=f"pop_{n}" if st.session_state.pop("pop_now", False) else "still"):
                st.markdown(preview_html(img), unsafe_allow_html=True)

        detect = st.button("Scan Image", key="detect", disabled=img is None, on_click=_on_scan)

        if detect and img is not None:
            t0 = time.perf_counter()
            with st.spinner("Analyzing..."):
                p = predict(img)
            st.session_state["result"] = {"p": p, "secs": time.perf_counter() - t0}
            st.session_state["scroll"] = "results"

    # ------------------------------------------------------------------ results (bottom, only after a scan)
    res = st.session_state.get("result")
    if res:
        st.markdown('<div id="results-anchor"></div>', unsafe_allow_html=True)
        with st.container(key="result_card"):
            st.markdown(card_header(I_CHART, "Diagnostic Results", '<span class="pill"><i></i>Analysis complete</span>'),
                        unsafe_allow_html=True)
            st.markdown(f'<div class="res-grid">{verdict_html(res["p"])}{stats_html(res["p"], res["secs"])}</div>',
                        unsafe_allow_html=True)

    # smooth auto-scroll: to the Scan button after an image is added, to the results after a scan
    target = st.session_state.pop("scroll", None)
    if target == "results" and not res:
        target = None
    if target:
        sel, block = (("#results-anchor", "start") if target == "results" else (".st-key-detect", "center"))
        with st.container(key="scroller"):
            run_script(
                f"""<script>
                // {time.time()}
                setTimeout(function(){{
                  var el = window.parent.document.querySelector("{sel}");
                  if (el) el.scrollIntoView({{behavior: "smooth", block: "{block}"}});
                }}, 400);
                </script>"""
            )

    st.markdown('<div class="foot">Results are indicators of likely AI generation, not proof.</div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------ about tab
DATASETS = [
    ("12.7k", "Midjourney, DALL-E, Stable Diffusion and Nano Banana Pro",
     "A balanced set of real and AI images. The AI half comes from some of the newest mainstream generators, "
     "including Nano Banana Pro.",
     "https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-nanobananapro-dataset"),
    ("179k", "AI vs real image detection",
     "The largest of the three. It adds the volume and variety the model needs to learn what everyday real "
     "and fake images look like.",
     "https://huggingface.co/datasets/Hemg/ai-vs-real-image-detection"),
    ("2.8k", "Art images, AI and real",
     "Paintings and drawings. AI art from Ideogram, Civitai, Copilot, Stable Diffusion XL and OpenArt, "
     "against real art from museum and gallery collections.",
     "https://huggingface.co/datasets/DataScienceProject/Art_Images_Ai_And_Real_"),
]

cards = "".join(
    f'<div class="ds-card"><div class="n">{n}</div><div class="h">{h}</div><p>{d}</p>'
    f'<a href="{u}" target="_blank" rel="noopener noreferrer">View dataset</a></div>'
    for n, h, d, u in DATASETS
)

ABOUT_HTML = f"""
<div class="about">
  <div class="a-h2">About Lens AI</div>
  <p class="lead">Lens AI estimates how likely it is that an image was made by an AI image generator. It is a
  classifier trained on labeled examples of real and AI-generated images, so it gives you a probability and the
  signals behind it, not a final verdict.</p>

  <div class="a-h3">How it was trained</div>
  <p>The model learned from three public datasets, roughly 194,000 labeled images in total. Together they cover
  recent generators, a large general pool of images, and artwork.</p>
  <div class="ds-grid">{cards}</div>

  <div class="a-h3">Why newer tools matter</div>
  <p>A detector trained only on older generators tends to miss images from newer ones, because each generation of
  tools leaves different traces. Including recent systems keeps Lens AI more current, but new generators are
  released constantly, so accuracy will drift over time unless the model is retrained.</p>
</div>
"""

if page == "about":
    st.markdown(ABOUT_HTML, unsafe_allow_html=True)
