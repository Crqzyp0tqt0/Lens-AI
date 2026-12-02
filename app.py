import time
import hashlib
import numpy as np
import streamlit as st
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


def confidence(p: float) -> str:
    # based on how far the probability is from 0.5 (a heuristic, not a calibrated confidence)
    d = abs(p - 0.5) * 2
    return "High" if d >= 0.8 else "Medium" if d >= 0.4 else "Low"


# ------------------------------------------------------------------ styling
# Palette: Black #040404 | Blue Ribbon #0443F2 | Malibu #53CBFB | Alto #CFCFCF   (body = white)
CSS = """
<style>
:root{--line:#CFCFCF;--accent:#53CBFB;--dark:#0443F2;--ink:#040404;--soft:#F5F5F5;--soft2:#EAEAEA;--muted:#4A4A4A;--ondark:#ffffff;}
.stApp{background:#ffffff;color:var(--ink);}
#MainMenu,footer,header[data-testid="stHeader"]{visibility:hidden;height:0;}
[data-testid="stDecoration"]{display:none !important;}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{padding-top:0 !important;}
.block-container,[data-testid="stMainBlockContainer"]{max-width:100%;padding:0 1.2rem .6rem !important;position:relative;}
/* fallback: fill any gap above the header with the header color */
[data-testid="stMainBlockContainer"]::before{content:"";position:absolute;top:-120px;left:-1.2rem;right:-1.2rem;height:120px;background:var(--dark);}
/* the element that holds this <style> block takes up a row + gap: hide it */
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style),
div.element-container:has(style){display:none !important;}
.stSpinner,.stSpinner *{color:var(--ink) !important;}
.st-key-inputs{position:relative;gap:0;}

/* top bar (colored header, full width) */
.topbar{position:relative;display:flex;align-items:center;padding:0 1.4rem;background:var(--dark);margin:0 -1.2rem 16px;}
.brand{display:flex;align-items:center;gap:14px;padding:10px 0;}
.brand .name{font-size:2rem;font-weight:700;color:var(--ondark);letter-spacing:.2px;}
.brand .name span{color:var(--accent);}
.brand .sub{border-left:1px solid rgba(255,255,255,.4);padding-left:18px;margin-left:6px;color:var(--ondark);font-size:1.05rem;}

/* cards (sharp corners) */
.st-key-left_card,.st-key-right_card{background:var(--soft);border:1px solid var(--line);border-radius:0;padding:0 22px 24px;overflow:hidden;}
.card-h{display:flex;align-items:center;justify-content:space-between;margin:0 -22px 18px;padding:18px 24px;background:var(--soft2);border-bottom:1px solid var(--line);}
.card-h .t{display:flex;align-items:center;gap:12px;font-size:1.4rem;font-weight:600;color:var(--ink);}
.pill{display:inline-flex;align-items:center;gap:8px;padding:8px 16px;border-radius:999px;background:#DDE9FE;color:var(--ink);font-size:.9rem;}
.pill i{width:11px;height:11px;border-radius:50%;background:var(--accent);display:inline-block;}
.pill.wait{background:#E2E2E2;}
.pill.wait i{background:var(--dark);}

/* drop zone */
[data-testid="stFileUploaderDropzone"]{border:1.5px dashed var(--dark);background:#ffffff;border-radius:14px;padding:34px 20px 84px;position:relative;display:flex;flex-direction:column;align-items:center;gap:8px;text-align:center;}
[data-testid="stFileUploaderDropzoneInstructions"]{display:none;}
[data-testid="stFileUploaderDropzone"]::before{content:"Paste Image or Drag & Drop";order:0;font-size:1.4rem;font-weight:600;color:var(--ink);}
[data-testid="stFileUploaderDropzone"]::after{content:"Click the paste button or drag & drop an image here.";order:1;color:var(--muted);font-size:1rem;}

/* Upload button */
[data-testid="stFileUploaderDropzone"] button{position:absolute;bottom:34px;right:calc(50% + 6px);margin:0;width:122px;height:38px;min-height:38px;padding:0;display:flex;align-items:center;justify-content:center;background:var(--dark);color:var(--ondark);border:0;border-radius:8px;font-size:.875rem;font-weight:500;}
[data-testid="stFileUploaderDropzone"] button *{color:var(--ondark);}
[data-testid="stFileUploaderDropzone"] button:hover{background:var(--accent);color:var(--ondark);}

/* Paste button: drawn by CSS (identical to Upload); the real one sits on top, invisible */
.st-key-inputs::after{content:"📋 Paste Image";position:absolute;bottom:34px;left:calc(50% + 6px);width:122px;height:38px;display:flex;align-items:center;justify-content:center;background:var(--dark);color:var(--ondark);border-radius:8px;font-size:.875rem;font-weight:500;pointer-events:none;z-index:1;}
.st-key-inputs:has(iframe:hover)::after{background:var(--accent);}
.st-key-inputs iframe{position:absolute !important;bottom:31px;left:calc(50% - 2px);width:140px !important;height:44px !important;border:0;opacity:0;z-index:5;cursor:pointer;}

/* detect button */
.st-key-detect{margin-top:16px;width:100%;display:flex;justify-content:center;}
.st-key-detect [data-testid="stButton"]{width:35%;}
.st-key-detect button{width:100%;height:44px;border:0;border-radius:10px;background:linear-gradient(90deg,#0443F2,#53CBFB);color:var(--ondark);font-size:1.2rem;font-weight:600;box-shadow:0 4px 12px rgba(4,67,242,.25);}
.st-key-detect button p,.st-key-detect button span,.st-key-detect button div{font-size:1.1rem !important;}
.st-key-detect button:hover{filter:brightness(1.08);color:var(--ondark);}
.st-key-detect button:disabled{opacity:.45;color:var(--ondark);background:linear-gradient(90deg,#0443F2,#53CBFB);}

/* results */
[data-testid="stImage"]{display:flex;justify-content:center;}
[data-testid="stImage"] img{border-radius:10px;border:1px solid var(--line);max-height:300px;width:auto;object-fit:contain;}
/* remove the fullscreen / zoom button on the image */
[data-testid="stElementToolbar"],[data-testid="stImage"] button,button[title="View fullscreen"]{display:none !important;}
.verdict{border:1px solid var(--line);border-left:6px solid var(--dark);border-radius:12px;padding:18px 26px 22px;background:#ffffff;margin-top:20px;}
.verdict.real{border-left-color:var(--accent);}
.verdict .lab{font-size:1.2rem;color:var(--muted);}
.verdict .v{font-size:2.5rem;font-weight:800;letter-spacing:.5px;color:var(--dark);line-height:1.15;}
.verdict.real .v{color:#1FA6DB;}
.verdict .p{display:flex;align-items:baseline;gap:14px;margin-top:4px;}
.verdict .p b{font-size:3.8rem;line-height:1.1;color:var(--ink);}
.verdict .p span{color:var(--muted);font-size:1.3rem;}
.bar{height:14px;border-radius:8px;background:var(--soft2);overflow:hidden;margin-top:12px;}
.bar i{display:block;height:100%;border-radius:8px;background:linear-gradient(90deg,#53CBFB,#0443F2);}
.verdict.real .bar i{background:linear-gradient(90deg,#A9E5FD,#53CBFB);}
.stats{display:flex;border:1px solid var(--line);border-radius:12px;padding:16px 22px;margin-top:18px;background:#ffffff;}
.stat{display:flex;align-items:center;gap:14px;flex:1;}
.stat+.stat{border-left:1px solid var(--line);padding-left:22px;}
.stat small{display:block;color:var(--muted);font-size:.9rem;}
.stat b{font-size:1.15rem;color:var(--ink);}
.empty{border:1px dashed var(--dark);border-radius:12px;padding:70px 20px;text-align:center;color:var(--muted);margin-top:8px;background:#ffffff;}
.foot{color:var(--muted);font-size:.85rem;margin-top:14px;text-align:center;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ icons
def svg(inner, size=26, color="#0443F2", fill="none"):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="{fill}" stroke="{color}" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{inner}</svg>')

SHIELD = '<path d="M12 2l8 3v6c0 5-3.4 9.4-8 11-4.6-1.6-8-6-8-11V5z"/>'
I_BRAND = svg(
    '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/>'
    '<circle cx="12" cy="12" r="3.5"/>'
    '<circle cx="12" cy="12" r="1" fill="currentColor"/>',
    46, color="#FFFFFF"
)
I_SEARCH = svg('<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/>', 28)
I_CHART = svg('<rect x="3" y="12" width="4" height="9" rx="1"/><rect x="10" y="6" width="4" height="15" rx="1"/>'
              '<rect x="17" y="3" width="4" height="18" rx="1"/>', 28, fill="#53CBFB")
I_IMAGE = svg('<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="1.6"/>'
              '<path d="M4 18l5-5 4 4 3-3 4 4"/>', 34)
I_CHECK = svg(SHIELD + '<path d="M8.5 12l2.5 2.5L16 9.5"/>', 34)
I_CLOCK = svg('<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>', 34)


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


TOPBAR = (f'<div class="topbar"><div class="brand">{I_BRAND}<div class="name">Lens <span>AI</span></div>'
          f'<div class="sub">AI-Image Detector</div></div></div>')

st.markdown(TOPBAR, unsafe_allow_html=True)

# ------------------------------------------------------------------ layout
left, right = st.columns(2, gap="large")

with left:
    with st.container(key="left_card"):
        st.markdown(card_header(I_SEARCH, "Inspection Zone"), unsafe_allow_html=True)
        with st.container(key="inputs"):
            up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
            paste = pbutton("📋 Paste Image", background_color="#0443F2",
                            hover_background_color="#53CBFB", text_color="#FFFFFF")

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
            st.session_state["result"] = None

        detect = st.button("Scan Image", key="detect", disabled=st.session_state.get("img") is None)

        if detect and st.session_state.get("img") is not None:
            t0 = time.perf_counter()
            with st.spinner("Analyzing..."):
                p = predict(st.session_state["img"])
            st.session_state["result"] = {"p": p, "secs": time.perf_counter() - t0}

with right:
    with st.container(key="right_card"):
        img, res = st.session_state.get("img"), st.session_state.get("result")
        if res:
            pill = '<span class="pill"><i></i>Analysis Complete</span>'
        elif img is not None:
            pill = '<span class="pill"><i></i>Ready to analyze</span>'
        else:
            pill = '<span class="pill wait"><i></i>Waiting for image</span>'
        st.markdown(card_header(I_CHART, "Diagnostic Results", pill), unsafe_allow_html=True)
        if img is None:
            st.markdown('<div class="empty">Upload or paste an image, then click <b>Scan Image</b>.</div>',
                        unsafe_allow_html=True)
        else:
            st.image(img, width=320)
            if res:
                st.markdown(verdict_html(res["p"]) + stats_html(res["p"], res["secs"]), unsafe_allow_html=True)
            else:
                st.markdown('<div class="empty">Click <b>Scan Image</b> to analyze this image.</div>',
                            unsafe_allow_html=True)
        st.markdown('<div class="foot">Results are indicators of likely AI generation, not proof.</div>',
                    unsafe_allow_html=True)
