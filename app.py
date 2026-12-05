import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import tempfile

st.set_page_config(page_title='Object Tracking', page_icon='🎯', layout='wide')

# ---------- Styling only (no logic) ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Background */
    .stApp {
        background:
            radial-gradient(900px 500px at 10% -10%, rgba(99,102,241,.25), transparent 60%),
            radial-gradient(800px 500px at 100% 0%, rgba(34,211,238,.18), transparent 60%),
            #0b0f1a;
        color: #e5e7eb;
    }

    /* Hide default chrome */
    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
    .block-container { padding-top: 2.5rem; max-width: 1200px; }

    /* Hero title */
    h1 {
        font-weight: 800 !important;
        font-size: 3rem !important;
        letter-spacing: -0.03em;
        background: linear-gradient(90deg, #818cf8 0%, #22d3ee 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: .2rem;
    }
    .subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 2rem;
    }

    /* Uploader */
    [data-testid="stFileUploader"] section {
        background: rgba(255,255,255,.04);
        border: 2px dashed rgba(129,140,248,.5);
        border-radius: 18px;
        padding: 1.6rem;
        transition: all .25s ease;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #22d3ee;
        background: rgba(34,211,238,.06);
        box-shadow: 0 0 30px rgba(34,211,238,.15);
    }
    [data-testid="stFileUploader"] label p { font-weight: 600; color: #cbd5e1; }
    [data-testid="stFileUploader"] button {
        background: linear-gradient(90deg, #6366f1, #22d3ee);
        color: white; border: none; border-radius: 10px; font-weight: 600;
    }

    /* Video cards */
    [data-testid="stColumn"] {
        background: rgba(255,255,255,.045);
        border: 1px solid rgba(255,255,255,.09);
        border-radius: 20px;
        padding: 1.2rem 1.2rem 1rem;
        box-shadow: 0 10px 40px rgba(0,0,0,.35);
        margin-top: 1.2rem;
    }
    h2 {
        font-size: 1.15rem !important;
        font-weight: 700 !important;
        color: #f1f5f9;
        padding: 0 0 .6rem 0 !important;
        border-bottom: 1px solid rgba(255,255,255,.08);
        margin-bottom: .8rem;
    }
    [data-testid="stImage"] img {
        border-radius: 14px;
        border: 1px solid rgba(255,255,255,.1);
    }
    [data-testid="stImageCaption"], figcaption { color: #94a3b8 !important; font-size: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def convert_to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


st.title('Object_tracking Project')
st.markdown(
    '<div class="subtitle">Upload a video and watch moving objects get detected in real time</div>',
    unsafe_allow_html=True,
)

video_file = st.file_uploader('Upload a video', type=['mp4', 'avi', 'mov'])


if video_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(video_file.read())
    tfile.close()

    col1, col2 = st.columns(2)

    with col1:
        st.header('Masked Video')
        stfram1 = st.empty()

    with col2:
        st.header('Tracked Video')
        stfram2 = st.empty()

    captures = cv2.VideoCapture(tfile.name)

    background_subtract = cv2.createBackgroundSubtractorMOG2()
    while captures.isOpened():
        ret, frame = captures.read()
        if not ret:
            break
        fg_mask = background_subtract.apply(frame)
        (countours, _) = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for co in countours:
            if cv2.contourArea(co) > 500:
                x, y, w, h = cv2.boundingRect(co)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        stfram1.image(fg_mask, caption='Foreground Mask')
        stfram2.image(convert_to_rgb(frame), caption='Tracked Objects')
    captures.release()