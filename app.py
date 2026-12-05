import os
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import streamlit as st

st.set_page_config(page_title='Object Tracking', page_icon='🎯', layout='wide')

# ---------- Styling only (no logic) ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp {
        background:
            radial-gradient(900px 500px at 10% -10%, rgba(99,102,241,.25), transparent 60%),
            radial-gradient(800px 500px at 100% 0%, rgba(34,211,238,.18), transparent 60%),
            #0b0f1a;
        color: #e5e7eb;
    }

    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
    .block-container { padding-top: 2.5rem; max-width: 1200px; }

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
    video { border-radius: 14px; border: 1px solid rgba(255,255,255,.1); }
    </style>
    """,
    unsafe_allow_html=True,
)


def to_browser_mp4(src, dst):
    """Re-encode to H.264 so the browser can play the video."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg, '-y', '-loglevel', 'error', '-i', src,
         '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
         '-vcodec', 'libx264', '-pix_fmt', 'yuv420p',
         '-movflags', '+faststart', dst],
        check=True,
    )


@st.cache_data(show_spinner=False)
def process_video(video_bytes):
    workdir = tempfile.mkdtemp()
    src = os.path.join(workdir, 'input_video')
    with open(src, 'wb') as f:
        f.write(video_bytes)

    captures = cv2.VideoCapture(src)
    fps = captures.get(cv2.CAP_PROP_FPS) or 25
    width = int(captures.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(captures.get(cv2.CAP_PROP_FRAME_HEIGHT))

    raw_mask = os.path.join(workdir, 'mask_raw.mp4')
    raw_tracked = os.path.join(workdir, 'tracked_raw.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    mask_writer = cv2.VideoWriter(raw_mask, fourcc, fps, (width, height))
    tracked_writer = cv2.VideoWriter(raw_tracked, fourcc, fps, (width, height))

    background_subtract = cv2.createBackgroundSubtractorMOG2()
    while captures.isOpened():
        ret, frame = captures.read()
        if not ret:
            break
        fg_mask = background_subtract.apply(frame)
        (countours, _) = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask_bgr = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
        count = 0
        for co in countours:
            if cv2.contourArea(co) > 500:
                x, y, w, h = cv2.boundingRect(co)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.rectangle(mask_bgr, (x, y), (x + w, y + h), (255, 255, 255), 2)
                count += 1
        cv2.putText(frame, f'Objects: {count}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        mask_writer.write(mask_bgr)
        tracked_writer.write(frame)
    captures.release()
    mask_writer.release()
    tracked_writer.release()

    out_mask = os.path.join(workdir, 'mask.mp4')
    out_tracked = os.path.join(workdir, 'tracked.mp4')
    to_browser_mp4(raw_mask, out_mask)
    to_browser_mp4(raw_tracked, out_tracked)

    with open(out_mask, 'rb') as f:
        mask_bytes = f.read()
    with open(out_tracked, 'rb') as f:
        tracked_bytes = f.read()
    return mask_bytes, tracked_bytes


st.title('Object_tracking Project')
st.markdown(
    '<div class="subtitle">Upload a video and watch moving objects get detected in real time</div>',
    unsafe_allow_html=True,
)

video_file = st.file_uploader('Upload a video', type=['mp4', 'avi', 'mov'])

if video_file is not None:
    with st.spinner('Processing video... this may take a moment'):
        mask_video, tracked_video = process_video(video_file.getvalue())

    col1, col2 = st.columns(2)

    with col1:
        st.header('Masked Video')
        st.video(mask_video)

    with col2:
        st.header('Tracked Video')
        st.video(tracked_video)