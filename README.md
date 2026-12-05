<div align="center">

<img src="images/banner.jpeg" alt="Object detection banner" width="100%"/>

# 🎯 Object Tracking App

**Detect and track moving objects in videos in real time using OpenCV background subtraction, wrapped in a modern Streamlit interface.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-MOG2-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)

</div>

---

## 📌 Overview

This project is an interactive web application that detects moving objects in uploaded videos. It uses OpenCV's **MOG2 (Mixture of Gaussians)** background subtractor to separate moving foreground objects from the static scene, then draws bounding boxes around every significant moving object.

The app shows two live views side by side:

| Masked Video | Tracked Video |
|:---:|:---:|
| The binary foreground mask produced by the background subtractor | The original frame with green bounding boxes around detected objects |

It is well suited to scenarios such as people-flow analysis, employee or visitor movement monitoring, and general surveillance-style footage where the camera is static.

## 🖼️ Demo

<div align="center">

<img src="images/app-demo.png" alt="App interface showing the masked and tracked videos side by side" width="100%"/>

<sub><b>The app interface:</b> foreground mask (left) and tracked objects (right), rendered frame by frame.</sub>

</div>

<br/>

<div align="center">

<img src="images/tracking-result.png" alt="Tracked frame with green bounding boxes around people" width="70%"/>

<sub><b>A tracked frame:</b> each moving person or group is enclosed in a green bounding box.</sub>

</div>

## ✨ Features

- **Video upload** — supports `MP4`, `AVI`, and `MOV` files.
- **Real-time processing** — frames are processed and displayed one by one as the video is read.
- **Background subtraction** — OpenCV `createBackgroundSubtractorMOG2()` isolates moving objects.
- **Noise filtering** — contours smaller than 500 px² are ignored, so small specks are not reported as objects.
- **Side-by-side visualization** — compare the raw foreground mask with the final tracked output.
- **Modern UI** — dark glassmorphism-style interface built with custom CSS on top of Streamlit.

## ⚙️ How It Works

```mermaid
flowchart LR
    A[Upload video] --> B[Read frame]
    B --> C[MOG2 background subtraction]
    C --> D[Foreground mask]
    D --> E[Find external contours]
    E --> F{Area > 500 px²?}
    F -- Yes --> G[Draw bounding box]
    F -- No --> H[Ignore as noise]
    G --> I[Display mask + tracked frame]
    H --> I
    I --> B
```

1. The uploaded video is saved to a temporary file and opened with `cv2.VideoCapture`.
2. Each frame is passed to the MOG2 subtractor, which returns a foreground mask.
3. `cv2.findContours` extracts the outlines of the white regions in the mask.
4. Contours larger than 500 px² get a green bounding box on the original frame.
5. The mask and the annotated frame (converted from BGR to RGB) are rendered live in two columns.

## 📁 Project Structure

```
OT_app/
├── app.py                  # Streamlit application
├── Object_tracking.ipynb   # Step-by-step object tracking notebook
├── opencv_.ipynb           # OpenCV fundamentals notebook
├── requirements.txt        # Python dependencies
├── images/                 # README assets
│   ├── banner.jpeg
│   ├── app-demo.png
│   └── tracking-result.png
└── README.md
```

## 🚀 Installation

**1. Clone the repository**

```bash
git clone <repository-url>
cd OT_app
```

**2. (Optional) Create a virtual environment**

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

## ▶️ Usage

1. Start the app:

   ```bash
   streamlit run app.py
   ```

2. Open the URL shown in the terminal (usually <http://localhost:8501>).
3. Upload a video (`mp4`, `avi`, or `mov`).
4. Watch the foreground mask and the tracked objects update live.
5. Click the fullscreen icon on either view to enlarge it.

> 💡 **Tip:** for best results use footage from a **static camera**. MOG2 learns the background over the first frames, so a moving camera will cause the whole scene to be flagged as foreground.

## 📓 Notebooks

| Notebook | Description |
|---|---|
| `Object_tracking.ipynb` | Builds the detection pipeline step by step: sampling random frames, estimating the background with the **median** frame, `absdiff`, Gaussian blur, **Otsu** thresholding, contour detection and bounding boxes. It finishes with the MOG2 approach used in the app. |
| `opencv_.ipynb` | OpenCV fundamentals: reading images and video, color-space conversion, resizing, cropping, blurring, Canny edge detection, and drawing shapes and text. |

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| [Streamlit](https://streamlit.io/) | Web application framework and UI |
| [OpenCV](https://opencv.org/) (`opencv-python-headless`) | Video decoding, background subtraction, contours, drawing |
| [NumPy](https://numpy.org/) | Array and numerical operations |
| [Matplotlib](https://matplotlib.org/) | Visualization in the notebooks |

## ⚠️ Limitations & Future Work

- Works best with a **static camera** and reasonably stable lighting; shadows can enlarge or merge bounding boxes.
- Objects that stand still for a long time are gradually absorbed into the background and stop being detected.
- Detection is per frame: there are **no persistent object IDs** yet, and nearby objects may be merged into one box.

Planned improvements:

- [ ] Persistent object IDs (e.g. centroid tracker or SORT)
- [ ] Adjustable parameters (minimum area, box color, playback speed)
- [ ] Shadow handling and morphological noise cleanup
- [ ] Export of the processed video and detection statistics
- [ ] Deep-learning detection (e.g. YOLO) as an alternative backend

## 👤 Author

**Marwan Tamer**

Built as part of my computer vision and machine learning studies.

---

<div align="center">
<sub>If you found this project useful, consider giving it a ⭐</sub>
</div>
