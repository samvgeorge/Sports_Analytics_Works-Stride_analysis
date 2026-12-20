# Football Stride Rate Analysis Pipeline

A computer vision pipeline that processes soccer match video to detect, track, and analyze players. It estimates per-player gait metrics (stride rate in steps/min, speed in km/h, distance), assigns players to teams from jersey appearance, maps positions onto a soccer pitch via perspective transformation, and produces annotated output videos plus per-frame stride-rate fluctuation plots.

## What the pipeline does

Given an input match video, the pipeline:

1. Detects players, goalkeepers, referees, and the ball in each frame using Roboflow/Inference object-detection models.
2. Tracks entities across frames with ByteTrack multi-object tracking.
3. Extracts player jersey crops and fits a team classifier (SiglipVisionModel features + UMAP dimensionality reduction + KMeans clustering, 2 teams).
4. Assigns each tracked player to a team and resolves goalkeeper team membership by proximity to team centroids.
5. Computes gait metrics (stride rate, speed, distance) per player with a sliding-window estimator.
6. Detects field keypoints and computes a homography to map frame coordinates to pitch coordinates.
7. Draws per-frame annotations: team-colored ellipses, tracker-ID labels, a stride-rate stats overlay, and a bottom-center radar/tactical pitch overlay.
8. Saves a per-frame stride-rate fluctuation plot (PNG) and compiles them into a visualization video.
9. Writes an annotated output video.

## Key features (implemented across the scripts)

- Player / ball / goalkeeper / referee detection via Roboflow Inference models (`model/`)
- ByteTrack multi-object tracking with consistent tracker IDs
- Team classification from jersey crops (`team_classifier/`) using `google/siglip-base-patch16-224`, UMAP, and KMeans (`n_clusters=2`)
- Player crop extraction for classifier fitting (`team_preprocessor/`)
- Goalkeeper team-ID resolution by nearest team centroid (`Goalkeeper_resolver/`)
- Gait metrics estimation: stride rate (steps/min, clamped 10–200), speed (km/h), distance (`player_motion_estimator/`)
- Soccer pitch configuration with vertices, edges, labels, colors (`PitchConfig/`)
- Perspective transformation from image to pitch coordinates via OpenCV homography (`Persepctive_Transformer/`)
- Pitch drawing and point rendering (`PitchAnnotators/`)
- Per-frame stats overlay and radar/tactical pitch overlay (`overlay_estimator/`)
- Per-frame stride-rate fluctuation plots saved as PNG (`visual_aid/`)
- Frame-sequence to video conversion (`utility/`)
- Three entry points:
  - `main.py` — script entry point (hardcoded input/output paths)
  - `main_with_ui.py` — PyQt5 desktop GUI (select video, choose cuda/cpu, process, play/pause/stop)
  - `ApiReady.py` — FastAPI multithreaded API (endpoints + WebSocket progress)

## Repository structure

| Path | Role |
|------|------|
| `main.py` | Script entry point. Processes `input_videos/121364_0.mp4` → `output_videos/test.mp4` + `test_VIS.mp4`, writing per-frame plots to `frames/`. All paths and settings are hardcoded. |
| `main_with_ui.py` | PyQt5 GUI (`Soccer Analytics Processor`). Select a video, pick `cuda`/`cpu`, run processing on a background thread, and play/pause/stop the output and visualization videos. |
| `ApiReady.py` | FastAPI + uvicorn multithreaded API. Accepts video-analysis jobs, runs detection/tracking/metrics/rendering in separate threads, and serves job status, results, video files, and WebSocket progress. |
| `weights.py` | One-off utility to download ONNX model weights from a Roboflow workspace/project (`idunno` / `stride-rate`, version 5). Contains a hardcoded API key. |
| `test.py` | Standalone helper: converts PNG frames in `frames/` into `output_video.mp4` (OpenCV `VideoWriter`). Not imported by any other script. |
| `testp.py` | Near-duplicate PyQt5 GUI of `main_with_ui.py` using VLC playback instead of `QtMultimedia`. Not imported by any other script. |
| `model/__init__.py`, `model/project.py` | `player()` and `field()` model loaders via Roboflow `inference.get_model`; model IDs `stride-rate/4` and `football-field-detection-f07vi/15`. Reads `ROBOFLOW_API_KEY` from env (`.env`). |
| `team_classifier/team.py` | `TeamClassifier`: Siglip feature extractor + UMAP + KMeans team clustering. |
| `team_preprocessor/extractor.py` | `extract_crops()`: samples frames at a stride and extracts player jersey crops for classifier fitting. |
| `utility/box_estimator.py` | `get_center_of_boxes()` and distance helpers. |
| `utility/video_configurator.py` | `frames_to_video_generator()`: builds a video from a folder of PNG/JPG frames. |
| `visual_aid/visual_aids.py`, `visual_aid/id_manager.py` | `plot_stride_rate_fluctuations()` (per-frame PNG plots) and `Tracker_Id_Manager` (tracker-ID mapping). |
| `overlay_estimator/overlay.py` | `create_stats_overlay()` (top-right per-player stride-rate box) and `radar_pitch_overlay()` (bottom-center tactical pitch). |
| `PitchConfig/config.py` | `SoccerPitchConfiguration` dataclass: pitch dimensions, vertices, edges, labels, colors. |
| `player_motion_estimator/estimator.py` | `GaitMetricsEstimator`: sliding-window stride rate / speed / distance estimation. |
| `Goalkeeper_resolver/resolve.py` | `resolve_goalkeepers_team_id()`: nearest-centroid goalkeeper team assignment. |
| `Persepctive_Transformer/view.py` | `ViewTransformer`: OpenCV homography-based image→pitch coordinate transform. |
| `PitchAnnotators/pitch.py` | `draw_pitch()`, `draw_points_on_pitch()`, and related pitch drawing used by the radar overlay. |
| `input_videos/` | Sample match videos (e.g. `121364_0.mp4`, the default input for `main.py`). |
| `output_videos/` | Generated annotated outputs (e.g. `test.mp4`). |
| `frames/` | Per-frame stride-rate fluctuation PNGs generated during processing. |
| `test_VIS.mp4` | Demo visualization video produced by the pipeline (frame plots compiled to video). |
| `output_video.mp4` | Demo annotated output video at repository root. |
| `uploads/` | Uploaded/processed videos from API or GUI runs. |
| `Resume/` | Auxiliary directory (not part of the pipeline). |
| `.env` | `ROBOFLOW_API_KEY` (ignored by git). |
| `LICENSE` | MIT License. |
| `.gitignore` | Ignores `.env` only. |
| `.gitattributes` | Marks `*.mp4` as Git LFS (`filter=lfs diff=lfs merge=lfs -text`). |

## Tech stack / dependencies

Extracted directly from the imports across the `.py` files:

- `supervision` — video frames, detections, annotators, VideoSink, KeyPoints
- `numpy` — arrays and keypoint math
- `opencv-python` (`cv2`) — homography, pitch drawing, image I/O, video writing
- `tqdm` — progress bars
- `PyQt5` — desktop GUI (`main_with_ui.py`, `testp.py`)
- `fastapi`, `uvicorn`, `pydantic` — REST API (`ApiReady.py`)
- `roboflow`, `inference` — Roboflow model access/download (`weights.py`, `model/project.py`)
- `python-dotenv` — load `ROBOFLOW_API_KEY` from `.env` (`model/project.py`)
- `torch` — Siglip inference (`team_classifier/team.py`)
- `umap-learn` (`umap`) — dimensionality reduction (`team_classifier/team.py`)
- `scikit-learn` (`sklearn.cluster.KMeans`) — team clustering (`team_classifier/team.py`)
- `transformers` (`AutoProcessor`, `SiglipVisionModel`) — jersey feature encoder (`team_classifier/team.py`)
- `matplotlib`, `pandas` — stride-rate fluctuation plots (`visual_aid/visual_aids.py`)
- `sports-config` (`sports.configs.soccer`) — pitch drawing config (`PitchAnnotators/pitch.py`)

Environment variables set by the scripts:
- `ONNXRUNTIME_EXECUTION_PROVIDERS="[CUDAExecutionProvider]"`
- `TF_ENABLE_ONEDNN_OPTS="0"`
- `ROBOFLOW_API_KEY` (from `.env`; required to load the detection models)

A CUDA-capable GPU is the default target (`DEVICE = 'cuda'`); `cpu` is selectable in the GUI/API.

## Setup & Installation

Create and activate a virtual environment, then install the dependencies matching the actual imports:

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate (cmd)
.venv\Scripts\activate.bat

# Activate (Linux/macOS)
source .venv/bin/activate

# Install dependencies
pip install supervision numpy opencv-python tqdm PyQt5 fastapi uvicorn pydantic roboflow inference python-dotenv torch umap-learn scikit-learn transformers matplotlib pandas sports-config
```

Create a `.env` in the project root containing your Roboflow API key:

```
ROBOFLOW_API_KEY=your_roboflow_api_key
```

The `.env` file is git-ignored. Do not commit real API keys.

## Usage

### `main.py` (script)

All paths are hardcoded. Run:

```bash
python main.py
```

It processes `input_videos/121364_0.mp4` and writes:
- Annotated output video: `output_videos/test.mp4`
- Per-frame stride-rate plots: `frames/stride_rate_fluctuations_frame_<n>.png`
- Visualization video: `test_VIS.mp4`

There are no CLI flags; edit `main.py` to change `SOURCE_VIDEO_PATH`, `OUTPUT_VIDEO`, `OUTPUT_VIDEO_VISUALIZATION`, `IMAGE_FOLDER`, `STRIDE`, or `DEVICE`.

### `main_with_ui.py` (desktop GUI)

```bash
python main_with_ui.py
```

The window ("Soccer Analytics Processor") lets you:
1. Click **Select Video** to choose an input (`*.mp4`, `*.avi`).
2. Choose **cuda** or `cpu` from the device combo.
3. Click **Start Processing** (runs on a background thread with a progress bar and log).
4. Click **Play / Pause / Stop** to control the output and visualization videos once processing finishes.

Output file names are derived from the selected video: `<name>_output.mp4` and `<name>_visualization.mp4` next to the source.

### `ApiReady.py` (REST API)

```bash
python ApiReady.py
```

Starts uvicorn on `0.0.0.0:8000` (`uvicorn.run("soccer_analytics_api:app", host="0.0.0.0", port=8000, reload=True)`).

Endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check: `{"message": "Soccer Analytics API is running"}` |
| `/api/analyze` | POST | Submit a video-analysis job. Body: `{"video_path": str, "output_name": str (optional), "confidence": float = 0.3, "stride": int = 30}`. Returns a `job_id`. |
| `/api/status/{job_id}` | GET | Job status and progress (`status`, `progress`, `message`). |
| `/api/result/{job_id}` | GET | Completed job result: `video_url`, `visualization_url`, `metrics`. |
| `/api/video/{job_id}` | GET | Download the annotated output video (`FileResponse`). |
| `/api/visualization/{job_id}` | GET | Download the visualization video (`FileResponse`). |
| `/api/metrics/{job_id}` | GET | Job metrics (tracks + player data). |
| `/ws/progress/{job_id}` | WebSocket | Stream job status/progress updates (every second). |

Processing runs in background threads (frame reader → detection → tracking → metrics → rendering → video writer), and job state is kept in memory (`active_jobs`).

## Output / Demo

- `test_VIS.mp4` — Demo visualization video at the repository root. Produced by compiling the per-frame stride-rate fluctuation PNGs (written to `frames/`) into a video via `frames_to_video_generator`. Reflects the per-player stride-rate-over-time plots.
- `output_video.mp4` — Demo annotated output video at the repository root (16 MB). The pipeline's `main.py` writes its annotated output to `output_videos/test.mp4` (80 MB); `output_video.mp4`/`test.mp4` are generated sample outputs. The GUI/API write `<name>_output.mp4` and `<name>_visualization.mp4`.

The annotated output video contains team-colored player ellipses, tracker-ID labels, a top-right per-player stride-rate overlay, and a bottom-center radar/tactical pitch overlay mapping players, ball, and referees onto the pitch.

## License

This project is licensed under the [MIT License](LICENSE).

Copyright (c) 2024 Kevin J C
