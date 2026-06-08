# Dependency Audit

This project is a monorepo with three Python dependency surfaces:

- Backend API: `backend/app/**`
- MuseTalk engine: `avatar_engines/MuseTalk/**`
- LivePortrait engine: `avatar_engines/LivePortrait/**`

The backend can use one production venv from `requirements.txt`. The avatar engines should remain in their existing isolated venvs because their upstream pins conflict: MuseTalk pins `numpy==1.23.5`, while LivePortrait pins `numpy==1.26.4`.

## Backend Runtime Requirements

These are the direct backend dependencies kept in `backend/requirements.txt`.

| Package | Pin | Source |
| --- | --- | --- |
| `fastapi` | `0.136.3` | `backend/app/main.py`, `backend/app/api/*.py`, `backend/app/services/realtime_pipeline.py` |
| `openai` | `2.14.0` | `backend/app/core/openai_client.py` |
| `pydantic` | `2.13.4` | `backend/app/schemas/*.py`, `backend/app/core/config.py` |
| `pydantic-settings` | `2.14.1` | `backend/app/core/config.py` |
| `python-dotenv` | `1.2.2` | Required by `pydantic-settings` for `env_file=".env"` loading in `backend/app/core/config.py` |
| `uvicorn` | `0.49.0` | ASGI server used to run `backend/app/main.py` |
| `websockets` | `15.0.1` | WebSocket server protocol for `backend/app/api/websocket.py` under Uvicorn |

Backend transitive packages intentionally removed from `backend/requirements.txt`: `annotated-doc`, `annotated-types`, `anyio`, `certifi`, `click`, `distro`, `exceptiongroup`, `h11`, `httpcore`, `httpx`, `idna`, `jiter`, `pydantic_core`, `sniffio`, `starlette`, `tqdm`, `typing-inspection`, `typing_extensions`. Pip resolves these from the pinned direct dependencies.

## Avatar Engine Direct Dependencies

MuseTalk direct runtime imports found in project files:

- `torch`, `torchvision`: model inference/training modules under `avatar_engines/MuseTalk/musetalk/**`, `scripts/inference.py`, `scripts/realtime_inference.py`, `lumatalk_worker.py`
- `diffusers`: `musetalk/models/*.py`, `musetalk/utils/training_utils.py`, `train.py`
- `accelerate`: `train.py`
- `numpy`: many MuseTalk modules
- `tensorflow`, `tensorboard`: upstream MuseTalk requirements for training/logging
- `opencv-python` via `cv2`: preprocessing, inference, blending, face detection
- `soundfile`: `musetalk/whisper/audio2feature.py`
- `transformers`: `lumatalk_worker.py`, `scripts/*.py`, `musetalk/utils/audio_processor.py`, `musetalk/whisper/whisper/tokenizer.py`
- `huggingface-hub`, `gdown`, `requests`: `download_weights.sh`, `app.py`
- `librosa`, `scipy`: `musetalk/data/audio.py`, `musetalk/utils/audio_processor.py`
- `einops`: model/audio utils
- `gradio`: `app.py`
- `imageio`, `moviepy`, `ffmpeg-python`, `omegaconf`, `tqdm`, `pillow`: app/inference utilities
- `mmpose`, `mmdet`, `mmengine`, `mmcv`: DWPose preprocessing in `musetalk/utils/preprocessing.py`, `scripts/preprocess.py`
- Missing or optional from current env: `decord` is imported by dataset/preprocess code; `more-itertools` is imported by bundled Whisper normalizer; `lws` is only needed if `HParams.use_lws=True`; `bitsandbytes` is only needed for 8-bit Adam training.

LivePortrait direct runtime imports found in project files:

- `torch`, `torchvision`: model modules, XPose, landmark runners
- `onnxruntime-gpu`, `onnx`: vendored insightface model zoo
- `numpy`, `pyyaml`, `opencv-python`, `scipy`, `imageio`, `tqdm`, `rich`, `ffmpeg-python`, `scikit-image`, `albumentations`, `matplotlib`, `imageio-ffmpeg`, `tyro`, `gradio`, `pykalman`, `pillow`, `requests`
- `lmdb`: listed upstream; no direct import found in project-owned files during scan
- Optional/dev imports: `ipdb` appears inside debugging branches; `mxnet` appears in `src/utils/dependencies/insightface/data/rec_builder.py`
- Compiled extension: `MultiScaleDeformableAttention` is imported by XPose and must be built from `avatar_engines/LivePortrait/src/utils/dependencies/XPose/models/UniPose/ops/setup.py`.

## OS-Level Dependencies

Do not add these to `requirements.txt`; install them on Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libgl1 libglib2.0-0 build-essential git curl
```

GPU installs also need a compatible NVIDIA driver/CUDA runtime for the pinned PyTorch and ONNX Runtime GPU stacks.

## Install

Backend API on a new Ubuntu machine:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Avatar engines should be installed separately:

```bash
python3 -m venv avatar_engines/.venv_musetalk
source avatar_engines/.venv_musetalk/bin/activate
pip install -r avatar_engines/MuseTalk/requirements.txt

python3 -m venv avatar_engines/.venv_liveportrait
source avatar_engines/.venv_liveportrait/bin/activate
pip install -r avatar_engines/LivePortrait/requirements.txt
```

For MuseTalk OpenMMLab dependencies, follow its upstream install flow with `mim` because `mmcv/mmdet/mmpose` wheels are CUDA/PyTorch-sensitive.
