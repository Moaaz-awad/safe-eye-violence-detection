# Safe Eye - Violence & Suspicious Behavior Detection Model

A real-time violence and suspicious-behavior detection deep learning model for surveillance video, built as my contribution to **Safe Eye**, a team graduation project at the Faculty of Engineering, Mansoura University (January 2026).

Safe Eye is a multi-model surveillance system in which AI models analyze one live IP camera stream in parallel, with a central arbitration layer that ranks events by priority (Fire > Violence > Suspicious) and suppresses duplicate alerts. This repository contains the violence / suspicious-behavior detection model I designed, trained, and integrated. In the running system its output appears as a single "Violence / Suspicious Behavior" status on the live overlay.

## Model

- **Architecture:** MViT (Multiscale Vision Transformer, `mvit_v1_b`), spatio-temporal attention over 16-frame clips
- **Framework:** PyTorch + TorchVision
- **Pre-training:** Kinetics-400 (400 human action classes)
- **Fine-tuning:** transfer learning with a custom classification head, adapted from 400 classes to 2 (Fight / NonFight), retrained on the RWF-2000 surveillance fight dataset
- **Best validation accuracy: 87.8%**

```python
model = models.video.mvit_v1_b(weights="KINETICS400_V1")
in_features = model.head[1].in_features
model.head[1] = nn.Linear(in_features, 2)
```

## Repository contents

| File | What it does |
| --- | --- |
| `extract_frames.py` | Extracts every 5th frame from dataset videos (train/val, Fight/NonFight), resized to 224x224, into `dataset_frames/` |
| `fine_tune.py` | Full training pipeline: dataset of 16-frame clips, augmentation, fine-tuning, checkpointing |
| `realtime_camera.py` | Live camera inference: rolling 16-frame buffer, classifies each clip as Fight / NonFight and overlays the result |

## Training pipeline (`fine_tune.py`)

- Dataset: 16-frame clips with random temporal cropping; `WeightedRandomSampler` for class balance
- Augmentation: random resized crop, horizontal flip, rotation (10 deg), color jitter
- Regularization: label smoothing (0.1), dropout (p=0.3) in the classification head, weight decay (1e-4), gradient clipping (1.0)
- Optimizer: AdamW (lr 1e-5) with 3-epoch warmup, then cosine annealing over 30 epochs
- Early stopping (patience 5); best weights saved to `violence_mvit_best.pth`

## Real-time inference (`realtime_camera.py`)

- Rolling buffer of 16 frames (`deque(maxlen=16)`) from the camera
- Per-frame preprocessing: resize 224x224, normalize, stack to `[C, T, H, W]`
- Runs on GPU when available, otherwise CPU; overlays the prediction on the live feed

## Training journey

| Attempt | Dataset | Size | Epochs | Result |
| --- | --- | --- | --- | --- |
| 1 | fightdetectionsurv-dataset | ~0.6 GB | 5 | Train ~96%, validation stuck at ~50% - strong overfitting |
| 2 | Surveillance dataset | ~5 GB | 19 (early stop) | Validation improved to 70.0% after adding a cosine LR scheduler |
| 3 | RWF-2000 | ~12 GB | 7 (early stop) | **Best validation accuracy: 87.8%** (train 93.1%) |

## Demo videos

Screen recordings of the model running on real test footage, with live overlay alerts:

- [Violence Detection - Real Test 1](https://youtu.be/3Vl34ZIPICY)
- [Violence Detection - Real Test 2](https://youtu.be/wagVUgNczTQ)
- [Violence Detection - Real Test 3](https://youtu.be/6zn5qQlQNr0)

## Integration context (team system)

Within Safe Eye, confirmed events (with camera ID and timestamp) flow into a backend that logs them, updates a React + WebSocket dashboard in real time, and routes alerts. The fire-detection model, the backend, and the dashboard were built by other team members.
