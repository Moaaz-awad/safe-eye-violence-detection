import cv2
import torch
import torchvision.transforms as T
from collections import deque
from torchvision import models
import torch.nn as nn

# Select device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load your fine-tuned MViT model
print("Loading fine-tuned model...")
model = models.video.mvit_v1_b(weights=None)  # نبدأ من نفس الـ architecture
in_features = model.head[1].in_features
model.head[1] = nn.Linear(in_features, 2)     # 2 classes: Fight / NonFight

# Load trained weights
state = torch.load("violence_mvit_best.pth", map_location=torch.device(device))
model.load_state_dict(state, strict=False)
model = model.eval().to(device)
print("✅ Model loaded successfully")

# Class names (consistent with training)
class_names = ["Fight", "NonFight"]

# Define transforms (for single frames)
frame_transform = T.Compose([
    T.Resize((224,224)),
    T.ConvertImageDtype(torch.float32),
    T.Normalize((0.45, 0.45, 0.45), (0.225, 0.225, 0.225)),
])

# Open webcam
cap = cv2.VideoCapture(0)

# Buffer to collect frames (16 frames per clip)
frames_buffer = deque(maxlen=16)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert BGR (OpenCV) to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert to tensor [C,H,W]
    frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1)
    frames_buffer.append(frame_tensor)

    # Once we have 16 frames, run inference
    if len(frames_buffer) == 16:
        processed_frames = []
        for t in range(16):
            f = frames_buffer[t]
            f = frame_transform(f)
            processed_frames.append(f)

        video_tensor = torch.stack(processed_frames, dim=1)  # [C,T,H,W]
        video_tensor = video_tensor.unsqueeze(0).to(device)  # [B,C,T,H,W]

        with torch.no_grad():
            preds = model(video_tensor)
            class_idx = preds.argmax(dim=1).item()
            display_label = class_names[class_idx]

        # Draw label on frame
        color = (0, 0, 255) if display_label == "Fight" else (0, 255, 0)
        cv2.putText(frame, display_label, (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    # Show webcam feed
    cv2.imshow("Violence Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()