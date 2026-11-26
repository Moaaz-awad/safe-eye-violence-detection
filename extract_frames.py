import os
import cv2

# مسارات الإدخال والإخراج
INPUT_ROOT = "dataset"          # جواها train/val/Fight, NonFight
OUTPUT_ROOT = "dataset_frames"  # هنا هيتحفظ الفريمات
RESIZE_TO = (224, 224)          # مقاس مناسب للـ MViT
FRAME_STEP = 5                  # خد كل 5 فريم بس (قلل/زود حسب احتياجك)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def extract_frames(video_path, out_dir, resize_to=(224,224), step=5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[WARN] Can't open {video_path}")
        return 0

    ensure_dir(out_dir)
    count, saved = 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        count += 1
        if count % step != 0:   # خد كل N‑th frame
            continue
        if resize_to:
            frame = cv2.resize(frame, resize_to)
        out_path = os.path.join(out_dir, f"frame_{saved+1:06d}.jpg")
        cv2.imwrite(out_path, frame)
        saved += 1
    cap.release()
    return saved

def process_split(split):
    for cls in ["Fight", "NonFight"]:
        in_dir = os.path.join(INPUT_ROOT, split, cls)
        if not os.path.isdir(in_dir):
            continue
        out_base = os.path.join(OUTPUT_ROOT, split, cls)
        ensure_dir(out_base)

        for vid in os.listdir(in_dir):
            if not vid.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                continue
            video_path = os.path.join(in_dir, vid)
            video_name = os.path.splitext(vid)[0]
            out_dir = os.path.join(out_base, video_name)
            if os.path.exists(out_dir) and len(os.listdir(out_dir)) > 0:
                print(f"[SKIP] Already extracted {video_name}")
                continue
            frames = extract_frames(video_path, out_dir, RESIZE_TO, FRAME_STEP)
            print(f"[OK] {split}/{cls}/{vid} -> {frames} frames")

def main():
    for split in ["train", "val"]:
        process_split(split)
    print("✅ Extraction finished")

if __name__ == "__main__":
    main()