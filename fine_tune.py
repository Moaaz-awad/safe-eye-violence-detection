import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.io import read_image
import torchvision.transforms as T
from torchvision import models

# ---------------- Dataset ----------------
class FramesDataset(Dataset):
    def __init__(self, root_dir, clip_len=16, transform=None):
        self.root_dir = root_dir
        self.clip_len = clip_len
        self.transform = transform
        self.samples = []
        self.labels = []

        #  تعديل الأسامي هنا
        for cls in ["Fight", "NonFight"]:
            cls_dir = os.path.join(root_dir, cls)
            label = 0 if cls == "Fight" else 1
            for video in os.listdir(cls_dir):
                video_dir = os.path.join(cls_dir, video)
                if not os.path.isdir(video_dir): 
                    continue
                frames = sorted([f for f in os.listdir(video_dir) if f.lower().endswith((".jpg",".png",".jpeg"))])
                if len(frames) >= self.clip_len:
                    self.samples.append((video_dir, frames, label))
                    self.labels.append(label)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_dir, frames, label = self.samples[idx]
        # random temporal crop
        start = torch.randint(0, len(frames)-self.clip_len+1, (1,)).item()
        selected = frames[start:start+self.clip_len]

        imgs = []
        for f in selected:
            img_path = os.path.join(video_dir, f)
            img = read_image(img_path).float() / 255.0  # [C,H,W]
            if self.transform:
                img = self.transform(img)
            imgs.append(img)
        clip = torch.stack(imgs, dim=1)  # [C,T,H,W]
        return clip, label

# ---------------- Utilities ----------------
class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, pred, target):
        logprobs = torch.log_softmax(pred, dim=-1)
        n_classes = pred.size(-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * logprobs, dim=-1))

def build_sampler(labels):
    counts = torch.bincount(torch.tensor(labels))
    class_weights = 1.0 / (counts.float() + 1e-6)
    sample_weights = class_weights[torch.tensor(labels)]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

# ---------------- Main ----------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Augmentations
    transform_train = T.Compose([
        T.RandomResizedCrop((224,224), scale=(0.8,1.0)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
        T.Normalize((0.45,0.45,0.45), (0.225,0.225,0.225))
    ])
    transform_val = T.Compose([
        T.Resize((224,224)),
        T.Normalize((0.45,0.45,0.45), (0.225,0.225,0.225))
    ])

    #  المسارات الجديدة
    train_ds = FramesDataset("dataset_frames/train", clip_len=16, transform=transform_train)
    val_ds   = FramesDataset("dataset_frames/val",   clip_len=16, transform=transform_val)

    train_sampler = build_sampler(train_ds.labels) if len(train_ds) > 0 else None
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=(train_sampler is None), sampler=train_sampler)
    val_loader   = DataLoader(val_ds, batch_size=4, shuffle=False)

    # Model
    model = models.video.mvit_v1_b(weights="KINETICS400_V1")
    in_features = model.head[1].in_features
    model.head[0] = nn.Sequential(
        model.head[0],
        nn.Dropout(p=0.3)
    )
    model.head[1] = nn.Linear(in_features, 2)
    if os.path.exists("violence_mvit.pth"):
        state = torch.load("violence_mvit.pth", map_location=device)
        model.load_state_dict(state, strict=False)
    model = model.to(device)

    for p in model.parameters():
        p.requires_grad = True

    criterion = LabelSmoothingCE(smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)

    total_epochs = 30
    warmup_epochs = 3
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs - warmup_epochs)

    best_val_acc = 0.0
    best_state = None
    patience = 5
    no_improve = 0

    for epoch in range(total_epochs):
        if epoch < warmup_epochs:
            for g in optimizer.param_groups:
                g["lr"] = (1e-5) * (epoch + 1) / warmup_epochs
        else:
            scheduler.step()

        print(f"Epoch {epoch+1}/{total_epochs} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        for phase, loader in [("train", train_loader), ("val", val_loader)]:
            model.train() if phase == "train" else model.eval()
            running_loss, running_corrects = 0.0, 0

            for inputs, labels in loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels)

            epoch_loss = running_loss / len(loader.dataset)
            epoch_acc = (running_corrects.double() / len(loader.dataset)).item()
            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            if phase == "val":
                if epoch_acc > best_val_acc:
                    best_val_acc = epoch_acc
                    best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                    torch.save(best_state, "violence_mvit_best.pth")
                    print("Saved new best weights: violence_mvit_best.pth")
                    no_improve = 0
                else:
                    no_improve += 1

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1} (no val improvement for {patience} epochs).")
            break

    torch.save(model.state_dict(), "violence_mvit_last.pth")
    print(f"Training done. Best Val Acc: {best_val_acc:.4f}. Saved best and last weights.")
if __name__ == "__main__":
    main()