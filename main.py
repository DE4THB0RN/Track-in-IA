# =========================================================
# 1️ Instalação das dependências
# =========================================================
!pip install -q segmentation-models-pytorch albumentations==1.4.3 kaggle tqdm opencv-python matplotlib

import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# =========================================================
# 2️ Configurar o acesso ao Kaggle (suba seu kaggle.json)
# =========================================================
from google.colab import files
files.upload()  # Faça upload do arquivo kaggle.json

!mkdir -p ~/.kaggle
!mv kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# =========================================================
# 3️ Baixar o dataset LandCover.ai
# =========================================================
!kaggle datasets download -d adrianboguszewski/landcoverai
!unzip -q landcoverai.zip -d landcoverai

# =========================================================
# 4️ Dataset personalizado (SEM SATURAÇÃO)
# =========================================================
class LandCoverDataset(Dataset):
    def _init_(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.images = sorted(os.listdir(image_dir))
        self.masks = sorted(os.listdir(mask_dir))
        self.transform = transform

    def _len_(self):
        return len(self.images)

    def _getitem_(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask'].long()

        return image, mask

# =========================================================
# 5️ Transforms (augmentations)
# =========================================================
train_transform = A.Compose([
    A.RandomResizedCrop(512, 512, scale=(0.5, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.ColorJitter(
        brightness=0.2, contrast=0.2, saturation=0.5, hue=0.1, p=0.8
    ),
    A.RandomBrightnessContrast(p=0.2),
    A.Normalize(),
    ToTensorV2()
])

val_transform = A.Compose([
    A.Resize(512, 512),
    A.ColorJitter(
        brightness=0.1, contrast=0.1, saturation=0.3, hue=0.05, p=1.0
    ),
    A.Normalize(),
    ToTensorV2()
])

# =========================================================
# 6️ Dividir dataset e criar DataLoaders
# =========================================================
image_dir = "landcoverai/images"
mask_dir = "landcoverai/masks"

images = sorted(os.listdir(image_dir))
train_imgs, val_imgs = train_test_split(images, test_size=0.2, random_state=42)

train_dataset = LandCoverDataset(image_dir, mask_dir, transform=train_transform)
val_dataset = LandCoverDataset(image_dir, mask_dir, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2)

# =========================================================
# 7️ Modelo UNet + Encoder ResNet34
# =========================================================
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Usando dispositivo:", DEVICE)

num_classes = 5  # LandCover tem 5 classes segmentáveis
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=num_classes
).to(DEVICE)

# =========================================================
# 8️ Função de perda e otimizador
# =========================================================
loss_fn = smp.losses.DiceLoss(mode='multiclass')
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# =========================================================
# 9️ Métricas: Acurácia e IoU
# =========================================================
def pixel_accuracy(preds, labels):
    preds = torch.argmax(preds, dim=1)
    correct = (preds == labels).float()
    acc = correct.sum() / correct.numel()
    return acc.item()

def intersection_over_union(preds, labels, num_classes):
    preds = torch.argmax(preds, dim=1)
    iou_per_class = []
    for cls in range(num_classes):
        pred_inds = (preds == cls)
        label_inds = (labels == cls)
        intersection = (pred_inds & label_inds).sum().float()
        union = (pred_inds | label_inds).sum().float()
        if union == 0:
            continue
        iou_per_class.append(intersection / union)
    if len(iou_per_class) == 0:
        return 0.0
    return torch.mean(torch.stack(iou_per_class)).item()

# =========================================================
# 10️ Loop de treinamento
# =========================================================
num_epochs = 30
best_loss = float('inf')

for epoch in range(num_epochs):
    model.train()
    train_loss, train_acc, train_iou = 0, 0, 0

    for imgs, masks in tqdm(train_loader, desc=f"Treinando {epoch+1}/{num_epochs}"):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = loss_fn(outputs, masks)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        train_acc += pixel_accuracy(outputs, masks)
        train_iou += intersection_over_union(outputs, masks, num_classes)

    # ===== Validação =====
    model.eval()
    val_loss, val_acc, val_iou = 0, 0, 0
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            outputs = model(imgs)
            loss = loss_fn(outputs, masks)
            val_loss += loss.item()
            val_acc += pixel_accuracy(outputs, masks)
            val_iou += intersection_over_union(outputs, masks, num_classes)

    # ===== Médias por época =====
    train_loss /= len(train_loader)
    train_acc /= len(train_loader)
    train_iou /= len(train_loader)
    val_loss /= len(val_loader)
    val_acc /= len(val_loader)
    val_iou /= len(val_loader)

    print(f"Epoch [{epoch+1}/{num_epochs}] | "
          f"Treino: Loss={train_loss:.4f}, Acc={train_acc:.4f}, IoU={train_iou:.4f} | "
          f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}, IoU={val_iou:.4f}")

    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), "best_model.pth")
        print("✅ Melhor modelo salvo!")

# =========================================================
# 11️ Visualizar resultados
# =========================================================
model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
model.eval()

def visualize_prediction(idx):
    img, mask = val_dataset[idx]
    img_in = img.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred = model(img_in)
        pred = torch.argmax(pred, dim=1).squeeze().cpu().numpy()

    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    axs[0].imshow(np.transpose(img.cpu().numpy(), (1, 2, 0)))
    axs[0].set_title("Imagem (normalizada)")
    axs[1].imshow(mask.cpu().numpy())
    axs[1].set_title("Máscara real")
    axs[2].imshow(pred)
    axs[2].set_title("Predição do modelo")
    for ax in axs:
        ax.axis("off")
    plt.show()

visualize_prediction(5)