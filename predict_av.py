import os
import torch
import numpy as np
from PIL import Image
import cv2
import segmentation_models_pytorch as smp
from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2

MODEL_PATH = r"F:\Prep\deeplabv3plus_resnet50_av_best.pt"
IMAGE_PATH = r"F:\Datasets\184.jpg.jpeg"
OUTPUT_FOLDER = r"F:\Prep\output"


def pred_to_color(pred):
    vis = np.zeros((pred.shape[0], pred.shape[1], 3), dtype=np.uint8)
    vis[pred == 1] = [255, 0, 0]   # artery red
    vis[pred == 2] = [0, 0, 255]   # vein blue
    return vis


def overlay(image, pred):
    color = pred_to_color(pred)
    alpha = 0.45
    overlay_img = image.copy().astype(np.float32)
    mask = pred > 0

    overlay_img[mask] = (
        (1 - alpha) * overlay_img[mask] +
        alpha * color[mask]
    )

    return overlay_img.astype(np.uint8)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    model = smp.DeepLabV3Plus(
        encoder_name="resnet50",
        encoder_weights=None,
        in_channels=3,
        classes=3
    )

    ckpt = torch.load(MODEL_PATH, map_location=device)

    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt)

    model.to(device)
    model.eval()

    img = np.array(Image.open(IMAGE_PATH).convert("RGB"))

    transform = Compose([
        Resize(640, 640),
        Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ])

    data = transform(image=img)
    x = data["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)

    pred = logits.argmax(1)[0].cpu().numpy()

    pred_color = pred_to_color(pred)
    overlay_img = overlay(cv2.resize(img, (640, 640)), pred)

    # get input image name without extension
    image_name = os.path.splitext(os.path.basename(IMAGE_PATH))[0]

    prediction_path = os.path.join(OUTPUT_FOLDER, f"{image_name}_prediction.png")
    overlay_path = os.path.join(OUTPUT_FOLDER, f"{image_name}_overlay.png")

    Image.fromarray(pred_color).save(prediction_path)
    Image.fromarray(overlay_img).save(overlay_path)

    print("Prediction saved to:")
    print(prediction_path)
    print(overlay_path)


if __name__ == "__main__":
    main()