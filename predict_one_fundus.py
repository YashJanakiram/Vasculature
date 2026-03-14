import os
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

import albumentations as A
from albumentations.pytorch import ToTensorV2


MODEL_NAME = "unetpp_resnet50_av_vessel_aux"


# =========================================================
# MODEL
# =========================================================
class AVVesselNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = smp.UnetPlusPlus(
            encoder_name="resnet50",
            encoder_weights="imagenet",
            in_channels=3,
            classes=3,
            activation=None
        )

        self.vessel_head = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, kernel_size=1)
        )

    def forward(self, x):
        av_logits = self.backbone(x)
        vessel_logits = self.vessel_head(av_logits)
        return av_logits, vessel_logits


def freeze_batchnorm_layers(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False


# =========================================================
# VIS HELPERS
# =========================================================
def pred_to_color(pred):
    """
    0 = background -> black
    1 = artery     -> red
    2 = vein       -> blue
    """
    vis = np.zeros((pred.shape[0], pred.shape[1], 3), dtype=np.uint8)
    vis[pred == 1] = [255, 0, 0]
    vis[pred == 2] = [0, 0, 255]
    return vis


def vessel_to_color(pred):
    """
    0 = background -> black
    1 = vessel     -> green
    """
    vis = np.zeros((pred.shape[0], pred.shape[1], 3), dtype=np.uint8)
    vis[pred == 1] = [0, 255, 0]
    return vis


def overlay_prediction_on_image(img_rgb, pred):
    vis = img_rgb.copy().astype(np.float32)
    color = pred_to_color(pred).astype(np.float32)

    alpha = 0.45
    mask = pred > 0

    vis[mask] = (1.0 - alpha) * vis[mask] + alpha * color[mask]
    return np.clip(vis, 0, 255).astype(np.uint8)


# =========================================================
# TTA
# =========================================================
@torch.no_grad()
def tta_predict_logits(model, x, use_tta=True):
    if not use_tta:
        return model(x)

    av_sum, vessel_sum = model(x)

    x1 = torch.flip(x, dims=[3])  # horizontal flip
    av1, vs1 = model(x1)
    av_sum += torch.flip(av1, dims=[3])
    vessel_sum += torch.flip(vs1, dims=[3])

    x2 = torch.flip(x, dims=[2])  # vertical flip
    av2, vs2 = model(x2)
    av_sum += torch.flip(av2, dims=[2])
    vessel_sum += torch.flip(vs2, dims=[2])

    x3 = torch.flip(x, dims=[2, 3])  # both flips
    av3, vs3 = model(x3)
    av_sum += torch.flip(av3, dims=[2, 3])
    vessel_sum += torch.flip(vs3, dims=[2, 3])

    return av_sum / 4.0, vessel_sum / 4.0


# =========================================================
# PREDICT ONE IMAGE
# =========================================================
@torch.no_grad()
def predict_one_image(
    model,
    image_path,
    output_dir,
    device,
    infer_h=768,
    infer_w=768,
    use_tta=True
):
    image_path = Path(image_path)
    os.makedirs(output_dir, exist_ok=True)

    # read image
    img_pil = Image.open(image_path).convert("RGB")
    img_orig = np.array(img_pil)
    orig_h, orig_w = img_orig.shape[:2]

    tf = A.Compose([
        A.Resize(height=infer_h, width=infer_w),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2(),
    ])

    out = tf(image=img_orig)
    x = out["image"].unsqueeze(0).to(device)

    av_logits, vessel_logits = tta_predict_logits(model, x, use_tta=use_tta)

    av_pred = av_logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    vessel_pred = vessel_logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    # resize back to original image size
    av_pred_orig = np.array(
        Image.fromarray(av_pred).resize((orig_w, orig_h), resample=Image.NEAREST)
    )
    vessel_pred_orig = np.array(
        Image.fromarray(vessel_pred).resize((orig_w, orig_h), resample=Image.NEAREST)
    )

    av_color = pred_to_color(av_pred_orig)
    vessel_color = vessel_to_color(vessel_pred_orig)
    overlay = overlay_prediction_on_image(img_orig, av_pred_orig)

    stem = image_path.stem

    input_path = os.path.join(output_dir, f"{stem}_input.png")
    av_path = os.path.join(output_dir, f"{stem}_av_pred.png")
    vessel_path = os.path.join(output_dir, f"{stem}_vessel_pred.png")
    overlay_path = os.path.join(output_dir, f"{stem}_overlay.png")
    compare_path = os.path.join(output_dir, f"{stem}_compare.png")

    Image.fromarray(img_orig).save(input_path)
    Image.fromarray(av_color).save(av_path)
    Image.fromarray(vessel_color).save(vessel_path)
    Image.fromarray(overlay).save(overlay_path)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(img_orig)
    axes[0].set_title("Actual Image")
    axes[0].axis("off")

    axes[1].imshow(av_color)
    axes[1].set_title("Predicted AV")
    axes[1].axis("off")

    axes[2].imshow(vessel_color)
    axes[2].set_title("Predicted Vessel")
    axes[2].axis("off")

    axes[3].imshow(overlay)
    axes[3].set_title("Overlay")
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig(compare_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved:")
    print(input_path)
    print(av_path)
    print(vessel_path)
    print(overlay_path)
    print(compare_path)


# =========================================================
# MAIN
# =========================================================
def main():
    # -----------------------------------------------------
    # CHANGE THESE 3 PATHS ONLY
    # -----------------------------------------------------
    model_path = r"C:\Users\user\Desktop\eyebharat\av_better_output\unetpp_resnet50_av_vessel_aux_best.pt"
    image_path = r"C:\Users\user\Desktop\eyebharat\AV_groundTruth\AV_groundTruth\test\images\01_test.tif"
    output_dir = r"C:\Users\user\Desktop\eyebharat\single_image_prediction_output"

    # same size as training
    infer_h = 768
    infer_w = 768
    use_tta = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    model = AVVesselNet().to(device)

    ckpt = torch.load(model_path, map_location=device)

    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt)

    freeze_batchnorm_layers(model)
    model.eval()

    predict_one_image(
        model=model,
        image_path=image_path,
        output_dir=output_dir,
        device=device,
        infer_h=infer_h,
        infer_w=infer_w,
        use_tta=use_tta
    )


if __name__ == "__main__":
    main()