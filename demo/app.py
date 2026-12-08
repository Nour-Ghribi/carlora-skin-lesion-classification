"""CAR-LoRA research demo: predicted class, per-class scores and Grad-CAM map.

RESEARCH PROTOTYPE ONLY - NOT A MEDICAL DEVICE. Do not use for diagnosis.

Usage:
    python app.py --weights path/to/best_trainable.pt [--share]

`best_trainable.pt` is the LoRA + head state saved by the notebook in
carlora_runs/vit_runs/car_w_s0_lam5/ (about 0.9 MB). The frozen DINOv2 backbone
is downloaded by timm on first run.
"""
import argparse

import gradio as gr
import numpy as np
import peft
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

BACKBONE = "vit_small_patch14_reg4_dinov2.lvd142m"
IMG = 224
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NAMES = {
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DISCLAIMER = (
    "**Research prototype - not a medical device.** This model was trained on HAM10000 "
    "for a university project. Its outputs must not be used to diagnose, treat or rule out "
    "any condition. Consult a dermatologist for any skin concern."
)

TF = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])


def build_model(weights, pretrained=True):
    base = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=len(CLASSES), img_size=IMG)
    cfg = peft.LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, bias="none",
                          target_modules=r".*blocks\.\d+\.attn\.(qkv|proj)", modules_to_save=["head"])
    model = peft.get_peft_model(base, cfg)
    if weights:
        state = torch.load(weights, map_location="cpu", weights_only=True)  # no pickle code execution
        _, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected, f"unexpected keys in checkpoint: {unexpected[:5]}"
    return model.eval()


def gradcam(model, x, cls):
    """Grad-CAM on the patch tokens of the last block (CLS and register tokens removed)."""
    base = model.base_model.model
    store = {}

    def hook(_, __, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    h = base.blocks[-1].norm1.register_forward_hook(hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x.clone().requires_grad_(True))
        logits[0, cls].backward()
    finally:
        h.remove()
    npt = base.num_prefix_tokens
    a, g = store["a"][0, npt:].float(), store["g"][0, npt:].float()
    cam = torch.relu((a * g.mean(0)).sum(-1)).reshape(1, 1, *base.patch_embed.grid_size)
    cam = F.interpolate(cam, size=(IMG, IMG), mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).detach().numpy()


def overlay(img, cam, alpha=0.45):
    import matplotlib
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    base = np.asarray(img.resize((IMG, IMG))).astype(np.float32) / 255.0
    return Image.fromarray((255 * ((1 - alpha) * base + alpha * heat)).astype(np.uint8))


def make_predict(model, temperature):
    def predict(img):
        if img is None:
            return None, None, ""
        img = img.convert("RGB")
        x = TF(img)[None]
        with torch.no_grad():
            p = F.softmax(model(x) / temperature, dim=1)[0].numpy()
        cls = int(p.argmax())
        cam = gradcam(model, x, cls)
        scores = {f"{c} - {NAMES[c]}": float(v) for c, v in zip(CLASSES, p)}
        text = (f"Predicted class: **{CLASSES[cls]}** ({NAMES[CLASSES[cls]]}), "
                f"score {p[cls]:.2f}.\n\nThe heat map shows the image regions that most increased "
                f"this score (Grad-CAM). It is an approximate explanation, not a lesion segmentation.")
        return scores, overlay(img, cam), text
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="best_trainable.pt of car_w_s0_lam5")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="temperature from final_eval/<run>/metrics.json ('T'); 1.0 = uncalibrated")
    ap.add_argument("--share", action="store_true", help="public Gradio link (useful on Colab)")
    args = ap.parse_args()

    model = build_model(args.weights)
    with gr.Blocks(title="CAR-LoRA skin lesion demo") as demo:
        gr.Markdown("# CAR-LoRA - dermoscopic lesion classification (research demo)")
        gr.Markdown(DISCLAIMER)
        with gr.Row():
            inp = gr.Image(type="pil", label="Dermoscopic image")
            with gr.Column():
                lab = gr.Label(num_top_classes=7, label="Class scores")
                txt = gr.Markdown()
            cam = gr.Image(type="pil", label="Grad-CAM")
        gr.Button("Analyse").click(make_predict(model, args.temperature), inp, [lab, cam, txt])
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
