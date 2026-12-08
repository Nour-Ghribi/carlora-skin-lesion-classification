"""CAR-LoRA research demo - FastAPI backend serving the React interface in demo/web/.

RESEARCH PROTOTYPE ONLY - NOT A MEDICAL DEVICE. Do not use for diagnosis.

Usage:
    python server.py --weights path/to/best_trainable.pt [--temperature 1.149] [--port 8000]
then open http://127.0.0.1:8000 (on Colab, use the link printed by demo/CARLoRA_demo_colab.ipynb).
"""
import argparse
import base64
import io
import time
from pathlib import Path

import numpy as np
import peft
import timm
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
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
TF = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])
WEB = Path(__file__).parent / "web"
MAX_BYTES = 15 * 1024 * 1024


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
    """Grad-CAM on the patch tokens of the last block (CLS and register tokens removed), 224x224 in [0, 1]."""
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
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()


def create_app(model, temperature, device):
    app = FastAPI(title="CAR-LoRA demo", docs_url=None, redoc_url=None)

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/api/info")
    def info():
        return {"model": "CAR-LoRA (DINOv2 ViT-S/14 + LoRA), car_w_s0_lam5", "temperature": temperature,
                "device": str(device), "classes": [{"code": c, "name": NAMES[c]} for c in CLASSES]}

    @app.post("/api/predict")
    async def predict(file: UploadFile = File(...)):
        data = await file.read()
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "The image is larger than 15 MB. Use a smaller file.")
        try:
            img = Image.open(io.BytesIO(data)).convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise HTTPException(415, "This file is not a readable image. Use a JPG or PNG file.")
        t0 = time.perf_counter()
        x = TF(img)[None].to(device)
        with torch.no_grad():
            p = F.softmax(model(x) / temperature, dim=1)[0].float().cpu().numpy()
        top = int(p.argmax())
        cam = gradcam(model, x, top)
        buf = io.BytesIO()
        Image.fromarray((cam * 255).astype(np.uint8)).save(buf, format="PNG")
        ms = round(1000 * (time.perf_counter() - t0))
        return {"top": CLASSES[top], "ms": ms,
                "scores": sorted(({"code": c, "name": NAMES[c], "p": float(v)} for c, v in zip(CLASSES, p)),
                                 key=lambda r: -r["p"]),
                "cam": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}

    app.mount("/web", StaticFiles(directory=WEB), name="web")
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", help="best_trainable.pt of car_w_s0_lam5")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="temperature from final_eval/<run>/metrics.json ('T'); 1.0 = uncalibrated")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--no-pretrained", action="store_true", help="UI testing only: random backbone")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.weights, pretrained=not args.no_pretrained).to(device)
    with torch.no_grad():  # warm-up so the first request is fast
        model(torch.zeros(1, 3, IMG, IMG, device=device))
    print(f"Model ready on {device}. Open http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run(create_app(model, args.temperature, device), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
