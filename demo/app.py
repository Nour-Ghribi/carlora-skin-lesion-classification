"""CAR-LoRA research demo: predicted class, per-class scores and Grad-CAM map.

RESEARCH PROTOTYPE ONLY - NOT A MEDICAL DEVICE. Do not use for diagnosis.

Usage:
    python app.py --weights path/to/best_trainable.pt [--temperature 1.149] [--share]

`best_trainable.pt` is the LoRA + head state saved by the notebook in
carlora_runs/vit_runs/car_w_s0_lam5/ (about 0.9 MB). The frozen DINOv2 backbone
is downloaded by timm on first run.
"""
import argparse
import html
import inspect

import gradio as gr
import numpy as np
import peft
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from torchvision import transforms as T

BACKBONE = "vit_small_patch14_reg4_dinov2.lvd142m"
IMG = 224
VIEW = 520  # size of the circular viewer, in pixels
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

# Palette: cool clinical paper, slate ink, melanin brown for the model's answer,
# dermatoscope teal for the lens, amber for caution.
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700&display=swap');
:root, .gradio-container {
  --paper: #F3F6F7; --ink: #1D2733; --muted: #66727F; --rule: #D5DDE2;
  --melanin: #6B3A26; --lens: #23505E; --amber: #B7791F; --amber-bg: #FBF3E4;
}
.gradio-container { background: var(--paper) !important; color: var(--ink);
  font-family: 'Public Sans', system-ui, sans-serif !important; max-width: 1180px !important; margin: 0 auto !important; }
.gradio-container * { font-family: 'Public Sans', system-ui, sans-serif; }
#head h1 { font-size: 2.1rem; font-weight: 700; letter-spacing: -0.01em; margin: 0.2rem 0 0.3rem; color: var(--ink); }
#head p { color: var(--muted); font-size: 1rem; margin: 0; max-width: 62ch; }
#caution { background: var(--amber-bg); border-left: 4px solid var(--amber); border-radius: 6px;
  padding: 0.75rem 1rem; color: #5B4210; font-size: 0.93rem; line-height: 1.45; }
#caution strong { color: #4A350C; }
.panel { background: #FFFFFF; border: 1px solid var(--rule); border-radius: 14px; padding: 1.1rem 1.2rem !important; }
#lens img { border-radius: 50%; }
#lens { background: transparent !important; border: none !important; }
#upload { border-radius: 12px !important; }
#result { margin-top: 0.6rem; }
#lens .icon-button-wrapper, #lens button[aria-label='Share'] { display: none !important; }
.verdict-label { color: var(--muted); font-size: 0.9rem; margin: 0 0 0.25rem; }
.verdict-name { font-size: 1.75rem; font-weight: 700; color: var(--melanin); line-height: 1.15; margin: 0; }
.verdict-code { font-size: 0.95rem; color: var(--muted); font-weight: 500; margin: 0.25rem 0 0.9rem; }
.unsure { margin: 0 0 0.9rem; padding: 0.55rem 0.8rem; border-radius: 8px; background: #EEF2F4;
  color: var(--ink); font-size: 0.9rem; }
.bars { display: grid; gap: 0.55rem; margin-top: 0.4rem; }
.bar-row { display: grid; grid-template-columns: 1fr 3.4rem; gap: 0.25rem 0.75rem; align-items: center; }
.bar-name { font-size: 0.92rem; color: var(--ink); }
.bar-name span { color: var(--muted); }
.bar-val { text-align: right; font-variant-numeric: tabular-nums; font-size: 0.92rem; color: var(--ink); }
.bar-track { grid-column: 1 / -1; height: 8px; border-radius: 4px; background: #E7ECEF; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 4px; background: #9AA7B2; transition: width 0.35s ease; }
.bar-row.top .bar-fill { background: var(--melanin); }
.bar-row.top .bar-name { font-weight: 600; }
.empty { color: var(--muted); font-size: 0.98rem; line-height: 1.5; padding: 0.4rem 0; }
.lens-caption { color: var(--muted); font-size: 0.88rem; text-align: center; margin-top: 0.3rem; }
#analyse { background: var(--lens) !important; color: #fff !important; border: none !important; font-weight: 600; }
#analyse:hover { filter: brightness(1.1); }
#analyse:focus-visible, button:focus-visible { outline: 3px solid #7FB3C2 !important; outline-offset: 2px; }
.facts { font-size: 0.9rem; color: var(--ink); line-height: 1.55; }
.facts td { padding: 0.2rem 1rem 0.2rem 0; vertical-align: top; }
.facts td:first-child { color: var(--muted); white-space: nowrap; }
@media (prefers-reduced-motion: reduce) { .bar-fill { transition: none; } }
footer { display: none !important; }
"""

EMPTY_RESULT = ('<div class="empty">Upload a dermoscopic image above. The scores for the 7 lesion '
                'types appear here, and the model\'s view of the image appears in the lens.</div>')

FACTS = """
<table class="facts">
<tr><td>Model</td><td>DINOv2 ViT-S/14 (frozen) adapted with LoRA, trained with CAR-LoRA
(class-balanced loss + consistency between two augmented views). 223,879 trained parameters.</td></tr>
<tr><td>Training data</td><td>HAM10000, 7,175 dermoscopic images, lesion-disjoint split.</td></tr>
<tr><td>Test performance</td><td>Macro-F1 0.737 and balanced accuracy 0.751 on 1,352 held-out images
(this model, seed 0). Melanoma sensitivity 0.70.</td></tr>
<tr><td>Scores</td><td>Probabilities calibrated by temperature scaling on the validation set.</td></tr>
<tr><td>Explanation map</td><td>Grad-CAM on the last transformer block: regions that most increased the
predicted class score. It shows where the model looked, not why, and is not a lesion outline.</td></tr>
<tr><td>Not covered</td><td>Clinical photos (no dermatoscope), other skin types and devices than HAM10000,
lesion types outside the 7 classes.</td></tr>
</table>
"""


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


def lens_view(img, cam=None, strength=0.0):
    """Image as the model sees it (square), through a circular dermatoscope-like lens, with an optional heat overlay."""
    # Same square resize as the model input, so the heat map lines up with the image.
    sq = img.resize((VIEW, VIEW))
    out = np.asarray(sq).astype(np.float32) / 255.0
    if cam is not None and strength > 0:
        import matplotlib
        c = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((VIEW, VIEW), Image.BILINEAR)) / 255.0
        heat = matplotlib.colormaps["inferno"](c)[..., :3]
        a = strength * (0.25 + 0.75 * c[..., None])  # stronger where the map is high
        out = (1 - a) * out + a * heat
    view = Image.fromarray((255 * out).clip(0, 255).astype(np.uint8)).convert("RGBA")
    mask = Image.new("L", (VIEW, VIEW), 0)
    ImageDraw.Draw(mask).ellipse((6, 6, VIEW - 6, VIEW - 6), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(1.2))
    canvas = Image.new("RGBA", (VIEW, VIEW), (243, 246, 247, 255))
    canvas.paste(view, (0, 0), mask)
    ring = ImageDraw.Draw(canvas)
    ring.ellipse((3, 3, VIEW - 3, VIEW - 3), outline=(35, 80, 94, 255), width=6)
    return canvas.convert("RGB")


def empty_lens():
    """Placeholder lens shown before any image is analysed."""
    img = lens_view(Image.new("RGB", (VIEW, VIEW), (228, 234, 237)))
    d = ImageDraw.Draw(img)
    msg = "Your image appears here"
    try:
        from PIL import ImageFont
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = None
    w = d.textlength(msg, font=font)
    d.text(((VIEW - w) / 2, VIEW / 2 - 12), msg, fill=(102, 114, 127), font=font)
    return img


def result_html(p):
    order = np.argsort(-p)
    top = int(order[0])
    parts = ['<p class="verdict-label">Most likely lesion type</p>',
             f'<p class="verdict-name">{html.escape(NAMES[CLASSES[top]])}</p>',
             f'<p class="verdict-code">{CLASSES[top]} &middot; score {p[top]:.2f}</p>']
    if p[top] < 0.6 or p[order[0]] - p[order[1]] < 0.2:
        parts.append(f'<div class="unsure">The model is uncertain: {html.escape(NAMES[CLASSES[order[1]]])} '
                     f'is close behind ({p[order[1]]:.2f}).</div>')
    parts.append('<div class="bars">')
    for i in order:
        cls = " top" if i == top else ""
        parts.append(
            f'<div class="bar-row{cls}"><div class="bar-name">{html.escape(NAMES[CLASSES[i]])} '
            f'<span>({CLASSES[i]})</span></div><div class="bar-val">{100 * p[i]:.1f}%</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{100 * p[i]:.1f}%"></div></div></div>')
    parts.append("</div>")
    return "".join(parts)


def build_ui(model, temperature, blocks_kw=None):
    def analyse(img, strength):
        if img is None:
            return empty_lens(), EMPTY_RESULT, None, gr.update(visible=False)
        img = img.convert("RGB")
        x = TF(img)[None]
        with torch.no_grad():
            p = F.softmax(model(x) / temperature, dim=1)[0].numpy()
        cls = int(p.argmax())
        cam = gradcam(model, x, cls)
        state = {"img": img, "cam": cam}
        return lens_view(img, cam, strength), result_html(p), state, gr.update(visible=True)

    def restyle(state, strength):
        if not state:
            return None
        return lens_view(state["img"], state["cam"], strength)

    with gr.Blocks(title="CAR-LoRA - dermoscopic lesion classifier", **(blocks_kw or {})) as demo:
        with gr.Column(elem_id="head"):
            gr.HTML("<h1>Dermoscopic lesion classifier</h1>"
                    "<p>Upload a dermoscopic image to see how the CAR-LoRA model scores it across "
                    "7 lesion types, and which regions drove its answer.</p>")
        gr.HTML('<div id="caution"><strong>Research prototype, not a medical device.</strong> '
                "This model was built for a university project on HAM10000. Its output must not be used "
                "to diagnose, treat or rule out any condition. For any skin concern, see a dermatologist.</div>")
        state = gr.State()
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=300):
                upload = gr.Image(type="pil", label="Dermoscopic image", elem_id="upload",
                                  sources=["upload", "clipboard"], height=200)
                run = gr.Button("Analyse image", elem_id="analyse")
                result = gr.HTML(EMPTY_RESULT, elem_id="result")
                with gr.Accordion("About this model", open=False):
                    gr.HTML(FACTS)
            with gr.Column(scale=6, min_width=320):
                lens = gr.Image(value=empty_lens(), label="Model view", elem_id="lens", interactive=False,
                                show_label=False, height=VIEW)
                strength = gr.Slider(0, 1, value=0.6, step=0.05, label="Explanation map overlay",
                                     info="0 shows the image alone; higher values show where the model looked.",
                                     visible=False)
        upload.upload(analyse, [upload, strength], [lens, result, state, strength])
        run.click(analyse, [upload, strength], [lens, result, state, strength])
        upload.clear(lambda: (empty_lens(), EMPTY_RESULT, None, gr.update(visible=False)), None,
                     [lens, result, state, strength])
        strength.release(restyle, [state, strength], lens)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="best_trainable.pt of car_w_s0_lam5")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="temperature from final_eval/<run>/metrics.json ('T'); 1.0 = uncalibrated")
    ap.add_argument("--share", action="store_true", help="public Gradio link (useful on Colab)")
    args = ap.parse_args()

    model = build_model(args.weights)
    theme = gr.themes.Base(primary_hue="slate", neutral_hue="slate", radius_size="md")
    style = {"css": CSS, "theme": theme}
    on_launch = "css" in inspect.signature(gr.Blocks.launch).parameters  # Gradio >= 6
    demo = build_ui(model, args.temperature, None if on_launch else style)
    demo.launch(share=args.share, **(style if on_launch else {}))


if __name__ == "__main__":
    main()
