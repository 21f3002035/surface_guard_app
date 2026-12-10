"""SurfaceGuard AI - Streamlit app.

Upload a steel strip image (128 x 800) and the app marks the four defect types at pixel level.
Same pipeline as my final Kaggle notebook:
models -> 4-view flip TTA -> weighted average of probabilities -> per-defect threshold
-> blob filter -> minimum image area -> RLE.
The trained weights are downloaded once from a Hugging Face model repo.
"""
import glob
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLOR_NAMES = ["red", "green", "blue", "yellow"]
COLORS = np.array([[255, 0, 0], [0, 200, 0], [0, 110, 255], [255, 210, 0]], dtype=np.float32)
H, W = 128, 800
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEVICE = "cpu"
FINAL_LABEL = "Final model (as in my submission)"
torch.set_num_threads(2)


# ---------------------------------------------------------------- config
def load_config():
    cfg = {"hf_repo": "", "weight_prefix": "SurfaceGuard_05-", "models": ["segformer_b2"], "weights": [1],
           "thr": [0.3] * 4, "comp": [0] * 4, "img_min": [0] * 4, "start_index": 1, "scratch_stages": 4}
    path = os.path.join(HERE, "deploy_config.json")
    if os.path.exists(path):
        with open(path) as f:
            cfg.update(json.load(f))
    return cfg


CFG = load_config()
START_INDEX = int(CFG["start_index"])
ALL_KINDS = ["scratch_unet", "effnet_b4_unet", "segformer_b2"]


# ---------------------------------------------------------------- models (same as the notebook)
def double_conv(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class UNetScratch(nn.Module):
    def __init__(self, in_ch=3, out_ch=4, base=32, stages=3):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.down_blocks = nn.ModuleList()
        sizes = []
        ch = in_ch
        for s in range(stages):
            out = base * (2 ** s)
            self.down_blocks.append(double_conv(ch, out))
            sizes.append(out)
            ch = out
        self.bottom = double_conv(ch, ch * 2)
        ch = ch * 2
        self.ups = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        for s in reversed(range(stages)):
            out = sizes[s]
            self.ups.append(nn.ConvTranspose2d(ch, out, 2, stride=2))
            self.up_blocks.append(double_conv(out * 2, out))
            ch = out
        self.head = nn.Conv2d(ch, out_ch, 1)

    def forward(self, x):
        skips = []
        for block in self.down_blocks:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottom(x)
        for up, block in zip(self.ups, self.up_blocks):
            x = up(x)
            skip = skips.pop()
            x = torch.cat([skip, x], dim=1)
            x = block(x)
        return self.head(x)


def make_smp(arch, encoder):
    # encoder_weights=None: the real weights come from my .pth file, nothing else is downloaded
    return getattr(smp, arch)(encoder_name=encoder, encoder_weights=None, in_channels=3, classes=4)


BUILDERS = {
    "scratch_unet": [lambda: UNetScratch(stages=int(CFG["scratch_stages"]))],
    "effnet_b4_unet": [lambda: make_smp("Unet", "efficientnet-b4"), lambda: make_smp("Unet", "timm-efficientnet-b4")],
    "segformer_b2": [lambda: make_smp("Segformer", "mit_b2")],
}


def get_weight_file(kind):
    name = CFG["weight_prefix"] + kind + ".pth"
    local = glob.glob(os.path.join(HERE, "weights", "*" + kind + ".pth"))
    if local:
        return local[0]
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=CFG["hf_repo"], filename=name)


@st.cache_resource(show_spinner=False)
def load_model(kind):
    state = torch.load(get_weight_file(kind), map_location="cpu")
    last_error = None
    for build in BUILDERS[kind]:                      # the efficientnet name can differ between versions
        try:
            model = build()
            model.load_state_dict(state)
            model.eval()
            return model
        except Exception as error:
            last_error = error
    raise RuntimeError("could not load %s: %s" % (kind, str(last_error)[:200]))


# ---------------------------------------------------------------- pipeline
def to_rgb_128x800(image):
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=2)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    note = ""
    if img.shape[0] != H or img.shape[1] != W:
        note = "The image was %d x %d and was resized to 128 x 800, the size the models were trained on." % (
            img.shape[1], img.shape[0])
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img), note


def preprocess(img):
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0)


def predict_probs(models, weights, x, use_tta):
    # every flipped output is flipped back before it is averaged
    total = None
    with torch.inference_mode():
        for model, w in zip(models, weights):
            p = torch.sigmoid(model(x))
            if use_tta:
                p = p + torch.sigmoid(model(x.flip(3))).flip(3)
                p = p + torch.sigmoid(model(x.flip(2))).flip(2)
                p = p + torch.sigmoid(model(x.flip(2).flip(3))).flip(3).flip(2)
                p = p / 4
            total = p * w if total is None else total + p * w
    return (total / float(sum(weights)))[0].numpy()


def clean_mask(prob, thr, comp_area):
    m = (prob > thr).astype(np.uint8)
    if m.sum() == 0 or comp_area == 0:
        return m
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < comp_area:
            m[labels == i] = 0
    return m


def postprocess(probs, shift=0.0):
    masks = []
    for c in range(4):
        thr = float(np.clip(CFG["thr"][c] + shift, 0.02, 0.98))
        m = clean_mask(probs[c], thr, int(CFG["comp"][c]))
        if m.sum() < int(CFG["img_min"][c]):
            m[:] = 0
        masks.append(m)
    return masks


def rle_encode(mask):
    pixels = np.concatenate([[0], mask.flatten(order="F"), [0]])
    changes = np.where(pixels[1:] != pixels[:-1])[0] + 1
    starts = changes[0::2]
    lengths = changes[1::2] - starts
    starts = starts - 1 + START_INDEX
    return " ".join("%d %d" % (s, l) for s, l in zip(starts, lengths))


def make_overlay(img, masks):
    out = img.astype(np.float32).copy()
    for c in range(4):
        m = masks[c].astype(bool)
        if m.any():
            out[m] = 0.45 * out[m] + 0.55 * COLORS[c]
    return np.clip(out, 0, 255).astype(np.uint8)


def select_models(choice):
    if choice == FINAL_LABEL:
        return list(CFG["models"]), list(CFG["weights"])
    return [choice], [1]


# ---------------------------------------------------------------- user interface
def main():
    st.set_page_config(page_title="SurfaceGuard AI", page_icon="🔍", layout="wide")
    st.title("SurfaceGuard AI")
    st.write("Finds surface defects on steel strips at pixel level. Upload a strip image "
             "(128 x 800 works best) and press **Analyse**.")
    st.caption("Colours: red = defect_a, green = defect_b, blue = defect_c, yellow = defect_d")

    with st.sidebar:
        st.header("Settings")
        choice = st.selectbox("Model", [FINAL_LABEL] + ALL_KINDS)
        use_tta = st.checkbox("Flip test-time augmentation (more accurate, slower)", value=True)
        shift = st.slider("Threshold shift (+ stricter, - more sensitive)", -0.2, 0.2, 0.0, 0.05)
        st.caption("The thresholds, blob sizes and image areas were tuned on my validation set.")

    uploaded = st.file_uploader("Strip image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    example_files = sorted(glob.glob(os.path.join(HERE, "examples", "*.png")) +
                           glob.glob(os.path.join(HERE, "examples", "*.jpg")))
    example = None
    if example_files:
        names = ["(none)"] + [os.path.basename(p) for p in example_files]
        picked = st.selectbox("...or try an example strip", names)
        if picked != "(none)":
            example = example_files[names.index(picked) - 1]

    source = uploaded if uploaded is not None else example
    if source is None:
        st.info("Upload an image or pick an example to start.")
        return
    try:
        image = Image.open(source).convert("RGB")
    except Exception:
        st.error("This file could not be read as an image. Please upload a PNG or JPG.")
        return

    img, note = to_rgb_128x800(image)
    st.image(img, caption="Input")
    if note:
        st.warning(note)

    if not st.button("Analyse", type="primary"):
        return
    start = time.time()
    try:
        kinds, weights = select_models(choice)
        with st.spinner("Loading models (only slow the first time) and predicting..."):
            models = [load_model(k) for k in kinds]
            probs = predict_probs(models, weights, preprocess(img), use_tta)
            masks = postprocess(probs, shift)
    except Exception as error:
        st.error("Prediction failed: " + str(error)[:300])
        return

    found = [DEFECTS[c] for c in range(4) if masks[c].sum() > 0]
    if found:
        st.success("Defects found: " + ", ".join(found))
    else:
        st.success("No defect found: this strip looks clean.")
    st.image(make_overlay(img, masks), caption="Detected defects")

    rows, rle_lines = [], []
    for c, name in enumerate(DEFECTS):
        px = int(masks[c].sum())
        rows.append({"Defect": name + " (" + COLOR_NAMES[c] + ")", "Found": "YES" if px > 0 else "no",
                     "Pixels": px, "Area %": round(100.0 * px / (H * W), 3)})
        rle_lines.append("%s: %s" % (name, rle_encode(masks[c]) if px > 0 else "(empty mask)"))
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.text("Predicted masks as RLE (competition format):")
    st.code("\n".join(rle_lines), language="text")
    st.caption("Models: %s | TTA: %s | %.1f s" % (
        " + ".join("%s x%d" % (k, w) for k, w in zip(kinds, weights)), "4 views" if use_tta else "off",
        time.time() - start))


if __name__ == "__main__":
    main()
