import time
import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet50, convnext_tiny, vit_b_16, swin_t
from captum.attr import IntegratedGradients, DeepLift

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["Benign", "Malignant", "Normal"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# --- 1. MODEL LOADING & XAI PREPARATION ---
def decouple_resnet_relus(model):
    for module in model.modules():
        if hasattr(module, "relu") and isinstance(module.relu, nn.ReLU):
            module.relu = nn.ReLU(inplace=False)
        if module.__class__.__name__ == "Bottleneck":
            module.relu1 = nn.ReLU(inplace=False)
            module.relu2 = nn.ReLU(inplace=False)
            module.relu3 = nn.ReLU(inplace=False)
            def make_forward(m):
                def forward(x):
                    identity = x
                    out = m.relu1(m.bn1(m.conv1(x)))
                    out = m.relu2(m.bn2(m.conv2(out)))
                    out = m.bn3(m.conv3(out))
                    if m.downsample is not None:
                        identity = m.downsample(x)
                    out += identity
                    return m.relu3(out)
                return forward
            module.forward = make_forward(module)
    return model

def load_models(weights_dir="weights"):
    configs = {
        "ConvNeXt": (convnext_tiny(weights=None), lambda m: setattr(m.classifier, "2", nn.Linear(m.classifier[2].in_features, 3)), "convnext_model.pth"),
        "Swin": (swin_t(weights=None), lambda m: setattr(m, "head", nn.Linear(m.head.in_features, 3)), "swin_model.pth"),
        "ResNet50": (resnet50(weights=None), lambda m: setattr(m, "fc", nn.Linear(m.fc.in_features, 3)), "resnet50_model.pth"),
        "ViT": (vit_b_16(weights=None), lambda m: setattr(m.heads, "head", nn.Linear(m.heads.head.in_features, 3)), "vit_model.pth"),
    }
    loaded = {}
    for name, (model, head_fn, fname) in configs.items():
        for mod in model.modules():
            if hasattr(mod, "inplace"):
                mod.inplace = False
        head_fn(model)
        if name == "ResNet50":
            model = decouple_resnet_relus(model)
        model.load_state_dict(torch.load(f"{weights_dir}/{fname}", map_location=DEVICE))
        loaded[name] = model.to(DEVICE).eval()
    return loaded

MODELS = load_models()

# --- 2. XAI ENGINES ---
def preprocess_image(img_np):
    resized = cv2.resize(img_np, (224, 224), interpolation=cv2.INTER_AREA)
    rgb = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1)).float()
    return tensor, rgb

def get_target_layer(model, name):
    if name == "ResNet50": return model.layer4[-1], "cnn"
    if name == "ConvNeXt": return model.features[-1][-1], "cnn"
    if name == "ViT": return model.encoder.layers[-1].ln_1, "vit"
    return model.features[-1][-1].norm1, "swin"

def reshape_tokens(t, arch):
    if arch == "cnn": return t
    if arch == "vit":
        tokens = t[:, 1:, :]
        b, n, c = tokens.shape
        h = w = int(n ** 0.5)
        return tokens.reshape(b, h, w, c).permute(0, 3, 1, 2)
    return t.permute(0, 3, 1, 2)

def run_xai(model, model_name, xai_method, img_tensor, target_class=None):
    inp = img_tensor.unsqueeze(0).to(DEVICE).requires_grad_(True)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs = F.softmax(model(inp), dim=1).cpu().numpy()[0]
    if torch.cuda.is_available(): torch.cuda.synchronize()
    inf_ms = (time.perf_counter() - t0) * 1000.0

    target = int(probs.argmax()) if target_class is None else int(target_class)
    t1 = time.perf_counter()

    if xai_method == "Grad-CAM":
        layer, arch = get_target_layer(model, model_name)
        acts, grads = [], []
        hf = layer.register_forward_hook(lambda m, i, o: acts.append(reshape_tokens(o, arch)))
        hb = layer.register_full_backward_hook(lambda m, gi, go: grads.append(reshape_tokens(go[0], arch)))
        try:
            out = model(inp)
            model.zero_grad()
            out[0, target].backward()
            g = grads[0].detach().cpu().numpy()[0]
            a = acts[0].detach().cpu().numpy()[0]
            cam = np.maximum(np.sum(np.mean(g, axis=(1, 2))[:, None, None] * a, axis=0), 0)
            heatmap = cv2.resize(cam, (224, 224))
        finally:
            hf.remove()
            hb.remove()
    elif xai_method == "DeepLIFT":
        attr = DeepLift(model).attribute(inp, baselines=torch.zeros_like(inp), target=target)
        heatmap = np.mean(np.abs(attr.squeeze(0).detach().cpu().numpy()), axis=0)
    else:  # Integrated Gradients
        attr = IntegratedGradients(model).attribute(inp, baselines=torch.zeros_like(inp), target=target, n_steps=50)
        heatmap = np.mean(np.abs(attr.squeeze(0).detach().cpu().numpy()), axis=0)

    if torch.cuda.is_available(): torch.cuda.synchronize()
    xai_ms = (time.perf_counter() - t1) * 1000.0
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return heatmap, probs, inf_ms, xai_ms

def overlay_heatmap(rgb, heatmap, mask=None):
    vmax = np.percentile(heatmap, 99.9)
    vis = np.clip(heatmap / (vmax + 1e-8), 0, 1)
    color_map = cv2.applyColorMap(np.uint8(255 * vis), cv2.COLORMAP_JET)
    color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blended = np.clip(0.55 * rgb + 0.45 * color_map, 0, 1)
    if mask is not None:
        contours, _ = cv2.findContours((mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blended, contours, -1, (0.0, 1.0, 0.0), 2)
    return (blended * 255).astype(np.uint8)

# --- 3. GRADIO CALLBACKS ---
def diagnose_scan(img, mask, model_name, xai_method):
    if img is None:
        return None, {}, "Upload an ultrasound scan to begin."
    tensor, rgb = preprocess_image(img)
    gt_mask = None
    if mask is not None:
        gray_m = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY) if mask.ndim == 3 else mask
        gt_mask = (cv2.resize(gray_m, (224, 224), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)

    heatmap, probs, inf_ms, xai_ms = run_xai(MODELS[model_name], model_name, xai_method, tensor)
    overlay = overlay_heatmap(rgb, heatmap, gt_mask)
    total_ms = inf_ms + xai_ms
    fps_status = "REAL-TIME READY (30 FPS)" if total_ms <= 33.3 else ("BEDSIDE INTERACTIVE (<100 ms)" if total_ms < 100 else "OFFLINE REVIEW ONLY")

    audit_md = f"### Latency & Clinical Feasibility\n- **Total Runtime:** `{total_ms:.2f} ms` ({inf_ms:.2f} ms inference + {xai_ms:.2f} ms XAI) — **{fps_status}**\n"
    if gt_mask is not None and gt_mask.sum() > 0:
        max_y, max_x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        hit = "HIT (Inside Lesion)" if gt_mask[max_y, max_x] == 1.0 else "MISS (Outside Lesion)"
        energy = (np.sum(heatmap * gt_mask) / (np.sum(heatmap) + 1e-8)) * 100.0
        audit_md += f"### Ground-Truth Localization Audit (RQ1)\n- **Pointing Game:** `{hit}`\n- **Lesion Energy Ratio:** `{energy:.2f}%`"

    conf_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(3)}
    return overlay, conf_dict, audit_md

def counterfactual_test(img, model_name, xai_method, cx, cy, radius, opacity):
    if img is None:
        return None, None, "Upload a healthy Normal ultrasound scan."
    _, rgb = preprocess_image(img)
    Y, X = np.ogrid[:224, :224]
    dist_sq = (X - cx) ** 2 + (Y - cy) ** 2
    shadow = np.exp(-dist_sq / (2 * (radius ** 2))).astype(np.float32)
    fake_mask = (dist_sq <= radius ** 2).astype(np.float32)

    fake_rgb = rgb * (1.0 - opacity * shadow[:, :, None])
    fake_tensor = torch.from_numpy(((fake_rgb - MEAN) / STD).transpose(2, 0, 1)).float()

    heatmap, probs, _, _ = run_xai(MODELS[model_name], model_name, xai_method, fake_tensor, target_class=1)
    overlay = overlay_heatmap(fake_rgb, heatmap, fake_mask)
    pred_class = CLASS_NAMES[int(probs.argmax())]
    fake_energy = (np.sum(heatmap * fake_mask) / (np.sum(heatmap) + 1e-8)) * 100.0

    status = "SHORTCUT FLIP DETECTED!" if pred_class != "Normal" else "ROBUST (Remained Normal)"
    report = (
        f"### Counterfactual Audit Result: **{status}**\n"
        f"- **Perturbed Prediction:** `{pred_class}` (Malignant Prob: `{probs[1]*100:.1f}%`, Normal Prob: `{probs[2]*100:.1f}%`)\n"
        f"- **Synthetic Shadow Attribution Energy:** `{fake_energy:.2f}%` inside fake dark lesion"
    )
    return (fake_rgb * 255).astype(np.uint8), overlay, report

# --- 4. UI LAYOUT ---
with gr.Blocks(title="Clinical XAI Auditor — Breast Ultrasound") as demo:
    gr.Markdown("# Clinical XAI Auditor for Breast Ultrasound Decision Support\n*Interactive Prototype — B.Sc. Thesis (University of Messina)*")
    with gr.Tab("1. Live Diagnosis & XAI Localization (RQ1)"):
        with gr.Row():
            with gr.Column():
                in_img = gr.Image(label="Ultrasound Scan", type="numpy")
                in_mask = gr.Image(label="Optional Ground-Truth Mask", type="numpy")
                m_drop = gr.Dropdown(["ConvNeXt", "Swin", "ResNet50", "ViT"], value="ConvNeXt", label="Architecture")
                x_drop = gr.Dropdown(["DeepLIFT", "Grad-CAM", "Integrated Gradients"], value="DeepLIFT", label="XAI Framework")
                run_btn = gr.Button("Run Diagnostic & XAI Audit", variant="primary")
            with gr.Column():
                out_overlay = gr.Image(label="XAI Attribution Overlay")
                out_probs = gr.Label(label="Diagnostic Confidence")
                out_audit = gr.Markdown()
        run_btn.click(diagnose_scan, [in_img, in_mask, m_drop, x_drop], [out_overlay, out_probs, out_audit])

    with gr.Tab("2. Counterfactual Shadow Stress-Test (RQ2)"):
        with gr.Row():
            with gr.Column():
                cf_img = gr.Image(label="Healthy Normal Scan", type="numpy")
                cf_model = gr.Dropdown(["ConvNeXt", "Swin", "ResNet50", "ViT"], value="ConvNeXt", label="Architecture")
                cf_xai = gr.Dropdown(["DeepLIFT", "Grad-CAM", "Integrated Gradients"], value="Grad-CAM", label="XAI Framework")
                cx_sl = gr.Slider(30, 194, value=112, label="Shadow Center X")
                cy_sl = gr.Slider(30, 194, value=125, label="Shadow Center Y")
                r_sl = gr.Slider(15, 70, value=42, label="Shadow Radius (px)")
                op_sl = gr.Slider(0.1, 0.95, value=0.88, label="Shadow Attenuation Opacity")
                cf_btn = gr.Button("Inject Synthetic Acoustic Shadow", variant="primary")
            with gr.Column():
                cf_pert = gr.Image(label="Perturbed Ultrasound")
                cf_overlay = gr.Image(label="Malignant Attribution vs. Fake Shadow")
                cf_report = gr.Markdown()
        cf_btn.click(counterfactual_test, [cf_img, cf_model, cf_xai, cx_sl, cy_sl, r_sl, op_sl], [cf_pert, cf_overlay, cf_report])

if __name__ == "__main__":
    demo.launch()
