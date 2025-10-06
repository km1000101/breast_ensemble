import os
import io
from typing import Dict, Tuple

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import base64

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from scipy.ndimage import zoom
    CAM_AVAILABLE = True
except Exception:
    CAM_AVAILABLE = False


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class DenseNet121Classifier(nn.Module):
    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.5):
        super().__init__()
        self.backbone = models.densenet121(weights=None)
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout_rate * 0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(p=dropout_rate * 0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


class EfficientNetB0Classifier(nn.Module):
    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.5):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout_rate * 0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(p=dropout_rate * 0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


class ResNet50Classifier(nn.Module):
    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.5):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout_rate * 0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(p=dropout_rate * 0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


class EfficientNetB3Classifier(nn.Module):
    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.5):
        super().__init__()
        self.backbone = models.efficientnet_b3(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout_rate * 0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(p=dropout_rate * 0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


MODEL_CONFIGS = {
    'DenseNet121': {
        'builder': DenseNet121Classifier,
        'checkpoint': os.path.join('mri', 'mri_densenet121_model.pth'),
        'input_size': 224,
    },
    'EfficientNetB0': {
        'builder': EfficientNetB0Classifier,
        'checkpoint': os.path.join('mri', 'mri_efficientnetB0_model.pth'),
        'input_size': 224,
    },
    'ResNet50': {
        'builder': ResNet50Classifier,
        'checkpoint': os.path.join('mri', 'mri_resnet50_model.pth'),
        'input_size': 224,
    },
    'EfficientNetB3': {
        'builder': EfficientNetB3Classifier,
        'checkpoint': os.path.join('mri', 'mri_efficientnetB3_model.pth'),
        'input_size': 300,
    },
}


def get_transform(size: int):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_models() -> Dict[str, nn.Module]:
    device = get_device()
    models_dict: Dict[str, nn.Module] = {}
    for name, cfg in MODEL_CONFIGS.items():
        model = cfg['builder']().to(device)
        ckpt_path = cfg['checkpoint']
        if not os.path.exists(ckpt_path):
            continue
        state = torch.load(ckpt_path, map_location=device)
        if isinstance(state, dict) and 'model_state_dict' in state:
            state = state['model_state_dict']
        model.load_state_dict(state, strict=False)
        model.eval()
        models_dict[name] = model
    return models_dict


def predict_image(models_dict: Dict[str, nn.Module], image: Image.Image) -> Tuple[Dict, Dict]:
    device = get_device()
    class_labels = ['Healthy', 'Sick']
    per_model = {}
    all_probs = None
    for name, model in models_dict.items():
        size = MODEL_CONFIGS[name]['input_size']
        transform = get_transform(size)
        input_tensor = transform(image.convert('RGB')).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        per_model[name] = {
            'probs': probs,
            'pred_idx': int(np.argmax(probs)),
            'pred_label': class_labels[int(np.argmax(probs))],
            'confidence': float(np.max(probs)),
        }
        all_probs = probs if all_probs is None else all_probs + probs

    ensemble = None
    if all_probs is not None and len(per_model) > 0:
        ens = all_probs / len(per_model)
        ensemble = {
            'probs': ens.tolist(),
            'pred_idx': int(np.argmax(ens)),
            'pred_label': ['Healthy', 'Sick'][int(np.argmax(ens))],
            'confidence': float(np.max(ens)),
        }
    return per_model, ensemble


app = Flask(__name__)
app.config['SECRET_KEY'] = 'dev'
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024

MODELS_CACHE: Dict[str, nn.Module] = {}


def get_target_layers(model: nn.Module, model_name: str):
    try:
        if model_name == 'DenseNet121':
            return [model.backbone.features.denseblock4]
        if model_name == 'EfficientNetB0':
            return [model.backbone.features[-1]]
        if model_name == 'ResNet50':
            return [model.backbone.layer4[-1]]
        if model_name == 'EfficientNetB3':
            return [model.backbone.features[-1]]
    except Exception:
        return None
    return None


def pil_to_rgb_float(image: Image.Image):
    arr = np.array(image.convert('RGB')).astype(np.float32) / 255.0
    return arr


def gradcam_overlay(image: Image.Image, model_name: str, model: nn.Module, target_layers, pred_idx: int):
    device = get_device()
    rgb_float = pil_to_rgb_float(image)
    # Use the model's expected input size
    target_size = MODEL_CONFIGS[model_name]['input_size']
    transform = get_transform(target_size)
    input_tensor = transform(image.convert('RGB')).unsqueeze(0).to(device)
    if not CAM_AVAILABLE:
        return None
    cam = GradCAM(model=model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor, [ClassifierOutputTarget(pred_idx)])[0, :]
    # Resize CAM to match original image for overlay
    scale_y = rgb_float.shape[0] / grayscale_cam.shape[0]
    scale_x = rgb_float.shape[1] / grayscale_cam.shape[1]
    if scale_x != 1.0 or scale_y != 1.0:
        grayscale_cam = zoom(grayscale_cam, (scale_y, scale_x), order=1)
    cam_image = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
    cam_pil = Image.fromarray(cam_image)
    buffer = io.BytesIO()
    cam_pil.save(buffer, format='PNG')
    encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return encoded


@app.route('/', methods=['GET', 'POST'])
def index():
    global MODELS_CACHE
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'error')
            return redirect(request.url)
        f = request.files['file']
        if f.filename == '':
            flash('No selected file', 'error')
            return redirect(request.url)
        try:
            filename = secure_filename(f.filename)
            image = Image.open(io.BytesIO(f.read())).convert('RGB')
        except Exception:
            flash('Failed to read image', 'error')
            return redirect(request.url)

        if not MODELS_CACHE:
            MODELS_CACHE = load_models()
        if not MODELS_CACHE:
            flash('No models loaded. Place .pth files under mri/ and reload.', 'error')
            return redirect(request.url)

        per_model, ensemble = predict_image(MODELS_CACHE, image)

        # Threshold settings
        strategy = (request.form.get('strategy') or 'max_prob').strip()
        # Per-model threshold
        try:
            tm_str = request.form.get('threshold_model', '').strip()
            threshold_model = float(tm_str) if tm_str else 0.6
        except Exception:
            threshold_model = 0.6
        # Ensemble threshold
        try:
            te_str = request.form.get('threshold_ensemble', '').strip()
            threshold_ensemble = float(te_str) if te_str else threshold_model
        except Exception:
            threshold_ensemble = threshold_model

        def margin_score(probs: np.ndarray) -> float:
            # confidence margin between top-1 and top-2
            sorted_probs = np.sort(probs)[::-1]
            if sorted_probs.shape[0] >= 2:
                return float(sorted_probs[0] - sorted_probs[1])
            return float(sorted_probs[0])

        def apply_threshold(item, threshold_value: float):
            if item is None:
                return None
            if strategy == 'margin':
                score = margin_score(np.array(item['probs']))
                is_known = score >= threshold_value
            else:
                is_known = item['confidence'] >= threshold_value
            out = dict(item)
            out['display_label'] = item['pred_label'] if is_known else 'Unknown'
            out['threshold_used'] = threshold_value
            out['strategy_used'] = strategy
            return out

        per_model = {k: apply_threshold(v, threshold_model) for k, v in per_model.items()}
        ensemble = apply_threshold(ensemble, threshold_ensemble)

        # Add Grad-CAM overlays per model
        gradcams = {}
        for name, out in per_model.items():
            target_layers = get_target_layers(MODELS_CACHE[name], name)
            if target_layers:
                try:
                    gradcams[name] = gradcam_overlay(image, name, MODELS_CACHE[name], target_layers, out['pred_idx'])
                except Exception:
                    gradcams[name] = None
            else:
                gradcams[name] = None

        return render_template(
            'index.html',
            image_preview=True,
            per_model=per_model,
            ensemble=ensemble,
            gradcams=gradcams,
            strategy=strategy,
            threshold_model=threshold_model,
            threshold_ensemble=threshold_ensemble,
        )

    return render_template('index.html', image_preview=False, strategy='max_prob')


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)


