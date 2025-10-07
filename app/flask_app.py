import os
import io
from typing import Dict, Tuple

from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import base64
import re

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False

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
    votes_sick = 0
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
        votes_sick += 1 if int(np.argmax(probs)) == 1 else 0

    ensemble = None
    if all_probs is not None and len(per_model) > 0:
        ens = all_probs / len(per_model)
        ensemble = {
            'probs': ens.tolist(),
            'pred_idx': int(np.argmax(ens)),
            'pred_label': ['Healthy', 'Sick'][int(np.argmax(ens))],
            'confidence': float(np.max(ens)),
        }
    # Add agreement metrics
    num_models = len(per_model)
    if num_models > 0:
        agree_frac = max(votes_sick, num_models - votes_sick) / float(num_models)
    else:
        agree_frac = 0.0
    return per_model, ensemble, {
        'num_models': num_models,
        'votes_sick': votes_sick,
        'agree_fraction': agree_frac,
    }


app = Flask(__name__)
app.config['SECRET_KEY'] = 'dev'
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024
app.config['GEMINI_API_KEY'] = os.environ.get('GEMINI_API_KEY')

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
        selected_modality = request.form.get('modality', 'MRI')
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

        # For modalities other than MRI, gracefully inform the user (models not wired yet)
        if selected_modality != 'MRI':
            flash(f'{selected_modality} support is coming soon. Currently enabled: MRI.', 'warning')
            return render_template(
                'index.html',
                image_preview=False,
                strategy='max_prob',
                selected_modality=selected_modality,
            )

        if not MODELS_CACHE:
            MODELS_CACHE = load_models()
        if not MODELS_CACHE:
            flash('No models loaded. Place .pth files under mri/ and reload.', 'error')
            return redirect(request.url)

        per_model, ensemble, agreement_stats = predict_image(MODELS_CACHE, image)

        # Threshold settings
        strategy = 'max_prob'
        # Fixed defaults (no user inputs)
        min_agreement = 0.6
        threshold_model = 0.75
        threshold_ensemble = 0.75

        def margin_score(probs: np.ndarray) -> float:
            # confidence margin between top-1 and top-2
            sorted_probs = np.sort(probs)[::-1]
            if sorted_probs.shape[0] >= 2:
                return float(sorted_probs[0] - sorted_probs[1])
            return float(sorted_probs[0])

        def entropy_score(probs: np.ndarray) -> float:
            eps = 1e-12
            p = np.clip(probs, eps, 1.0)
            return float(-np.sum(p * np.log(p)))

        def apply_threshold(item, threshold_value: float, context: Dict = None):
            if item is None:
                return None
            unknown_reason = None
            if strategy == 'margin':
                score = margin_score(np.array(item['probs']))
                is_known = score >= threshold_value
                if not is_known:
                    unknown_reason = f"Low margin ({score:.3f} < {threshold_value:.3f})"
            elif strategy == 'entropy':
                ent = entropy_score(np.array(item['probs']))
                # Lower entropy = more certain. Unknown if entropy exceeds threshold
                is_known = ent <= threshold_value
                if not is_known:
                    unknown_reason = f"High entropy ({ent:.3f} > {threshold_value:.3f})"
            elif strategy == 'agreement':
                # Use global agreement across models
                agree_fraction = (context or {}).get('agree_fraction', 0.0)
                is_known = agree_fraction >= min_agreement
                if not is_known:
                    unknown_reason = f"Low agreement ({agree_fraction:.2f} < {min_agreement:.2f})"
            else:
                is_known = item['confidence'] >= threshold_value
                if not is_known:
                    unknown_reason = f"Low confidence ({item['confidence']:.3f} < {threshold_value:.3f})"
            out = dict(item)
            out['display_label'] = item['pred_label'] if is_known else 'Unknown'
            out['threshold_used'] = threshold_value
            out['strategy_used'] = strategy
            if not is_known and unknown_reason:
                out['unknown_reason'] = unknown_reason
            return out

        per_model = {k: apply_threshold(v, threshold_model, agreement_stats) for k, v in per_model.items()}
        ensemble = apply_threshold(ensemble, threshold_ensemble, agreement_stats)

        # Build lightweight clinical insights from ensemble confidence and agreement
        def build_clinical_insights(per_model_dict, ensemble_dict, agreement_dict):
            if not ensemble_dict:
                return None
            ens_conf = ensemble_dict.get('confidence', 0.0)
            agree = (agreement_dict or {}).get('agree_fraction', 0.0)
            # Aggregate model certainty via average margin
            margins = []
            entropies = []
            for item in per_model_dict.values():
                probs = np.array(item['probs'])
                margins.append(margin_score(probs))
                entropies.append(entropy_score(probs))
            avg_margin = float(np.mean(margins)) if margins else 0.0
            avg_entropy = float(np.mean(entropies)) if entropies else 0.0

            # Risk categorization by ensemble confidence with agreement as moderator
            if ens_conf >= 0.9 and agree >= 0.75:
                risk = 'High'
                action = 'Recommend urgent diagnostic workup and targeted imaging.'
            elif ens_conf >= 0.75 and agree >= 0.6:
                risk = 'Elevated'
                action = 'Recommend additional diagnostic imaging and clinical correlation.'
            elif ens_conf <= 0.25 and agree >= 0.6:
                risk = 'Low'
                action = 'Findings likely benign; consider routine surveillance per protocol.'
            else:
                risk = 'Indeterminate'
                action = 'Ambiguous evidence; consider second reader, additional views, or short-interval follow-up.'

            # Uncertainty flags
            flags = []
            if agree < 0.6:
                flags.append(f"Low inter-model agreement ({agree*100:.0f}%)")
            if avg_margin < 0.2:
                flags.append(f"Small class margin (avg {avg_margin:.2f})")
            if avg_entropy > 0.6:
                flags.append(f"High predictive entropy (avg {avg_entropy:.2f})")

            summary = (
                f"Ensemble confidence {ens_conf*100:.0f}% | Agreement {agree*100:.0f}% | "
                f"Avg margin {avg_margin:.2f} | Avg entropy {avg_entropy:.2f}"
            )

            return {
                'risk_category': risk,
                'suggested_action': action,
                'evidence_summary': summary,
                'flags': flags,
            }

        clinical_insights = build_clinical_insights(per_model, ensemble, agreement_stats)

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
            agreement=agreement_stats,
            insights=clinical_insights,
            gradcams=gradcams,
            strategy=strategy,
            threshold_model=threshold_model,
            threshold_ensemble=threshold_ensemble,
            min_agreement=min_agreement,
            selected_modality=selected_modality,
        )

    return render_template('index.html', image_preview=False, strategy='max_prob', selected_modality='MRI')


def _is_breast_project_related(text: str) -> bool:
    if not text:
        return False
    t = text.lower()
    keywords = [
        # Clinical/topic
        'breast', 'cancer', 'tumor', 'tumour', 'lesion', 'benign', 'malignant', 'bi-rads', 'birads',
        'mammography', 'mammogram', 'ultrasound', 'thermography', 'mri', 'contrast', 'dicom', 'radiology',
        # Project/app specific
        'ensemble', 'grad-cam', 'cam', 'heatmap', 'confidence', 'probabilities', 'threshold', 'agreement',
        'insights', 'risk', 'models', 'checkpoint', 'pth', 'torch', 'pytorch', 'flask', 'frontend', 'ui',
        'densenet121', 'efficientnet', 'resnet50', 'efficientnetb0', 'efficientnetb3',
        # Data/usage
        'upload', 'analysis', 'prediction', 'inference', 'healthy', 'sick', 'result', 'explainability',
    ]
    return any(k in t for k in keywords)


def _build_system_instruction() -> str:
    return (
        "You are an assistant for a Breast Imaging AI project. Only answer questions that are directly "
        "related to: breast cancer; breast imaging (MRI, ultrasound, mammography, thermography); this app's "
        "functionality, models (DenseNet121, EfficientNetB0/B3, ResNet50), Grad-CAM overlays, ensemble logic, "
        "confidence thresholds, agreement metrics, and responsible clinical caveats. If asked anything else, "
        "politely refuse and steer back to breast cancer and this project. Keep responses concise and factual."
    )


@app.route('/api/chat', methods=['POST'])
def api_chat():
    if not GEMINI_AVAILABLE:
        return jsonify({'error': 'Gemini SDK not available on server'}), 500

    api_key = app.config.get('GEMINI_API_KEY')
    if not api_key:
        return jsonify({'error': 'GEMINI_API_KEY not configured on server'}), 500

    try:
        data = request.get_json(force=True) or {}
    except Exception:
        return jsonify({'error': 'Invalid JSON body'}), 400

    user_message = (data.get('message') or '').strip()
    history = data.get('history') or []

    if not user_message:
        return jsonify({'error': 'Message is required'}), 400

    # Topic guard: only allow breast cancer / project-related questions
    if not _is_breast_project_related(user_message):
        return jsonify({
            'reply': (
                'I can only answer questions about breast cancer, breast imaging (MRI, ultrasound, '
                'mammography, thermography), or this project’s models, results, and UI. '
                'Please ask something related to those topics.'
            )
        }), 200

    try:
        genai.configure(api_key=api_key)
        # Prefer a recent Flash model; fall back if unavailable in environment
        preferred_models = [
            'gemini-2.0-flash',
            'gemini-1.5-flash',
        ]
        model_name = preferred_models[0]
        model = None
        for name in preferred_models:
            try:
                model = genai.GenerativeModel(name)
                model_name = name
                break
            except Exception:
                model = None
        if model is None:
            return jsonify({'error': 'No suitable Gemini Flash model available'}), 500

        system_instruction = _build_system_instruction()

        # Build prompt with brief chat history (truncate to last 6 turns to keep context small)
        turns = []
        for h in history[-6:]:
            role = (h.get('role') or '').lower()
            content = (h.get('content') or '').strip()
            if not content:
                continue
            if role == 'user':
                turns.append({"role": "user", "parts": [content]})
            else:
                turns.append({"role": "model", "parts": [content]})
        turns.append({"role": "user", "parts": [user_message]})

        response = model.generate_content([
            {"role": "user", "parts": [system_instruction]},
            *turns
        ])

        text = (getattr(response, 'text', None) or '').strip()
        if not text and hasattr(response, 'candidates'):
            for c in response.candidates or []:
                parts = getattr(getattr(c, 'content', None), 'parts', None)
                if parts:
                    text = ''.join(str(p.text) if hasattr(p, 'text') else str(p) for p in parts).strip()
                    if text:
                        break

        if not text:
            text = 'Sorry, I could not produce a response right now.'

        # Post-filter: ensure reply still respects scope
        if not _is_breast_project_related(text):
            text = (
                'Let’s focus on breast cancer, breast imaging, or this project’s models and results. '
                'What would you like to know about those?'
            )

        return jsonify({'reply': text, 'model': model_name})
    except Exception as e:
        return jsonify({'error': 'Chat failed', 'detail': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)


