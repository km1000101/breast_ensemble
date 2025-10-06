import os
import io
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

import streamlit as st


@st.cache_resource
def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class DenseNet121Classifier(nn.Module):
    def __init__(self, num_classes=2, dropout_rate=0.5):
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
    def __init__(self, num_classes=2, dropout_rate=0.5):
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
    def __init__(self, num_classes=2, dropout_rate=0.5):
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
    def __init__(self, num_classes=2, dropout_rate=0.5):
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


@st.cache_resource(show_spinner=False)
def load_models():
    device = get_device()
    models_dict = {}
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


def get_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def predict_image(models_dict, image: Image.Image):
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


def main():
    st.set_page_config(page_title='Breast MRI Ensemble', page_icon='🩺', layout='centered')
    st.title('Breast Cancer Detection (MRI) – Ensemble Inference')
    st.caption('Models: DenseNet121, EfficientNetB0, ResNet50, EfficientNetB3')

    with st.sidebar:
        st.header('Models loaded')
        models_dict = load_models()
        if not models_dict:
            st.error('No models found. Place .pth files under mri/ and reload.')
        else:
            for name in MODEL_CONFIGS.keys():
                st.checkbox(name, value=(name in models_dict), disabled=True)

    uploaded = st.file_uploader('Upload an MRI image (JPG/PNG)', type=['jpg', 'jpeg', 'png'])
    if uploaded is None:
        st.info('Upload an image to run inference.')
        return

    try:
        image = Image.open(io.BytesIO(uploaded.read())).convert('RGB')
    except Exception:
        st.error('Failed to read image file.')
        return

    st.image(image, caption='Input image', use_column_width=True)

    with st.spinner('Running inference...'):
        per_model, ensemble = predict_image(models_dict, image)

    if not per_model:
        st.error('No models available for prediction.')
        return

    st.subheader('Per-model predictions')
    cols = st.columns(2)
    for i, (name, out) in enumerate(per_model.items()):
        with cols[i % 2]:
            st.markdown(f'**{name}**')
            st.progress(out['confidence'])
            st.write(f"Prediction: {out['pred_label']} ({out['confidence']*100:.2f}%)")
            st.write(f"Probs: Healthy={out['probs'][0]:.3f}, Sick={out['probs'][1]:.3f}")

    if ensemble is not None:
        st.subheader('Ensemble prediction (average)')
        st.progress(ensemble['confidence'])
        st.write(f"Prediction: {ensemble['pred_label']} ({ensemble['confidence']*100:.2f}%)")
        st.write(f"Probs: Healthy={ensemble['probs'][0]:.3f}, Sick={ensemble['probs'][1]:.3f}")


if __name__ == '__main__':
    main()


