Breast Cancer Detection via MRI Ensemble Techniques
=======================

Run locally (Streamlit)
-----------

1. Create a virtual environment (optional but recommended).
2. Install requirements:

```
pip install -r requirements.txt
```

3. Place model checkpoints under `mri/` in the project root:

- `mri/mri_densenet121_model.pth`
- `mri/mri_efficientnetB0_model.pth`
- `mri/mri_resnet50_model.pth`
- `mri/mri_efficientnetB3_model.pth`

Both raw `state_dict` and wrapped dict with `model_state_dict` are supported.

4. Start the app:

```
streamlit run app/streamlit_app.py
```

Run locally (Flask)
-------------------

1. Install requirements:

```
pip install -r requirements.txt
```

2. Place model checkpoints under `mri/` as above.

3. Start the Flask server:

```
python app/flask_app.py
```

4. Open `http://localhost:5000`.

Usage
-----

- Upload a JPG/PNG MRI image.
- The app runs all available models, shows per-model predictions and an averaged ensemble prediction.

Notes
-----

- Uses CPU by default; will use CUDA automatically if available.
- Input sizes: 224 for DenseNet121, EfficientNetB0, ResNet50; 300 for EfficientNetB3.

