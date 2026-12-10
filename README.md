# SurfaceGuard AI - demo app

Streamlit app for the DLGenAI Project 26T3 (industrial surface anomaly segmentation).
Upload a steel strip image and the app marks four defect types at pixel level.

- Models: U-Net from scratch, U-Net with EfficientNet-B4, SegFormer-B2 (final = weighted ensemble of the last two)
- Pipeline: 4-view flip TTA, weighted probability average, per-defect threshold, blob filter, RLE output
- Weights are downloaded from the Hugging Face model repo set in `deploy_config.json`

Run locally: `pip install -r requirements.txt` then `streamlit run streamlit_app.py`
