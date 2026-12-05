# Urdu Podcast Emotion & Trend Analyzer 

## Setup
1. Run Cells 5–16 of `phase2_pipeline.ipynb` on Colab GPU.
2. Download **only** the trained model weights + config from Google Drive (`DLP_PHASE_2/phase2_cache/streamlit_weights/`):
   - `context_emotion_model.pt` *(best 12-class model — recommended; `app.py` also supports `emotion_classifier.pt` as fallback)*
   - `model_config.json`
3. Place them in `streamlit_app/weights/`.
4. **Do NOT upload any dataset CSVs, audio files, or labels** to your Streamlit repository.

https://urdupodcast.streamlit.app/


## Run Locally / Deploy
```bash
pip install -r requirements.txt
streamlit run app.py
```
Test using a held-out `test` episode CSV from `cleaned_fixed/` (not seen during training).
