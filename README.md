# English to Spanish Translator

This project implements an English-to-Spanish neural machine translation system using a custom-trained **Transformer** model in **TensorFlow/Keras**.  
The model is deployed with a **Streamlit** interface, allowing users to input English text and receive instant Spanish translations.

## Highlights
- **Transformer Architecture** - Multi-head attention, positional encoding, and feed-forward layers.  
- **Custom Training** - Trained on English–Spanish sentence pairs.  
- **Pre-Trained Model** - Loads saved weights and vectorizers directly from **GitHub Releases**.  
- **Interactive App** - Streamlit-powered UI for real-time translation: https://english-to-spanish-translator.streamlit.app

## Tech Stack
Python - TensorFlow - Keras - Streamlit - NumPy - Requests

## Run locally

```bash
pip install -r requirements.txt
streamlit run app/translator_app.py
```

The first translation downloads the vectorizers and model weights from the [v1.0 GitHub Release](https://github.com/shanalishah/english-to-spanish-translator/releases/tag/v1.0). No API key or Streamlit secret is required.

## Streamlit Community Cloud

1. Deploy `app/translator_app.py` from this repository.
2. In **Advanced settings**, choose **Python 3.12** or **Python 3.13**. Community Cloud ignores `runtime.txt`.
3. After dependency changes, reboot the app so Cloud reinstalls packages from `requirements.txt`.

`requirements.txt` pins `tensorflow-cpu==2.22.1` and `numpy<2.6`. NumPy 2.6.0 currently breaks `import tensorflow` on TensorFlow 2.22.1.
