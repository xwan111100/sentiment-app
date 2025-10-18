import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline
import torch
import os
import zipfile
import shutil
from pathlib import Path

st.set_page_config(page_title="Sentiment (Fine-tuned)", layout="centered")

# -------------------------
# Konfigurasi default
# -------------------------
DEFAULT_LOCAL_MODEL = "finetuned_model"  # folder yang harus ada di project
FALLBACK_MODEL = "indobenchmark/indobert-base-p1"  # fallback (HuggingFace) jika local tidak ada

# -------------------------
# Util: extract uploaded zip to model folder
# -------------------------
def _save_uploaded_model(uploaded_file, dest_folder="uploaded_model"):
    """Save uploaded zip and extract to dest_folder."""
    os.makedirs(dest_folder, exist_ok=True)
    zip_path = os.path.join(dest_folder, "upload.zip")
    with open(zip_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    # extract
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(dest_folder)
    except zipfile.BadZipFile:
        # maybe user uploaded a single folder; try to move files
        raise
    # try to find candidate model dir inside dest_folder
    for candidate in os.listdir(dest_folder):
        cand_path = os.path.join(dest_folder, candidate)
        # a model folder typically contains config.json and tokenizer files
        if os.path.isdir(cand_path) and ("config.json" in os.listdir(cand_path) or "tokenizer.json" in os.listdir(cand_path)):
            return cand_path
    # fallback to dest_folder itself
    return dest_folder

# -------------------------
# Load pipeline (cached)
# -------------------------
@st.cache_resource(show_spinner=False)
def load_pipeline(model_path: str = DEFAULT_LOCAL_MODEL, fallback: str = FALLBACK_MODEL):
    """
    Try to load local model_path; if not exists or fails, try fallback HF model.
    Returns: (pipeline, used_model_path, device)
    """
    device = 0 if torch.cuda.is_available() else -1
    # prefer local model folder
    if os.path.isdir(model_path):
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForSequenceClassification.from_pretrained(model_path)
            pipe = TextClassificationPipeline(model=model, tokenizer=tokenizer, device=device, return_all_scores=False)
            return pipe, model_path, device
        except Exception as e:
            # try fallback if local load fails
            st.warning(f"Failed loading local model '{model_path}': {e}")
    # try fallback HF model
    try:
        tokenizer = AutoTokenizer.from_pretrained(fallback)
        model = AutoModelForSequenceClassification.from_pretrained(fallback)
        pipe = TextClassificationPipeline(model=model, tokenizer=tokenizer, device=device, return_all_scores=False)
        return pipe, fallback, device
    except Exception as e:
        raise RuntimeError(f"Failed to load fallback model '{fallback}': {e}")

# -------------------------
# UI: sidebar
# -------------------------
st.sidebar.title("Model & Pengaturan")
use_local = st.sidebar.checkbox("Gunakan model lokal (./finetuned_model) jika tersedia", value=True)
uploaded = st.sidebar.file_uploader("Upload finetuned_model (zip)", type=["zip"], help="Upload hasil zip dari Colab (finetuned_model.zip).")
model_path_input = st.sidebar.text_input("Atau masukkan HuggingFace repo (opsional)", value="")

# Option to show raw pipeline logs (for debugging)
show_debug = st.sidebar.checkbox("Tampilkan debugging messages", value=False)

# -------------------------
# Handle uploaded model (if any)
# -------------------------
effective_model_path = None
if uploaded is not None:
    try:
        extracted = _save_uploaded_model(uploaded, dest_folder="uploaded_model")
        # copy/move extracted to standard folder so cache reload can pick it up if needed
        final_folder = "finetuned_model_uploaded"
        if os.path.exists(final_folder):
            shutil.rmtree(final_folder)
        shutil.copytree(extracted, final_folder)
        effective_model_path = final_folder
        st.sidebar.success(f"Model uploaded & extracted to: {final_folder}")
    except Exception as e:
        st.sidebar.error(f"Gagal memproses upload model: {e}")

# choose which model location to attempt
if effective_model_path:
    preferred_path = effective_model_path
elif use_local and os.path.isdir(DEFAULT_LOCAL_MODEL):
    preferred_path = DEFAULT_LOCAL_MODEL
elif model_path_input.strip() != "":
    preferred_path = model_path_input.strip()
else:
    preferred_path = FALLBACK_MODEL

# -------------------------
# Load pipeline (with try/except)
# -------------------------
loading_placeholder = st.empty()
with st.spinner("Memuat model... (ini bisa memakan waktu beberapa detik)"):
    try:
        pipe, used_model, device = load_pipeline(model_path=preferred_path, fallback=FALLBACK_MODEL)
        loading_placeholder.success(f"Model dimuat dari: {used_model}  — Device: {'GPU' if device==0 else 'CPU'}")
    except Exception as e:
        loading_placeholder.error("Gagal memuat model: " + str(e))
        st.stop()

if show_debug:
    st.write({"used_model": used_model, "device": "GPU" if device==0 else "CPU"})

# -------------------------
# Main UI
# -------------------------
st.title("🇮🇩 Analisis Sentimen (Fine-tuned)")

st.markdown(
    """
    Masukkan teks ulasan di bawah ini lalu klik **Analisis**.  
    Model yang digunakan: **%s**  
    """ % (used_model)
)

col1, col2 = st.columns([3,1])
with col1:
    text_input = st.text_area("Masukkan teks ulasan:", height=180)
with col2:
    st.metric("Device", "GPU" if device==0 else "CPU")

if st.button("Analisis"):
    if not text_input or text_input.strip() == "":
        st.warning("Silakan masukkan teks terlebih dahulu.")
    else:
        try:
            with st.spinner("Memproses..."):
                outputs = pipe(text_input)
            # outputs example: [{'label':'Positive', 'score':0.98}]
            if not outputs:
                st.error("Model tidak mengembalikan hasil.")
            else:
                out = outputs[0]
                label = out.get("label")
                score = out.get("score", 0.0)
                st.subheader("Hasil Prediksi")
                st.write(f"**Label:** {label}")
                st.write(f"**Confidence:** {score:.4f}")
                # visual bar
                st.progress(min(int(score*100), 100))
                # show raw output if requested
                if show_debug:
                    st.write("Raw:", outputs)
        except Exception as e:
            st.error("Terjadi kesalahan saat prediksi: " + str(e))

# optional: show usage tips
st.markdown("""
---
**Tips deploy**  
- Jika ukuran folder `finetuned_model` besar (>200 MB), pertimbangkan menyimpan model di HuggingFace Hub atau gunakan model distil/quantized untuk latency lebih baik.  
- Di Streamlit Cloud, penyimpanan file harus disertakan dalam repo; untuk model besar, gunakan HF Hub atau simpan di Drive/Cloud Storage.
""")
