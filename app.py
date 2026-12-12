from pathlib import Path
import streamlit as st
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_ID = "sshleifer/distilbart-cnn-6-6"

@st.cache_resource(show_spinner="DistilBART modeli yukleniyor; ilk seferde yaklasik 460 MB indirilebilir...")
def model_yukle():
    local = ROOT / "distilbart_model"
    try:
        tokenizer = AutoTokenizer.from_pretrained(local)
        model = AutoModelForSeq2SeqLM.from_pretrained(local)
    except (OSError, ValueError):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tokenizer, model, device

st.set_page_config(page_title="Metin Ozetleme", page_icon="📝")
st.title("DistilBART ile Metin Ozetleme")
st.write("Ingilizce bir metin gir; onceden egitilmis model kisa ozetini cikarsin.")
text = st.text_area("Ozetlenecek metin", height=260)
max_tokens = st.slider("Ozet uzunlugu icin ust sinir", 40, 150, 100, step=10)
if st.button("Ozetle", type="primary"):
    if not text.strip():
        st.warning("Once ozetlenecek metni gir.")
    else:
        tokenizer, model, device = model_yukle()
        inputs = tokenizer(text, max_length=1024, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            ids = model.generate(**inputs, max_length=max_tokens, min_length=20, num_beams=4, no_repeat_ngram_size=3, length_penalty=2.0, early_stopping=True)
        st.subheader("Ozet")
        st.write(tokenizer.decode(ids[0], skip_special_tokens=True))
st.caption("Model ve kutuphaneler buyuk oldugu icin Streamlit Cloud'da ilk acilis uzun surebilir veya bellek sinirina takilabilir.")
