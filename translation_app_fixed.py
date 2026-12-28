import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# TensorFlow is required to load the trained .keras model.
# Import only the Keras objects used by this app; the direct `tf` import
# was unused and has been removed.
try:
    from tensorflow.keras.layers import Input
    from tensorflow.keras.models import Model, load_model
except ModuleNotFoundError as exc:
    st.error(
        "TensorFlow could not be imported in this Streamlit environment. "
        f"Missing module: {exc.name!r}."
    )
    st.info(
        "Install the dependencies from requirements.txt and set the app's "
        "Python version to 3.11 in Streamlit Community Cloud, then reboot "
        "the app. This translation model cannot run without TensorFlow."
    )
    st.stop()

# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="Mozhi | English → Tamil",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Noto+Sans+Tamil:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', 'Noto Sans Tamil', sans-serif; }
.stApp { background: radial-gradient(circle at 8% 0%, #e6f4ef 0, transparent 32%), #f7f9fc; }
.block-container { max-width: 1120px; padding-top: 2.2rem; padding-bottom: 3rem; }
.hero { padding: 2rem 2.2rem; border-radius: 24px; background: linear-gradient(120deg,#102b2b,#1d5148 60%,#347b68); color: white; margin-bottom: 1.4rem; }
.hero h1 { font-size: 2.45rem; margin: .3rem 0 .4rem; color: white; }
.hero p { color: #d7eee7; font-size: 1.05rem; margin-bottom: 0; }
.eyebrow { text-transform: uppercase; letter-spacing: .18em; font-size: .72rem; font-weight: 700; color: #a9dfcb; }
.result { background: white; border: 1px solid #e5eae8; border-radius: 20px; padding: 1.4rem 1.5rem; min-height: 150px; box-shadow: 0 8px 28px rgba(20,50,40,.05); }
.tamil { font-family: 'Noto Sans Tamil', sans-serif; font-size: 2.1rem; font-weight: 600; color: #164d40; line-height: 1.65; overflow-wrap: anywhere; }
.small-label { color: #718078; font-size: .76rem; text-transform: uppercase; letter-spacing: .12em; font-weight: 700; }
.note { background: #eef5f2; border-left: 4px solid #4a967d; padding: .85rem 1rem; border-radius: 10px; color: #29483e; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = Path("en_ta_nmt_model.keras")
VOCAB_PATH = Path("nmt_vocab.json")
DATA_PATH = Path("english_tamil_dataset.csv")
START_TOKEN = "\t"
END_TOKEN = "\n"

@st.cache_resource(show_spinner="Loading your translation model…")
def load_assets():
    if not MODEL_PATH.exists() or not VOCAB_PATH.exists():
        raise FileNotFoundError(
            "Required model files were not found. Add both "
            "'en_ta_nmt_model.keras' and 'nmt_vocab.json' to the same folder "
            "as this Streamlit entrypoint in your GitHub repository."
        )
    with VOCAB_PATH.open("r", encoding="utf-8") as f:
        vocab = json.load(f)
    trained = load_model(MODEL_PATH, compile=False)
    required_keys = {
        "latent_dim", "eng_char2idx", "tam_char2idx", "tam_idx2char",
        "idx2pos", "max_eng_len", "max_tam_len"
    }
    missing_keys = required_keys.difference(vocab)
    if missing_keys:
        raise ValueError(
            "nmt_vocab.json is missing these keys: "
            + ", ".join(sorted(missing_keys))
            + ". Re-run the notebook save-model cell and upload the new JSON file."
        )
    latent_dim = int(vocab["latent_dim"])

    enc_in = Input(shape=(None,), name="inf_enc_in")
    enc_emb = trained.get_layer("encoder_embedding")(enc_in)
    _, h, c = trained.get_layer("encoder_lstm")(enc_emb)
    pos_probs = trained.get_layer("pos_output")(h)
    encoder = Model(enc_in, [h, c, pos_probs])

    dec_in = Input(shape=(None,), name="inf_dec_in")
    state_h = Input(shape=(latent_dim,), name="dec_state_h")
    state_c = Input(shape=(latent_dim,), name="dec_state_c")
    d_emb = trained.get_layer("decoder_embedding")(dec_in)
    d_out, d_h, d_c = trained.get_layer("decoder_lstm")(
        d_emb, initial_state=[state_h, state_c]
    )
    d_probs = trained.get_layer("decoder_dense")(d_out)
    decoder = Model([dec_in, state_h, state_c], [d_probs, d_h, d_c])
    return encoder, decoder, vocab

def translate_word(word, encoder, decoder, vocab):
    word = word.strip().lower()
    eng_map = vocab["eng_char2idx"]
    tam_map = vocab["tam_char2idx"]
    reverse_tam = {int(k): v for k, v in vocab["tam_idx2char"].items()}
    reverse_pos = {int(k): v for k, v in vocab["idx2pos"].items()}
    max_eng_len = int(vocab["max_eng_len"])
    max_tam_len = int(vocab["max_tam_len"])

    if not word:
        return "", "", "Please enter an English word."
    unknown = sorted(set(ch for ch in word if ch not in eng_map))
    if unknown:
        return "", "", "This input contains characters not present in the training vocabulary."
    if len(word) > max_eng_len:
        return "", "", f"Please enter {max_eng_len} characters or fewer."

    seq = np.zeros((1, max_eng_len), dtype="int32")
    for i, ch in enumerate(word):
        seq[0, i] = eng_map[ch]

    h, c, pos_probs = encoder.predict(seq, verbose=0)
    predicted_pos = reverse_pos[int(np.argmax(pos_probs[0]))]

    start_idx = tam_map.get(START_TOKEN)
    if start_idx is None:
        return "", predicted_pos, "The Tamil start token is missing from the vocabulary."

    target = np.array([[start_idx]], dtype="int32")
    states = [h, c]
    output = []
    for _ in range(max_tam_len):
        probs, h, c = decoder.predict([target, states[0], states[1]], verbose=0)
        idx = int(np.argmax(probs[0, -1, :]))
        char = reverse_tam.get(idx, "")
        if idx == 0 or char == END_TOKEN:
            break
        output.append(char)
        target = np.array([[idx]], dtype="int32")
        states = [h, c]
    return "".join(output), predicted_pos, None

# ---------------------------------------------------------
# Header and model
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">A small language bridge · English to Tamil</div>
  <h1>மொழி <span style="font-weight:400">/ Mozhi</span></h1>
  <p>Explore English words in Tamil, powered by a character-level Encoder–Decoder LSTM.</p>
</div>
""", unsafe_allow_html=True)

try:
    encoder, decoder, vocab = load_assets()
except Exception as exc:
    st.error(str(exc))
    st.info("Run the training notebook first, then place the two generated model files beside app.py.")
    st.stop()

# Optional dataset statistics and reference lookup
dataset = None
if DATA_PATH.exists():
    try:
        dataset = pd.read_csv(DATA_PATH, encoding="utf-8")
        needed = {"english", "tamil", "pos"}
        if not needed.issubset(dataset.columns):
            dataset = None
        else:
            dataset = dataset.dropna(subset=["english", "tamil", "pos"]).copy()
            dataset["english"] = dataset["english"].astype(str).str.strip().str.lower()
    except Exception:
        dataset = None

count = len(dataset) if dataset is not None else None
m1, m2, m3 = st.columns(3)
with m1:
    st.metric("Training vocabulary", f"{count:,}" if count is not None else "—", "dataset entries" if count is not None else "CSV not added")
with m2:
    st.metric("Translation model", "LSTM", "character-level")
with m3:
    st.metric("Additional task", "POS", "part-of-speech prediction")

st.write("")
left, right = st.columns([1.05, .95], gap="large")
with left:
    st.subheader("Translate a word")
    st.caption("Enter one English word to get the model's Tamil prediction.")
    with st.form("translation_form", clear_on_submit=False):
        word = st.text_input("English word", placeholder="e.g. beautiful", max_chars=80)
        submitted = st.form_submit_button("Translate  →", use_container_width=True, type="primary")
    if submitted:
        result, pos, error = translate_word(word, encoder, decoder, vocab)
        if error:
            st.warning(error)
        elif not result:
            st.warning("The model did not produce a Tamil output for this word.")
        else:
            st.markdown(f"""
            <div class="result">
              <div class="small-label">Tamil translation</div>
              <div class="tamil">{result}</div>
              <div style="margin-top:.7rem;color:#718078;font-size:.9rem">Predicted part of speech: <b>{pos}</b></div>
            </div>
            """, unsafe_allow_html=True)
            if dataset is not None:
                matches = dataset[dataset["english"] == word.strip().lower()]
                if not matches.empty:
                    ref = str(matches.iloc[0]["tamil"])
                    if ref != result:
                        st.caption(f"Dataset reference: {ref}")
    else:
        st.markdown("""
        <div class="result">
          <div class="small-label">Your translation appears here</div>
          <div style="font-size:1.05rem;color:#89958f;margin-top:1rem">Type a word above and select Translate.</div>
        </div>
        """, unsafe_allow_html=True)

with right:
    st.subheader("About this project")
    st.write(
        "This project uses a multi-task sequence-to-sequence LSTM. "
        "The encoder reads English characters; the decoder generates Tamil characters. "
        "A second output predicts the English word's part of speech (POS)."
    )
    st.markdown("""
    <div class="note">
      <b>Project scope</b><br>
      The model is trained on a limited, curated vocabulary. It is an educational
      prototype for word-level translation, not a full sentence translator or a
      replacement for a professional translation service.
    </div>
    """, unsafe_allow_html=True)

st.divider()
st.subheader("Explore the vocabulary")
if dataset is not None:
    st.caption("Search the words included in the training CSV. This section makes the dataset transparent to visitors.")
    search = st.text_input("Find an English or Tamil word", placeholder="Search vocabulary…")
    view = dataset[["english", "tamil", "pos"]].copy()
    if search.strip():
        q = search.strip()
        view = view[
            view["english"].str.contains(q, case=False, na=False)
            | view["tamil"].astype(str).str.contains(q, na=False)
        ]
    st.dataframe(
        view.rename(columns={"english": "English", "tamil": "Tamil", "pos": "Part of speech"}),
        use_container_width=True,
        hide_index=True,
        height=300,
    )
    st.caption(f"Showing {len(view):,} matching entries.")
else:
    st.info("To show the actual vocabulary here, add english_tamil_dataset.csv (with english, tamil and pos columns) to the repository. The app will then display searchable entries.")

st.divider()
st.caption("Built as an English–Tamil Neural Machine Translation and POS-tagging learning project.")
