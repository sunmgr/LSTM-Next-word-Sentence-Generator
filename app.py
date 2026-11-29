import json
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

st.set_page_config(
    page_title="LSTM Next-Word & Sentence Generator",
    page_icon="✍️",
    layout="centered",
)

MODEL_PATH = "lstm_next_word.keras"
WORD_INDEX_PATH = "tokenizer_word_index.json"
CONFIG_PATH = "model_config.json"


@st.cache_resource
def load_nlp_assets(
    model_path: str = MODEL_PATH,
    word_index_path: str = WORD_INDEX_PATH,
    config_path: str = CONFIG_PATH,
):
    model = load_model(model_path)

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    with open(word_index_path, "r", encoding="utf-8") as f:
        word_index = json.load(f)

    # JSON keys are strings; ensure values are ints
    word_index = {k: int(v) for k, v in word_index.items()}

    tokenizer = Tokenizer(
        num_words=config.get("num_words", 10000),
        oov_token=config.get("oov_token", "<OOV>"),
    )
    tokenizer.word_index = word_index
    tokenizer.index_word = {idx: word for word, idx in word_index.items()}

    return model, tokenizer, int(config["max_sequence_len"])


def predict_top_next_words(model, tokenizer, max_sequence_len, seed_text, top_k=5):
    token_list = tokenizer.texts_to_sequences([seed_text.lower()])[0]
    if not token_list:
        return []

    padded = pad_sequences(
        [token_list], maxlen=max_sequence_len - 1, padding="pre"
    )
    probs = model.predict(padded, verbose=0)[0]

    top_indices = np.argsort(probs)[::-1]
    results = []
    for idx in top_indices:
        word = tokenizer.index_word.get(int(idx), "")
        if not word or word == tokenizer.oov_token:
            continue
        results.append((word, float(probs[idx])))
        if len(results) >= top_k:
            break
    return results


def generate_continuation(
    model, tokenizer, max_sequence_len, seed_text, next_words=15, temperature=0.8
):
    current_text = seed_text.strip()
    generated_words = []

    for _ in range(next_words):
        combined_input = f"{current_text} {' '.join(generated_words)}".strip().lower()
        token_list = tokenizer.texts_to_sequences([combined_input])[0]
        if not token_list:
            break

        padded = pad_sequences(
            [token_list], maxlen=max_sequence_len - 1, padding="pre"
        )
        preds = model.predict(padded, verbose=0)[0].astype("float64")

        # Temperature scaling
        temp = max(temperature, 1e-3)
        scaled_logits = np.log(preds + 1e-8) / temp
        exp_preds = np.exp(scaled_logits - np.max(scaled_logits))
        scaled_probs = exp_preds / np.sum(exp_preds)

        predicted_id = int(np.random.choice(len(scaled_probs), p=scaled_probs))
        output_word = tokenizer.index_word.get(predicted_id, "")

        if not output_word or output_word == tokenizer.oov_token:
            continue
        generated_words.append(output_word)

    full_text = f"{current_text} {' '.join(generated_words)}".strip()
    return full_text, " ".join(generated_words)


# --- UI Layout ---
st.title("LSTM Next-Word & Sentence Generator")
st.caption("Powered by your trained TensorFlow/Keras LSTM language model")

with st.sidebar:
    st.header("Generation Settings")
    next_words = st.slider("Words to generate", min_value=1, max_value=50, value=15)
    temperature = st.slider(
        "Temperature (creativity)",
        min_value=0.2,
        max_value=1.5,
        value=0.8,
        step=0.1,
        help="Lower = more predictable/focused; Higher = more varied/random",
    )
    top_k = st.slider("Top next-word candidates", min_value=3, max_value=10, value=5)

try:
    model, tokenizer, max_sequence_len = load_nlp_assets()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.info(
        "Make sure `lstm_next_word.keras`, `tokenizer_word_index.json`, and "
        "`model_config.json` are in the same folder as `app.py`."
    )
    st.stop()

seed_text = st.text_input(
    "Enter starting words / phrase",
    value="artificial intelligence is",
    placeholder="Type a few words to continue...",
)

col1, col2 = st.columns([1, 1])
with col1:
    gen_clicked = st.button("Generate Continuation", type="primary", use_container_width=True)
with col2:
    predict_clicked = st.button("Show Next-Word Candidates", use_container_width=True)

if gen_clicked or seed_text:
    if seed_text.strip():
        full_sentence, added_part = generate_continuation(
            model=model,
            tokenizer=tokenizer,
            max_sequence_len=max_sequence_len,
            seed_text=seed_text,
            next_words=next_words,
            temperature=temperature,
        )
        st.subheader("Generated Output")
        st.markdown(f"**{seed_text.strip()}** {added_part}")
        with st.expander("View full text"):
            st.write(full_sentence)

if predict_clicked and seed_text.strip():
    candidates = predict_top_next_words(
        model, tokenizer, max_sequence_len, seed_text, top_k=top_k
    )
    st.subheader("Top Next-Word Predictions")
    if candidates:
        st.dataframe(
            [{"Next Word": w, "Probability": round(p, 4)} for w, p in candidates],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("No known vocabulary tokens matched your input.")