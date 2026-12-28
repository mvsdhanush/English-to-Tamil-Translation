# English to Tamil Neural Machine Translation + POS Tagging

An Anaconda Jupyter Notebook project that translates English words and short phrases into **Tamil (தமிழ்)** and predicts each word's **Part of Speech (POS)** using a multi-task **Encoder-Decoder LSTM** model.

## Project Files

- `english_tamil_dataset.csv` — Parallel English-to-Tamil dataset (`30,000` rows × `6` columns: `english`, `tamil`, `pos`, `category`, `example_en`, `example_ta`).
- `English_to_Tamil_NMT.ipynb` — End-to-end Jupyter Notebook (dataset loading, character & POS vocabularies, multi-task Seq2Seq LSTM training, translation + POS inference, loss plot, and `model.save`).
- `en_ta_nmt_model.keras` — Trained Keras multi-task model saved by the notebook.
- `nmt_vocab.json` — Character and POS label mappings plus sequence length metadata.
- `README.md` — Project documentation.

## Model Architecture

1. **Encoder**: `Input` → `Embedding(64, mask_zero=True)` → `LSTM(256, return_state=True)` producing `(h, c)`.
2. **POS Head**: `Dense(num_pos, softmax)` attached to encoder state `h` to predict the word's POS (`noun`, `verb`, `adjective`, `adverb`, `numeral`, `pronoun`, `postposition`, `particle`, `conjunction`, `expression`).
3. **Decoder**: `Input` → `Embedding(64, mask_zero=True)` → `LSTM(256)` initialized with `(h, c)` → `Dense(tam_vocab, softmax)`.
4. **Inference**: `translate_en_to_ta(text)` returns `(tamil_translation, predicted_pos)`.

## How to Run in Anaconda Jupyter Notebook

1. Activate the `datascience` Conda environment:
   ```bash
   conda activate datascience
   ```
2. Open the notebook:
   ```bash
   jupyter notebook English_to_Tamil_NMT.ipynb
   ```
3. Run all cells (`Kernel -> Restart & Run All`) to train, evaluate, save `en_ta_nmt_model.keras`, and test predictions with `translate_en_to_ta("water")`.
