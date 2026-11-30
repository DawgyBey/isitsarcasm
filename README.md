# isitSarcasm

A simple web app that tells whether a sentence is sarcastic or not. Type a sentence, click **Check**, and the model shows the result with a confidence percentage.

The model is trained on about 42,500 sentences from five public sarcasm datasets. It reaches about **71.24% accuracy** on a held-out test set.

## How it works

1. The text is cleaned (lowercase, links and usernames removed, only letters, numbers, spaces, `!` and `?` kept).
2. The cleaned text is turned into numbers with **TF-IDF** (single words, word pairs, and character sequences).
3. A **Logistic Regression** model gives the probability that the sentence is sarcastic.
4. A **Flask** backend sends the result to a plain HTML page.

## Project structure

```
sarcasm-app/
├── app.py              # Flask web server
├── train.py            # trains the model and saves it
├── text_utils.py       # text cleaning function (used by both files)
├── requirements.txt    # Python libraries
├── templates/
│   └── index.html      # the web page
└── data/               # included training datasets
```

## Datasets

The six datasets used for training are included in `data/`. The 244 MB
`train-balanced-sarcasm.csv` file is stored with Git LFS; install Git LFS before
cloning so it is downloaded with the repository. If you already cloned without
Git LFS, install it and run `git lfs pull` from the repository directory.

Git LFS is available at https://git-lfs.com/. After installing it, enable it
for your user with:

```bash
git lfs install
```

| File(s) in `data/` | Dataset | Original source |
|---|---|---|
| `train-balanced-sarcasm.csv` | Sarcasm on Reddit (based on SARC) | Kaggle: search "Sarcasm on Reddit" |
| `Sarcasm_Headlines_Dataset.json` | News Headlines Dataset for Sarcasm Detection | https://github.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection (also on Kaggle) |
| `train.En.csv` | iSarcasmEval (SemEval-2022 Task 6), English training file | https://github.com/iabufarha/iSarcasmEval |
| `GEN-sarc-notsarc.csv`, `HYP-sarc-notsarc.csv`, `RQ-sarc-notsarc.csv` | Sarcasm Corpus V2 | https://github.com/soraby/sarcasm2 |
| (loaded automatically from the web) | Sarcasm tweets from Hugging Face | https://huggingface.co/datasets/nikesh66/Sarcasm-dataset |

If a file is missing, `train.py` skips that dataset and trains on the rest.

Each dataset has its own license and citation request, so please check them before reusing or publishing anything.

## Setup

You need Python 3.9 or newer.

```bash
# 1. Go into the project folder
cd isitsarcasm

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate

# 3. Install the libraries
pip install -r requirements.txt
```

## Usage

**Step 1: Train the model** (only needed once, or when you change the data):

```bash
python train.py
```

This prints the accuracy and creates two files: `sarcasm_model.pkl` and `tfidf_vectorizer.pkl`.

**Step 2: Start the website:**

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

Press `Ctrl + C` in the terminal to stop the server.

## Results

| Version | Accuracy |
|---|---|
| TF-IDF (single words) + Logistic Regression | 69.3% |
| TF-IDF (words and character sequences) + Logistic Regression | **71.24%** |

Test set: 8,501 sentences (20% of the combined data). Precision and recall are balanced for both classes (about 0.70).

## Example sentences to try

Likely sarcastic:
- Oh great, another Monday meeting. Just what I needed.
- I just love it when my phone dies at 1% right before an important call.

Likely not sarcastic:
- The class starts at 10 am tomorrow in room 204.
- Thank you so much for your help, I really appreciate it.

## Limitations

- The model only looks at **words**, not tone, context or the conversation around a sentence. Sarcasm that depends on the situation is often missed.
- Very short sentences like "Thanks a lot." are hard because the tone decides the meaning.
- The training data mixes Reddit, headlines and tweets, so results depend on how similar a sentence is to those styles.
- The labels in some datasets are noisy (for example, Reddit comments marked with `/s`).

## Future work

- Try a transformer model (such as DistilBERT) for better accuracy.
- Add sentiment features (for example VADER) to catch "positive words, negative situation" sarcasm.
- Deploy the app online.

## Built with

Python, scikit-learn, pandas, Flask, HTML/CSS/JavaScript

## Credits

- Khodak, Saunshi and Vodrahalli, *A Large Self-Annotated Corpus for Sarcasm* (SARC).
- Rishabh Misra, *News Headlines Dataset for Sarcasm Detection*.
- Abu Farha, Oprea, Wilson and Magdy, *SemEval-2022 Task 6: iSarcasmEval*.
- Oraby et al., *Creating and Characterizing a Diverse Corpus of Sarcasm in Dialogue* (Sarcasm Corpus V2).
- nikesh66, *Sarcasm-dataset* on Hugging Face.

## Author

Sulav