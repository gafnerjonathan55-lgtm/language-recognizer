# 🎤 Language Recognizer – Spoken Language Identification

[עברית](README.he.md) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gafnerjonathan55-lgtm/language-recognizer/blob/main/notebooks/languageRecognizer.ipynb)

Record a few seconds of speech (or upload a file) and a **wav2vec2 model that I fine-tuned** tells you which language it is:

| 🇬🇧 English | 🇪🇬 Arabic | 🇮🇱 Hebrew | 🇪🇸 Spanish | 🇨🇳 Mandarin |
|---|---|---|---|---|

---

## Table of contents
1. [What the project does](#what-the-project-does)
2. [How it works](#how-it-works)
3. [Dataset](#dataset)
4. [Model and training](#model-and-training)
5. [Results](#results)
6. [Run it in Google Colab](#run-it-in-google-colab)
7. [Demo](#demo)
8. [Project structure](#project-structure)
9. [Problems and solutions](#problems-and-solutions)
10. [Limitations and future work](#limitations-and-future-work)
11. [Credits](#credits)

---

## What the project does

- You record 5–10 seconds of speech or upload an audio file.
- The fine-tuned model returns the detected language and **the probability for each of the 5 languages**.
- For comparison only, the app also shows what a ready-made pretrained model (VoxLingua107) thinks. It never changes the answer.

## How it works

```
🎤 recording ──► cleanup ──► our fine-tuned wav2vec2 XLS-R ──► 5 probabilities ──► ANSWER
 (mic / file)   trim        (5-sec windows, averaged)
                normalise
                    └─────► VoxLingua107 (pretrained) ──► shown next to the answer, for comparison only
```

1. **Cleanup** – trim silence at the start and end, remove the microphone's DC offset, normalise the volume.
2. **Our model** (wav2vec2 XLS-R 300M, fine-tuned in this project): the recording is cut into 5-second windows with 50% overlap and the probabilities are averaged. **This is the answer.**
3. **Comparison (optional)** – the pretrained SpeechBrain VoxLingua107 model runs on the same audio and is shown under the answer, to see whether the two agree. Turn it off with `COMPARE_VOXLINGUA = False` in `src/config.py`.

## Dataset

**[Google FLEURS](https://huggingface.co/datasets/google/fleurs)** – read sentences in 102 languages by many different speakers.

| Language | FLEURS config | Train | Validation |
|---|---|---|---|
| English | `en_us` | 800 | 150 |
| Arabic (Egyptian) | `ar_eg` | 800 | 150 |
| Hebrew | `he_il` | 800 | 150 |
| Spanish (Latin America) | `es_419` | 800 | 150 |
| Mandarin | `cmn_hans_cn` | 800 | 150 |
| **Total** | | **4,000** | **750** |

The same number of clips per language, so the model isn't biased toward one language.
An extra test uses FLEURS' `test` split, which the model never saw.

## Model and training

| Setting | Value |
|---|---|
| Base model | [`facebook/wav2vec2-xls-r-300m`](https://huggingface.co/facebook/wav2vec2-xls-r-300m) (pretrained on 128 languages) |
| Classification head | 5 classes |
| Clip length | 5 seconds, 16 kHz |
| Epochs | 4 |
| Learning rate | 5e-5 with 10% warmup |
| Batch | 4 × gradient accumulation 4 = 16 |
| CNN feature encoder | frozen |
| Hardware | Colab T4 GPU, fp16 |

This is **transfer learning**: XLS-R already learned general speech features from a huge amount of unlabeled audio, so 800 labeled clips per language are enough to teach it our 5 languages.

**Microphone augmentation** (`src/train.py` → `mic_augment`). FLEURS recordings are very clean, and the first model did poorly on laptop-microphone recordings. So during training every clip randomly gets:
- speed change (±10%)
- a band-pass filter like a cheap microphone
- room echo
- background noise (SNR 5–30 dB)
- a volume change

## Results

### Version 1 – without microphone augmentation (FLEURS validation set)

| Language | Precision | Recall | F1 |
|---|---|---|---|
| English | 1.000 | 1.000 | 1.000 |
| Arabic | 0.987 | 0.993 | 0.990 |
| Hebrew | 0.993 | 0.987 | 0.990 |
| Spanish | 1.000 | 1.000 | 1.000 |
| Mandarin | 1.000 | 1.000 | 1.000 |
| **Accuracy** | | | **99.6%** |

Accuracy per epoch: 87.5% → 99.6% → 99.5% → 99.6%.
The only mistakes were between **Hebrew and Arabic** (3 clips out of 300), which makes sense: both are Semitic languages with similar sounds.

![Version 1 confusion matrix](docs/images/v1_confusion_matrix.png)

![Version 1 training loss and validation accuracy](docs/images/v1_training_curves.png)

**But** on live microphone recordings the results were much worse, because those recordings are very different from FLEURS. That is why version 2 was made.

### Version 2 – with microphone augmentation

Cells 4 and 5 of the notebook save the graphs to Drive (`confusion_matrix.png`, `training_curves.png`). Cell 7 tests **our model** on unseen clips, clean and with a simulated microphone.

<!-- After running: put the two images in docs/images/ and fill in the numbers below -->
| Test | Accuracy |
|---|---|
| Validation (FLEURS) | _to fill in after running_ |
| Clean test (cell 7) | _to fill in after running_ |
| Simulated-microphone test (cell 7) | _to fill in after running_ |

## Run it in Google Colab

1. Click **Open in Colab** at the top.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**, and allow access to Google Drive.
4. The first run trains the model (about 30–60 minutes) and saves it to `MyDrive/lang_id_v2`. Later runs skip training.
5. At the end a link to the demo appears.

> If Colab disconnects during training, just run again: training resumes from the last checkpoint.

**Run locally** (needs an already-trained model):

```bash
pip install -r requirements.txt
python app.py --model-dir path/to/lang_id_v2/model --share
# add --no-compare to skip the VoxLingua107 comparison
```

## Demo

A **Gradio** web app (`app.py`):
- record from the microphone or upload a file
- the detected language in large text, with the confidence
- a bar chart with the probability of every language
- below it, for comparison only, the pretrained VoxLingua107 model's guess
- `share=True` creates a public `gradio.live` link that also works on a phone, for 72 hours

## Project structure

```
language-recognizer/
├── notebooks/
│   └── languageRecognizer.ipynb   # run everything in Colab
├── src/
│   ├── config.py                  # languages, sample rate, model names, settings
│   ├── train.py                   # data download, mic augmentation, fine-tuning
│   ├── predict.py                 # LanguageRecognizer: cleanup + our model (+ optional comparison)
│   └── plots.py                   # metrics, confusion matrix, training graphs
├── app.py                         # Gradio demo
├── requirements.txt
├── README.md                      # English
└── README.he.md                   # Hebrew
```

## Problems and solutions

| Problem | Solution |
|---|---|
| 99.6% on validation, but poor results from the microphone | FLEURS is clean audio, so microphone-like augmentation was added in training (version 2) |
| The model only looked at the first 5 seconds | 5-second windows across the whole recording, averaged |
| Recordings too quiet or with a DC offset | Trim silence, remove DC offset and normalise before predicting |
| Train loss looked higher than validation loss in the graph | The per-epoch averages were plotted at the end of each epoch; replaced with a smoothed line over the whole training |
| Colab disconnects during training | Checkpoints saved to Drive, training resumes automatically |
| Hebrew and Arabic get confused | Closely related languages; more data from both would help |

## Limitations and future work

- Only 5 languages. Add more in `LANGS` in `src/config.py` and retrain.
- FLEURS is read speech. Spontaneous speech, slang and strong accents are harder; data such as Common Voice could help.
- Clips shorter than 2 seconds are less reliable.
- Detecting several languages in one recording (code-switching) is not supported.

## Credits

- [FLEURS](https://huggingface.co/datasets/google/fleurs) – Google
- [wav2vec2 XLS-R](https://huggingface.co/facebook/wav2vec2-xls-r-300m) – Meta AI
- [VoxLingua107 ECAPA](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) – SpeechBrain (comparison only)
- [Gradio](https://www.gradio.app/)
