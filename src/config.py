"""Shared settings for the language-recognizer project."""

# Our label name -> FLEURS dataset config
LANGS = {
    "English": "en_us",
    "Arabic": "ar_eg",
    "Hebrew": "he_il",
    "Spanish": "es_419",
    "Mandarin": "cmn_hans_cn",
}
LABEL2ID = {name: i for i, name in enumerate(LANGS)}
ID2LABEL = {i: name for name, i in LABEL2ID.items()}

SR = 16000                 # sample rate the models expect
MAX_SECONDS = 5            # length of one training / inference window
L = SR * MAX_SECONDS

SAMPLES_PER_LANG = 800     # training clips per language
VAL_PER_LANG = 150         # validation clips per language
GRAD_ACCUM = 4

BASE_MODEL = "facebook/wav2vec2-xls-r-300m"
LID_MODEL = "speechbrain/lang-id-voxlingua107-ecapa"

# How the pretrained VoxLingua107 model names our languages: (code, name)
VOXLINGUA_NAMES = {
    "English": ("en", "English"),
    "Arabic": ("ar", "Arabic"),
    "Hebrew": ("he", "Hebrew"),
    "Spanish": ("es", "Spanish"),
    "Mandarin": ("zh", "Chinese"),
}

# The answer always comes from OUR fine-tuned wav2vec2 model.
# The pretrained VoxLingua107 model is only shown next to it as a comparison (set False to skip it).
COMPARE_VOXLINGUA = True
