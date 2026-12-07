<div dir="rtl">

# 🎤 Language Recognizer – זיהוי שפה מדוברת

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gafnerjonathan55-lgtm/language-recognizer/blob/main/notebooks/languageRecognizer.ipynb)

מערכת שמקשיבה לקטע דיבור (מהמיקרופון או מקובץ) ומזהה באיזו שפה מדברים.
המערכת מזהה 5 שפות: **אנגלית, ערבית, עברית, ספרדית וסינית (מנדרינית)**.

---

## תוכן עניינים
1. [מה הפרויקט עושה](#מה-הפרויקט-עושה)
2. [איך זה עובד](#איך-זה-עובד)
3. [הנתונים](#הנתונים)
4. [המודל והאימון](#המודל-והאימון)
5. [תוצאות](#תוצאות)
6. [הרצה ב-Google Colab](#הרצה-ב-google-colab)
7. [הדמו](#הדמו)
8. [מבנה הקבצים](#מבנה-הקבצים)
9. [קשיים ופתרונות](#קשיים-ופתרונות)
10. [מגבלות ורעיונות להמשך](#מגבלות-ורעיונות-להמשך)

---

## מה הפרויקט עושה

- מקליטים 5–10 שניות דיבור (או מעלים קובץ שמע).
- המערכת מחזירה את השפה שזוהתה ואת **ההסתברות לכל אחת מ-5 השפות**.
- בנוסף מוצג מה כל אחד משני המודלים חשב בנפרד, וגם מה השפה הסבירה ביותר מתוך 107 שפות.

## איך זה עובד

</div>

```
🎤 recording ──► cleanup ──┬──► VoxLingua107 (pretrained, 107 languages) ──► 5-language probabilities ─┐
 (mic / file)   trim       │                                                                          ├─► average ──► answer
                normalise  └──► our fine-tuned wav2vec2 XLS-R (5-sec windows, averaged) ─────────────┘
```

<div dir="rtl">

1. **ניקוי ההקלטה** – חיתוך שקט בהתחלה ובסוף, הסרת הטיית DC של המיקרופון ונרמול עוצמה.
2. **מודל 1 – VoxLingua107** (SpeechBrain, ECAPA-TDNN): מודל מוכן שאומן על 107 שפות מסרטוני YouTube, ולכן הוא רגיל לרעש ולמיקרופונים שונים. לוקחים ממנו רק את 5 השפות שלנו ומנרמלים.
3. **מודל 2 – המודל שאימנו** (wav2vec2 XLS-R 300M): ההקלטה נחתכת לחלונות של 5 שניות עם חפיפה של 50%, וממוצעים את התוצאות.
4. **שילוב** – ממוצע של שני המודלים (משקל 50%/50%, אפשר לשנות ב-`W_LID` בקובץ `src/config.py`).

## הנתונים

**[Google FLEURS](https://huggingface.co/datasets/google/fleurs)** – משפטים מוקראים ב-102 שפות, ע"י דוברים שונים.

| שפה | קוד ב-FLEURS | אימון | ולידציה |
|---|---|---|---|
| English | `en_us` | 800 | 150 |
| Arabic | `ar_eg` | 800 | 150 |
| Hebrew | `he_il` | 800 | 150 |
| Spanish | `es_419` | 800 | 150 |
| Mandarin | `cmn_hans_cn` | 800 | 150 |

סה"כ: **4,000** קטעים לאימון ו-**750** לולידציה (אותו מספר מכל שפה, כדי שלא תהיה הטיה). בדיקה נוספת נעשית על חלק ה-`test` של FLEURS, שהמודל לא ראה בכלל.

## המודל והאימון

| פרמטר | ערך |
|---|---|
| מודל בסיס | `facebook/wav2vec2-xls-r-300m` (מאומן מראש על 128 שפות) |
| שכבת הסיווג | 5 מחלקות |
| אורך קטע | 5 שניות, 16kHz |
| Epochs | 4 |
| Learning rate | 5e-5 עם warmup של 10% (`warmup_steps=0.1`) |
| Batch | 4 × gradient accumulation 4 = 16 |
| מקודד הפיצ'רים (CNN) | מוקפא |
| חומרה | Colab, T4 GPU, fp16 |

**Augmentation שמדמה מיקרופון** (`src/train.py` → `mic_augment`): הקלטות FLEURS נקיות מאוד, ובהקלטה ממיקרופון של מחשב המודל נכשל. לכן בזמן האימון כל קטע עובר אקראית:
- שינוי מהירות (±10%)
- סינון תדרים כמו במיקרופון זול (Band-pass)
- הד של חדר
- רעש רקע (SNR בין 5 ל-30 dB)
- שינוי עוצמה

## תוצאות

### גרסה 1 – בלי augmentation של מיקרופון (ולידציה של FLEURS)

| שפה | Precision | Recall | F1 |
|---|---|---|---|
| English | 1.000 | 1.000 | 1.000 |
| Arabic | 0.987 | 0.993 | 0.990 |
| Hebrew | 0.993 | 0.987 | 0.990 |
| Spanish | 1.000 | 1.000 | 1.000 |
| Mandarin | 1.000 | 1.000 | 1.000 |
| **Accuracy** | | | **99.6%** |

דיוק לפי epoch: ‏87.5% → 99.6% → 99.5% → 99.6%.
הטעויות היחידות היו בין **עברית וערבית** (3 קטעים מתוך 300) – הגיוני, כי אלה שתי שפות שמיות עם צלילים דומים.

**אבל:** בהקלטות מהמיקרופון הזיהוי היה הרבה פחות טוב, כי ההקלטות האלה שונות מאוד מ-FLEURS. זו הסיבה לגרסה 2.

### גרסה 2 – עם augmentation של מיקרופון + שילוב שני מודלים

אחרי ההרצה, תא 4 ותא 5 במחברת שומרים את הגרפים ב-Drive (`confusion_matrix.png`, `training_curves.png`). תא 7 בודק את המערכת על קטעים שהמודל לא ראה, גם נקיים וגם עם "מיקרופון מדומה".

<!-- After running: put the two images in docs/images/ and fill in the numbers below -->
| בדיקה | דיוק |
|---|---|
| ולידציה (FLEURS) | _ימולא אחרי ההרצה_ |
| Test נקי (תא 7) | _ימולא אחרי ההרצה_ |
| Test עם מיקרופון מדומה (תא 7) | _ימולא אחרי ההרצה_ |

## הרצה ב-Google Colab

1. לוחצים על הכפתור **Open in Colab** למעלה.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**, ומאשרים גישה ל-Google Drive.
4. בהרצה הראשונה המודל מתאמן (בערך 30–60 דקות) ונשמר ב-`MyDrive/lang_id_v2`. בהרצות הבאות האימון מדולג.
5. בסוף מופיע קישור לדמו.

> אם החיבור ל-Colab נופל באמצע האימון – פשוט מריצים שוב. האימון ממשיך מה-checkpoint האחרון.

**הרצה מקומית** (צריך מודל שכבר אומן):

</div>

```bash
pip install -r requirements.txt
python app.py --model-dir path/to/lang_id_v2/model --share
```

<div dir="rtl">

בלי `--model-dir` הדמו עובד רק עם VoxLingua107.

## הדמו

אפליקציית **Gradio** (`app.py`):
- כפתור הקלטה מהמיקרופון או העלאת קובץ.
- השפה שזוהתה בגדול, עם אחוז הביטחון.
- גרף עמודות עם ההסתברות לכל שפה.
- מה כל מודל חשב בנפרד.
- עם `share=True` נוצר קישור ציבורי (`gradio.live`) שעובד גם מהטלפון, למשך 72 שעות.

## מבנה הקבצים

</div>

```
language-recognizer/
├── notebooks/
│   └── languageRecognizer.ipynb   # run everything in Colab
├── src/
│   ├── config.py                  # languages, sample rate, model names, settings
│   ├── train.py                   # data download, mic augmentation, fine-tuning
│   ├── predict.py                 # LanguageRecognizer: cleanup + 2 models + combining
│   └── plots.py                   # metrics, confusion matrix, training graphs
├── app.py                         # Gradio demo
├── requirements.txt
└── README.md
```

<div dir="rtl">

## קשיים ופתרונות

| בעיה | פתרון |
|---|---|
| 99.6% על הולידציה, אבל זיהוי גרוע מהמיקרופון | ההקלטות ב-FLEURS נקיות. הוספנו augmentation שמדמה מיקרופון, ושילבנו מודל שאומן על הקלטות מגוונות (VoxLingua107) |
| המודל הסתכל רק על 5 השניות הראשונות | חלונות של 5 שניות לאורך כל ההקלטה, וממוצע ביניהם |
| הקלטות שקטות מדי או עם הטיית DC | חיתוך שקט, הסרת DC ונרמול עוצמה לפני הזיהוי |
| ה-Train loss נראה גבוה מה-Validation loss בגרף | הנקודות של ממוצע ה-epoch הוצבו בסוף ה-epoch. הוחלפו בקו מוחלק לאורך האימון |
| Colab מתנתק באמצע האימון | שמירת checkpoints ב-Drive והמשך אוטומטי |
| בלבול בין עברית לערבית | שפות קרובות. השילוב עם מודל נוסף עוזר |

## מגבלות ורעיונות להמשך

- רק 5 שפות. אפשר להוסיף שפות ב-`LANGS` בקובץ `src/config.py` ולאמן מחדש.
- FLEURS הוא דיבור מוקרא. דיבור חופשי, סלנג ומבטאים חזקים קשים יותר. אפשר להוסיף נתונים כמו Common Voice.
- קטעים קצרים משתי שניות פחות אמינים.
- אפשר לזהות כמה שפות באותה הקלטה (מעבר בין שפות).

## קרדיטים

- [FLEURS](https://huggingface.co/datasets/google/fleurs) – Google
- [wav2vec2 XLS-R](https://huggingface.co/facebook/wav2vec2-xls-r-300m) – Meta AI
- [VoxLingua107 ECAPA](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) – SpeechBrain
- [Gradio](https://www.gradio.app/)

</div>
