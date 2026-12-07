"""Fine-tune wav2vec2 XLS-R on FLEURS to recognise 5 spoken languages."""
import glob
import json
import os
import random
import shutil
from dataclasses import dataclass

import librosa
import numpy as np
import torch
from scipy.signal import butter, fftconvolve, sosfilt

from .config import (BASE_MODEL, GRAD_ACCUM, ID2LABEL, L, LABEL2ID, LANGS,
                     SAMPLES_PER_LANG, SR, VAL_PER_LANG)


# ---------------------------------------------------------------- augmentation
def mic_augment(arr: np.ndarray) -> np.ndarray:
    """Make a clean studio clip sound like a laptop / phone microphone."""
    if random.random() < 0.5:                                    # speed / pitch change
        r = random.uniform(0.9, 1.1)
        idx = np.arange(0, len(arr) - 1, r)
        arr = np.interp(idx, np.arange(len(arr)), arr).astype(np.float32)
    if random.random() < 0.6:                                    # cheap-mic frequency band
        lo, hi = random.uniform(80, 300), random.uniform(3000, 7500)
        sos = butter(4, [lo, hi], btype="band", fs=SR, output="sos")
        arr = sosfilt(sos, arr).astype(np.float32)
    if random.random() < 0.3:                                    # room echo
        n = int(SR * random.uniform(0.1, 0.4))
        rir = np.random.randn(n) * np.exp(-np.arange(n) / (n / random.uniform(3, 8)))
        rir[0] = 1.0
        arr = fftconvolve(arr, rir)[:len(arr)].astype(np.float32)
    if random.random() < 0.6:                                    # background noise
        snr = random.uniform(5, 30)
        power = np.mean(arr ** 2) + 1e-9
        arr = arr + np.random.randn(len(arr)).astype(np.float32) * np.sqrt(power / 10 ** (snr / 10))
    return arr / (np.abs(arr).max() + 1e-6) * random.uniform(0.3, 0.95)


def crop(arr: np.ndarray, train: bool) -> np.ndarray:
    """Trim silence and cut a 5-second window (random for training, centre for validation)."""
    trimmed, _ = librosa.effects.trim(arr, top_db=30)
    if len(trimmed) >= SR:
        arr = trimmed
    if len(arr) > L:
        s = random.randint(0, len(arr) - L) if train else (len(arr) - L) // 2
        arr = arr[s:s + L]
    return arr


# ---------------------------------------------------------------- data
def download_fleurs(cache_dir="/content/audio_datasets"):
    from datasets import load_dataset
    os.makedirs(cache_dir, exist_ok=True)
    for suffix, split in [("", "train"), ("_val", "validation")]:
        for name, code in LANGS.items():
            path = f"{cache_dir}/{name}{suffix}"
            if not os.path.exists(path):
                print("Downloading", name, split)
                load_dataset("google/fleurs", code, split=split,
                             trust_remote_code=True).save_to_disk(path)


def build_split(suffix, n, cache_dir="/content/audio_datasets"):
    from datasets import Audio, concatenate_datasets, load_from_disk
    parts = []
    for name in LANGS:
        ds = load_from_disk(f"{cache_dir}/{name}{suffix}")
        ds = ds.shuffle(seed=42).select(range(min(n, len(ds))))
        ds = ds.select_columns(["audio"])
        ds = ds.add_column("label", [LABEL2ID[name]] * len(ds))
        ds = ds.cast_column("audio", Audio(sampling_rate=SR))
        parts.append(ds)
    return concatenate_datasets(parts).shuffle(seed=42)


@dataclass
class Collator:
    fe: object

    def __call__(self, feats):
        batch = self.fe.pad([{"input_values": f["input_values"]} for f in feats],
                            padding=True, return_tensors="pt")
        batch["labels"] = torch.tensor([f["label"] for f in feats])
        return batch


# ---------------------------------------------------------------- training
def train_and_save(save_dir: str, force: bool = False, epochs: int = 4):
    """Train once and save model, training log and validation predictions to save_dir."""
    from sklearn.metrics import accuracy_score
    from transformers import (AutoFeatureExtractor, AutoModelForAudioClassification,
                              Trainer, TrainingArguments)

    model_dir, ckpt_dir = f"{save_dir}/model", f"{save_dir}/ckpt"
    if not force and os.path.exists(f"{model_dir}/config.json"):
        print("Saved model found – skipping training")
        return
    if force and os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)                      # start clean, don't resume an old run
    os.makedirs(save_dir, exist_ok=True)

    download_fleurs()
    train_raw, val_raw = build_split("", SAMPLES_PER_LANG), build_split("_val", VAL_PER_LANG)
    print("train:", len(train_raw), "validation:", len(val_raw))
    fe = AutoFeatureExtractor.from_pretrained(BASE_MODEL)

    def make_transform(train):
        def tf(batch):
            out = []
            for a in batch["audio"]:
                arr = crop(np.asarray(a["array"], dtype=np.float32), train)
                if train:
                    arr = mic_augment(arr)
                out.append(fe(arr, sampling_rate=SR)["input_values"][0])
            return {"input_values": out, "label": batch["label"]}
        return tf

    train_ds = train_raw.with_transform(make_transform(True))
    val_ds = val_raw.with_transform(make_transform(False))

    model = AutoModelForAudioClassification.from_pretrained(
        BASE_MODEL, num_labels=len(LANGS), label2id=LABEL2ID, id2label=ID2LABEL)
    model.freeze_feature_encoder()

    args = TrainingArguments(
        output_dir=ckpt_dir, per_device_train_batch_size=4, per_device_eval_batch_size=8,
        gradient_accumulation_steps=GRAD_ACCUM, learning_rate=5e-5, num_train_epochs=epochs,
        warmup_steps=0.1,           eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="accuracy",
        fp16=torch.cuda.is_available(), logging_steps=10, report_to="none",
        remove_unused_columns=False, dataloader_num_workers=2)

    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=Collator(fe),
        compute_metrics=lambda p: {"accuracy": accuracy_score(p.label_ids, np.argmax(p.predictions, axis=1))})
    trainer.train(resume_from_checkpoint=bool(glob.glob(f"{ckpt_dir}/checkpoint-*")))

    trainer.save_model(model_dir)
    fe.save_pretrained(model_dir)
    with open(f"{save_dir}/log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f)
    out = trainer.predict(val_ds)
    np.savez(f"{save_dir}/val_preds.npz",
             y_pred=np.argmax(out.predictions, axis=1), y_true=out.label_ids)
    print("Saved to", save_dir)
