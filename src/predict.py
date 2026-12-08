"""Language detection for a recording with OUR fine-tuned wav2vec2 model.

The answer comes only from the model trained in src/train.py.
Optionally, the pretrained VoxLingua107 model (SpeechBrain) is run on the same audio and
shown next to it, as a comparison. It never changes the answer.
"""
import os

import librosa
import numpy as np
import torch

from .config import COMPARE_VOXLINGUA, ID2LABEL, L, LANGS, LID_MODEL, SR, VOXLINGUA_NAMES


def prep(audio: np.ndarray) -> np.ndarray:
    """Trim silence, remove DC offset, normalise volume, keep at most 30 s."""
    audio, _ = librosa.effects.trim(np.asarray(audio, dtype=np.float32), top_db=30)
    audio = audio - audio.mean()
    return (audio / (np.abs(audio).max() + 1e-9) * 0.9).astype(np.float32)[:SR * 30]


class LanguageRecognizer:
    def __init__(self, model_dir: str, compare: bool = COMPARE_VOXLINGUA,
                 lid_savedir: str = "/content/lid_voxlingua"):
        if not model_dir or not os.path.exists(f"{model_dir}/config.json"):
            raise FileNotFoundError(
                f"No trained model in {model_dir!r}. Run the training cell first (src/train.py).")
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.names = list(LANGS)

        # our fine-tuned model: this is what gives the answer
        self.fe = AutoFeatureExtractor.from_pretrained(model_dir)
        self.model = AutoModelForAudioClassification.from_pretrained(model_dir).to(self.device).eval()

        # pretrained 107-language model: comparison only
        self.lid = None
        if compare:
            from speechbrain.inference.classifiers import EncoderClassifier
            self.lid = EncoderClassifier.from_hparams(
                source=LID_MODEL, savedir=lid_savedir, run_opts={"device": self.device})
            self.ind2lab = self.lid.hparams.label_encoder.ind2lab
            self.lid_idx = {}
            for i, lab in self.ind2lab.items():
                code, _, name = lab.partition(": ")
                for ours, (c, n) in VOXLINGUA_NAMES.items():
                    if name == n or code == c or (c == "he" and code == "iw"):
                        self.lid_idx.setdefault(ours, i)
            assert len(self.lid_idx) == len(self.names), f"Could not match languages: {self.lid_idx}"

    # ------------------------------------------------------------------ parts
    def finetuned(self, audio):
        """Our model. Long clips: 5-second windows with 50% overlap, probabilities averaged."""
        wins = [audio] if len(audio) <= L else [audio[s:s + L] for s in range(0, len(audio) - L + 1, L // 2)]
        inp = self.fe(wins, sampling_rate=SR, return_tensors="pt", padding=True)
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with torch.no_grad():
            pr = torch.softmax(self.model(**inp).logits.float(), dim=-1).mean(0).cpu()
        return {ID2LABEL[i]: float(pr[i]) for i in range(len(pr))}, len(wins)

    def voxlingua(self, audio):
        """Comparison only: the pretrained model restricted to our 5 languages."""
        sig = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logp = self.lid.classify_batch(sig)[0][0].cpu()      # log-probs over 107 languages
        p5 = torch.softmax(logp[[self.lid_idx[n] for n in self.names]], dim=0).tolist()
        top = int(logp.argmax())
        return dict(zip(self.names, p5)), (self.ind2lab[top], float(logp[top].exp()))

    # ------------------------------------------------------------------ main
    def predict(self, audio: np.ndarray, sr: int = SR):
        """Return None if the clip is too short/quiet, otherwise a dict with the answer."""
        if sr != SR:
            audio = librosa.resample(np.asarray(audio, dtype=np.float32), orig_sr=sr, target_sr=SR)
        if np.abs(np.asarray(audio)).max() < 1e-3:              # silence
            return None
        audio = prep(audio)
        if len(audio) < SR * 0.5:
            return None
        probs, n_windows = self.finetuned(audio)
        out = {"label": max(probs, key=probs.get), "probs": probs,
               "windows": n_windows, "seconds": round(len(audio) / SR, 1),
               "voxlingua": None, "top_all": None}
        if self.lid is not None:
            out["voxlingua"], out["top_all"] = self.voxlingua(audio)
        return out

    def predict_file(self, path: str):
        audio, _ = librosa.load(path, sr=SR, mono=True)
        return self.predict(audio)
