"""Language detection for a recording: VoxLingua107 + our fine-tuned model, combined."""
import os

import librosa
import numpy as np
import torch

from .config import ID2LABEL, L, LANGS, LID_MODEL, SR, VOXLINGUA_NAMES, W_LID


def prep(audio: np.ndarray) -> np.ndarray:
    """Trim silence, remove DC offset, normalise volume, keep at most 30 s."""
    audio, _ = librosa.effects.trim(np.asarray(audio, dtype=np.float32), top_db=30)
    audio = audio - audio.mean()
    return (audio / (np.abs(audio).max() + 1e-9) * 0.9).astype(np.float32)[:SR * 30]


class LanguageRecognizer:
    def __init__(self, model_dir: str | None = None, w_lid: float = W_LID,
                 lid_savedir: str = "/content/lid_voxlingua"):
        from speechbrain.inference.classifiers import EncoderClassifier

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.names = list(LANGS)
        self.w_lid = w_lid

        # pretrained 107-language model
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

        # our fine-tuned model (optional)
        self.model = self.fe = None
        if model_dir and os.path.exists(f"{model_dir}/config.json"):
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            self.fe = AutoFeatureExtractor.from_pretrained(model_dir)
            self.model = AutoModelForAudioClassification.from_pretrained(model_dir).to(self.device).eval()

    # ------------------------------------------------------------------ parts
    def voxlingua(self, audio):
        sig = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logp = self.lid.classify_batch(sig)[0][0].cpu()      # log-probs over 107 languages
        p5 = torch.softmax(logp[[self.lid_idx[n] for n in self.names]], dim=0).tolist()
        top = int(logp.argmax())
        return dict(zip(self.names, p5)), (self.ind2lab[top], float(logp[top].exp()))

    def finetuned(self, audio):
        """Average over 5-second windows with 50% overlap."""
        if self.model is None:
            return None
        wins = [audio] if len(audio) <= L else [audio[s:s + L] for s in range(0, len(audio) - L + 1, L // 2)]
        inp = self.fe(wins, sampling_rate=SR, return_tensors="pt", padding=True)
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with torch.no_grad():
            pr = torch.softmax(self.model(**inp).logits.float(), dim=-1).mean(0).cpu()
        return {ID2LABEL[i]: float(pr[i]) for i in range(len(pr))}

    # ------------------------------------------------------------------ main
    def predict(self, audio: np.ndarray, sr: int = SR):
        """Return None if the clip is too short/quiet, otherwise a dict with all scores."""
        if sr != SR:
            audio = librosa.resample(np.asarray(audio, dtype=np.float32), orig_sr=sr, target_sr=SR)
        audio = prep(audio)
        if len(audio) < SR * 0.5:
            return None
        vox, top_all = self.voxlingua(audio)
        ft = self.finetuned(audio)
        probs = {n: self.w_lid * vox[n] + (1 - self.w_lid) * ft[n] for n in self.names} if ft else vox
        return {"label": max(probs, key=probs.get), "probs": probs,
                "voxlingua": vox, "finetuned": ft, "top_all": top_all,
                "seconds": round(len(audio) / SR, 1)}

    def predict_file(self, path: str):
        audio, _ = librosa.load(path, sr=SR, mono=True)
        return self.predict(audio)
