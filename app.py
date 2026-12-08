"""Gradio demo: record or upload speech and our fine-tuned model says which language it is.

Run in Colab (from the notebook) or locally:
    python app.py --model-dir /path/to/model --share
"""
import argparse

import gradio as gr

from src.config import LANGS
from src.predict import LanguageRecognizer

FLAGS = {"English": "🇬🇧", "Arabic": "🇪🇬", "Hebrew": "🇮🇱", "Spanish": "🇪🇸", "Mandarin": "🇨🇳"}


def build_demo(recognizer: LanguageRecognizer) -> gr.Blocks:
    def run(path):
        if path is None:
            return "### Record or upload a clip first", None, ""
        res = recognizer.predict_file(path)
        if res is None:
            return "### Too quiet or too short – try again (5-10 seconds works best)", None, ""
        label = res["label"]
        headline = (f"## {FLAGS[label]} {label} — {res['probs'][label]:.0%}\n"
                    "Answer from **our fine-tuned wav2vec2 model**")
        details = [f"**Length analysed:** {res['seconds']} s in {res['windows']} window(s) of up to 5 s"]
        if res["voxlingua"]:
            vox = res["voxlingua"]
            details.append(f"*For comparison only, pretrained VoxLingua107:* {max(vox, key=vox.get)} "
                           f"({max(vox.values()):.0%}); top of all 107 languages: "
                           f"{res['top_all'][0]} ({res['top_all'][1]:.0%})")
        return headline, res["probs"], "  \n".join(details)

    with gr.Blocks(title="Language Recognizer") as demo:
        gr.Markdown("# 🎤 Language Recognizer\n"
                    f"Speak for 5-10 seconds in one of: **{', '.join(LANGS)}**")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your speech")
                btn = gr.Button("Detect language", variant="primary")
            with gr.Column():
                headline = gr.Markdown()
                probs = gr.Label(num_top_classes=len(LANGS), label="Probabilities")
                details = gr.Markdown()
        btn.click(run, audio, [headline, probs, details])
        audio.stop_recording(run, audio, [headline, probs, details])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="folder with the fine-tuned model")
    ap.add_argument("--no-compare", action="store_true", help="don't load the VoxLingua107 comparison model")
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    a = ap.parse_args()
    build_demo(LanguageRecognizer(a.model_dir, compare=not a.no_compare,
                                  lid_savedir="lid_voxlingua")).launch(share=a.share)
