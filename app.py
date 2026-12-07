"""Gradio demo: record or upload speech and see which language it is.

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
        headline = f"## {FLAGS[label]} {label} — {res['probs'][label]:.0%}"
        details = [f"**VoxLingua107 (top of 107 languages):** {res['top_all'][0]} ({res['top_all'][1]:.0%})"]
        vox = res["voxlingua"]
        details.append(f"**VoxLingua107 (5 languages):** {max(vox, key=vox.get)} ({max(vox.values()):.0%})")
        if res["finetuned"]:
            ft = res["finetuned"]
            details.append(f"**Our fine-tuned model:** {max(ft, key=ft.get)} ({max(ft.values()):.0%})")
        details.append(f"**Length analysed:** {res['seconds']} s")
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
    ap.add_argument("--model-dir", default=None, help="folder with the fine-tuned model (optional)")
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    a = ap.parse_args()
    build_demo(LanguageRecognizer(a.model_dir, lid_savedir="lid_voxlingua")).launch(share=a.share)
