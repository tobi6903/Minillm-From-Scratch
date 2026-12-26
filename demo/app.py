"""Gradio demo: ask minillm for a story, before and after DPO."""

import os

try:
    import spaces  # only on Hugging Face ZeroGPU; must be imported before torch uses CUDA
    gpu = spaces.GPU(duration=30)  # seconds reserved; short requests use less visitor quota
except ImportError:
    def gpu(fn):
        return fn

import gradio as gr
import torch
from huggingface_hub import hf_hub_download

from minillm import data
from minillm.model import generate
from minillm.tokenizer import BPETokenizer
from minillm.training import engine

MODEL_REPO = os.environ.get("MODEL_REPO", "__MODEL_REPO__")
LOCAL_DIR = os.environ.get("LOCAL_DIR")  # for testing without Hugging Face
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {"After DPO": "dpo.pt", "Before DPO (SFT)": "sft.pt"}
FEATURES = ["Dialogue", "MoralValue", "Twist", "Foreshadowing", "Conflict", "BadEnding"]


def fetch(name):
    return os.path.join(LOCAL_DIR, name) if LOCAL_DIR else hf_hub_download(MODEL_REPO, name)


tok = BPETokenizer.load(fetch("tokenizer.json"))
models = {label: engine.load_model(fetch(name), DEVICE).eval() for label, name in MODELS.items()}


@gpu
def write_story(words, features, temperature, model_name):
    words = [w.strip() for w in words.split(",") if w.strip()][:5]
    if not words:
        return "Type at least one word, for example: rabbit, moon, kind"
    lines = [f"Features: {', '.join(features)}"] if features else []
    lines.append("Words: " + ", ".join(w[:30] for w in words))
    prompt = data.prompt_ids(tok, "\n\n".join(lines))
    reply = generate(models[model_name], [prompt], 400, tok.end_id, temperature, pad_id=tok.pad_id)[0]
    return tok.decode(reply)


demo = gr.Interface(
    fn=write_story,
    inputs=[
        gr.Textbox(label="Words to use (up to 5, separated by commas)", value="rabbit, moon, kind", max_length=200),
        gr.CheckboxGroup(FEATURES, label="Story features", value=["Dialogue"]),
        gr.Slider(0.1, 1.2, value=0.8, step=0.1, label="Temperature"),
        gr.Radio(list(MODELS), value="After DPO", label="Model"),
    ],
    outputs=gr.Textbox(label="Story", lines=14),
    title="minillm: a 36M-parameter story model built from scratch",
    description="It only knows simple children's stories, and they do not always make sense.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
