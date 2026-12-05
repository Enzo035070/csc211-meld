"""LLM approach, inference: the emotion of one clip from its words.

Usage:  python llm_inference.py          predicts the submitted test sample (sample.flac)
        python llm_inference.py CLIP     predicts any speech clip

Two steps, both on this computer:
  1. Whisper large-v3 (OpenAI, loaded from Hugging Face) writes down what is said in the clip.
  2. Llama 3.1 8B, run by Ollama 0.40.15, reads only those words and answers with one of
     anger, joy, neutral or sadness, forced by a JSON schema. This is prompt v5, chosen on
     dev in llm_harness.py.
Needs Ollama running and the model pulled once:  ollama pull llama3.1:8b
"""
import json
import sys
import urllib.request
from pathlib import Path

import librosa
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

SR = 16000
LABELS = ["anger", "joy", "neutral", "sadness"]
WHISPER = "openai/whisper-large-v3"
URL = "http://127.0.0.1:11434/api/chat"  # Ollama on this computer
MODEL = "llama3.1:8b"
OPTIONS = {"temperature": 0, "seed": 211, "num_ctx": 4096, "num_predict": 32}
SCHEMA = {
    "type": "object",
    "properties": {"emotion": {"type": "string", "enum": LABELS}},
    "required": ["emotion"],
}
# prompt v5 from llm_harness.py; {line} is replaced by the transcript
PROMPT = """<task>
Label the emotion of one spoken line from the TV show Friends. You only see the words,
written down automatically from the audio, so they may contain small mistakes.
In this show, short greetings, thanks and friendly teasing between the
friends are usually said happily. A question or a disagreement is not anger unless
the speaker is clearly annoyed.
</task>

<labels>
anger
joy
neutral
sadness
</labels>

<line>
{line}
</line>

Answer with exactly one of the labels."""


def transcribe(path):
    """What is said in the clip, as English text."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(WHISPER)
    model = WhisperForConditionalGeneration.from_pretrained(WHISPER, dtype=dtype).to(device).eval()
    wave, _ = librosa.load(path, sr=SR, mono=True)
    features = processor(wave, sampling_rate=SR, return_tensors="pt").input_features
    with torch.no_grad():
        ids = model.generate(features.to(device, dtype), language="en", task="transcribe",
                             max_new_tokens=128)
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def ask_llm(text):
    """The LLM's label for one transcript, or INVALID if the answer is not one of the labels."""
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT.replace("{line}", text)}],
        "format": SCHEMA,
        "options": OPTIONS,
        "stream": False,
    }).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        raw = json.load(response)["message"]["content"]
    try:
        label = json.loads(raw)["emotion"]
    except (json.JSONDecodeError, KeyError, TypeError):
        label = None
    return label if label in LABELS else "INVALID"


if __name__ == "__main__":
    clip = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("sample.flac")
    text = transcribe(clip)
    print(f"Clip: {clip.name}")
    print(f"Whisper heard: {text}")
    print(f"Prediction: {ask_llm(text)}")
