"""Step 13: write down what is said in each clip with Whisper large-v3 (input for the LLM approach).

The LLM in step 14 reads words, not sound. To keep the project audio only, the words come
from the audio itself: OpenAI's Whisper large-v3 (the same model as step 10, but with its
decoder, which turns sound into text) runs on this computer and transcribes every clip.
MELD's own transcript is never given to the LLM. It is used here only to measure how
accurate Whisper's text is (word error rate).

Run one split at a time. Dev first (to design the prompt), test last (read once, after
the prompt is fixed):
    python llm_transcribe.py dev        about 2.5 minutes
    python llm_transcribe.py examples   about 30 seconds: 3 random train clips per
                                        emotion, to show the LLM in the few-shot prompt
    python llm_transcribe.py train      about 1 minute: 50 random train clips per emotion
                                        (not the examples), to develop prompts on (Lab 8)
    python llm_transcribe.py test       about 4.5 minutes
Outputs: outputs/transcripts_<split>.csv  (clip_id, text)
         outputs/transcripts_<split>.json (word error rate, empty transcripts, time)
"""
import json
import re
import sys
import time

import librosa
import pandas as pd
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

import config as C
from dl_features import SR, load_split

MODEL_NAME = "openai/whisper-large-v3"
BATCH = 16
MAX_NEW_TOKENS = 128  # a 10 s clip is at most about 40 words
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    """Whisper large-v3 with its decoder, in 16-bit numbers (half the memory, same text)."""
    processor = WhisperProcessor.from_pretrained(MODEL_NAME)
    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_NAME, dtype=torch.float16).to(DEVICE).eval()
    return processor, model


def transcribe(paths, processor, model):
    """One English transcript per audio file, 16 clips at a time."""
    texts = []
    start = time.time()
    for i in range(0, len(paths), BATCH):
        waves = [librosa.load(p, sr=SR, mono=True)[0] for p in paths[i:i + BATCH]]
        # log-mel spectrograms, padded with silence to Whisper's 30 s window
        features = processor(waves, sampling_rate=SR, return_tensors="pt").input_features
        with torch.no_grad():
            ids = model.generate(features.to(DEVICE, torch.float16), language="en",
                                 task="transcribe", max_new_tokens=MAX_NEW_TOKENS)
        texts += [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]
        print(f"  {len(texts)}/{len(paths)} clips, {time.time() - start:.0f} s", flush=True)
    return texts


def words(text):
    """Lower case, letters and digits only, as a list of words (so 'Don't!' -> ['dont'])."""
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).split()


def word_errors(reference, heard):
    """Fewest word insertions, deletions and swaps that turn one word list into the other."""
    row = list(range(len(heard) + 1))
    for i, r in enumerate(reference, 1):
        new = [i]
        for j, h in enumerate(heard, 1):
            new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (r != h)))
        row = new
    return row[-1]


def pick_examples(per_class=3):
    """A few random train clips per emotion (random, so they are not hand-picked)."""
    train = load_split("train")
    return train.groupby("emotion").sample(n=per_class, random_state=C.SEED).reset_index(drop=True)


def pick_train_subset(per_class=50):
    """A fixed training subset to develop prompts on (Lab 8): 50 random train clips per
    emotion, leaving out the few-shot example clips, which appear in a prompt."""
    train = load_split("train")
    train = train[~train["clip_id"].isin(pick_examples()["clip_id"])]
    return train.groupby("emotion").sample(n=per_class, random_state=C.SEED).reset_index(drop=True)


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else ""
    if split not in ("dev", "test", "examples", "train"):
        raise SystemExit("Usage: python llm_transcribe.py dev|test|examples|train")
    if split == "examples":
        clips = pick_examples()
    elif split == "train":
        clips = pick_train_subset()
    else:
        clips = load_split(split)
    print(f"{split}: {len(clips)} clips")

    start = time.time()
    processor, model = load_model()
    # clips["text"] is MELD's own transcript; Whisper's version goes in its own column
    clips["heard"] = transcribe(list(clips["path"]), processor, model)
    seconds = time.time() - start

    # the LLM step reads only this file, which has no MELD transcript in it
    clips[["clip_id", "heard"]].rename(columns={"heard": "text"}).to_csv(
        C.OUT_DIR / f"transcripts_{split}.csv", index=False)

    # accuracy of Whisper's text against MELD's transcript (never given to the LLM)
    errors = sum(word_errors(words(str(ref)), words(hyp))
                 for ref, hyp in zip(clips["text"], clips["heard"]))
    ref_words = sum(len(words(str(ref))) for ref in clips["text"])
    summary = {
        "split": split,
        "model": MODEL_NAME,
        "n_clips": len(clips),
        "word_error_rate": round(errors / ref_words, 4),
        "empty_transcripts": int((clips["heard"].str.strip() == "").sum()),
        "seconds": round(seconds),
    }
    (C.OUT_DIR / f"transcripts_{split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
