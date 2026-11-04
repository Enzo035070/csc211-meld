"""Step 14: ask a local LLM (Llama 3.1 8B, run by Ollama) which emotion each clip's words show.

The LLM never hears the audio. It reads the transcript Whisper wrote in step 13 and
answers with one word: anger, joy, neutral or sadness. Nothing is trained: the only thing
that changes between attempts is the prompt. Prompts are compared on dev, then the best
one is run on test, once.

Needs Ollama running (it starts itself after install) and the model pulled once:
    ollama pull llama3.1:8b
Run after llm_transcribe.py dev, and llm_transcribe.py examples for attempt 3:
    python llm_prompt.py tune    every prompt on dev -> outputs/llm_tuning.csv
Then run llm_transcribe.py test and:
    python llm_prompt.py test    the best dev prompt on test, read once
Outputs: outputs/llm_tuning.csv, llm_dev_attemptN_predictions.csv,
         llm_predictions.csv (the 200 eval clips), llm_test_predictions.csv (all test clips),
         llm_full_test.json
"""
import json
import re
import sys
import time
import urllib.request

import pandas as pd
from sklearn.metrics import f1_score

import config as C
from dl_features import load_split

# where Ollama listens on this computer. The number is used instead of the name
# "localhost", which made every request wait 2 s on this Windows machine (0.05 s now).
URL = "http://127.0.0.1:11434/api/chat"
MODEL = "llama3.1:8b"
# temperature 0: always take the most likely word, so the same prompt gives the same answer
OPTIONS = {"temperature": 0, "seed": C.SEED, "num_predict": 8}

TASK = ("You label the emotion of one spoken line from the TV show Friends. "
        "You only see the words, written down from the audio. "
        "Answer with exactly one word: anger, joy, neutral or sadness.")
DEFINITIONS = ("\n\nanger: annoyed, irritated, shouting or furious.\n"
               "joy: happy, amused, excited or laughing.\n"
               "sadness: upset, disappointed, hurt or crying.\n"
               "neutral: a plain statement, question or greeting with no strong feeling.")
ATTEMPTS = {
    1: "zero-shot: the task and the four labels",
    2: "attempt 1 plus a one-line meaning for each label",
    3: "attempt 2 plus 12 labelled example lines from train (3 per emotion)",
}


def line(text):
    """How one transcript is shown to the LLM."""
    return f'Line: "{text}"\nEmotion:'


def build(attempt, text, examples):
    """The chat messages for one clip. examples is a list of (text, label) from train."""
    system = TASK + (DEFINITIONS if attempt >= 2 else "")
    messages = [{"role": "system", "content": system}]
    if attempt == 3:
        for example_text, label in examples:   # each example is a past question and answer
            messages += [{"role": "user", "content": line(example_text)},
                         {"role": "assistant", "content": label}]
    messages.append({"role": "user", "content": line(text)})
    return messages


def ask(messages):
    """Send the messages to Ollama and return the LLM's reply as text."""
    body = json.dumps({"model": MODEL, "messages": messages, "stream": False,
                       "options": OPTIONS}).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        return json.load(response)["message"]["content"]


def to_label(reply):
    """The first of the four emotion words in the reply, or None if there is none."""
    found = re.search("|".join(C.LABELS), reply.lower())
    return found.group(0) if found else None


def load_clips(name):
    """Clip id, true emotion and Whisper's text. MELD's own transcript is never loaded."""
    labels = load_split("train" if name == "examples" else name)[["clip_id", "emotion"]]
    heard = pd.read_csv(C.OUT_DIR / f"transcripts_{name}.csv")
    clips = labels.merge(heard, on="clip_id")
    clips["text"] = clips["text"].fillna("")   # a clip Whisper heard nothing in
    return clips


def few_shot_examples():
    """The 12 train lines for attempt 3, shuffled so the same emotion is never in a row."""
    shuffled = load_clips("examples").sample(frac=1, random_state=C.SEED)
    return list(zip(shuffled["text"], shuffled["emotion"]))


def classify(attempt, clips, examples):
    """One predicted emotion per clip, and how many replies had no emotion word.
    Those get 'neutral', the most common class."""
    preds, unparsed, start = [], 0, time.time()
    for i, text in enumerate(clips["text"], 1):
        label = to_label(ask(build(attempt, text, examples)))
        unparsed += label is None
        preds.append(label or "neutral")
        if i % 200 == 0:
            print(f"  {i}/{len(clips)} clips, {time.time() - start:.0f} s", flush=True)
    return preds, unparsed, time.time() - start


def macro_f1(truth, preds):
    return f1_score(truth, preds, labels=C.LABELS, average="macro", zero_division=0)


def tune():
    """Run every prompt on dev and keep a row per attempt."""
    dev = load_clips("dev")
    examples = few_shot_examples() if (C.OUT_DIR / "transcripts_examples.csv").exists() else None
    rows = []
    for attempt, what in ATTEMPTS.items():
        if attempt == 3 and examples is None:
            print("Skipping attempt 3: run  python llm_transcribe.py examples  first.")
            continue
        print(f"attempt {attempt}: {what}")
        preds, unparsed, seconds = classify(attempt, dev, examples)
        rows.append({"attempt": attempt, "prompt": what,
                     "dev_macro_f1": round(macro_f1(dev["emotion"], preds), 4),
                     "dev_accuracy": round(float((dev["emotion"] == preds).mean()), 4),
                     "unparsed": unparsed, "seconds": round(seconds)})
        print(f"  dev macro-F1 {rows[-1]['dev_macro_f1']:.3f}, {unparsed} unparsed replies")
        pd.DataFrame({"clip_id": dev["clip_id"], "text": dev["text"], "label": dev["emotion"],
                      "llm_pred": preds}).to_csv(
            C.OUT_DIR / f"llm_dev_attempt{attempt}_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(C.OUT_DIR / "llm_tuning.csv", index=False)


def final():
    """Run the prompt with the best dev macro-F1 on test, once."""
    tuning = pd.read_csv(C.OUT_DIR / "llm_tuning.csv")
    best = tuning.loc[tuning["dev_macro_f1"].idxmax()]
    attempt = int(best["attempt"])
    print(f"best on dev: attempt {attempt} ({best['dev_macro_f1']:.3f}), now reading test")

    # test is read from here on and only once
    test = load_clips("test")
    examples = few_shot_examples() if attempt == 3 else None
    preds, unparsed, seconds = classify(attempt, test, examples)
    truth = test["emotion"]
    per_class = f1_score(truth, preds, labels=C.LABELS, average=None, zero_division=0)
    quality = json.loads((C.OUT_DIR / "transcripts_test.json").read_text())
    full = {
        "model": f"{MODEL} (Ollama), prompted on Whisper large-v3 transcripts",
        "n_clips": len(test),
        "macro_f1": round(macro_f1(truth, preds), 4),
        "accuracy": round(float((truth == preds).mean()), 4),
        "per_class_f1": {lab: round(float(f), 4) for lab, f in zip(C.LABELS, per_class)},
        "dev": {"prompt_attempt": attempt, "prompt": best["prompt"],
                "best_val_macro_f1": float(best["dev_macro_f1"])},
        "unparsed_replies": unparsed,
        "empty_transcripts": quality["empty_transcripts"],
        "whisper_word_error_rate": quality["word_error_rate"],
        "options": OPTIONS,
        "timing_seconds_on_test": {"llm": round(seconds),
                                   "transcribing": quality["seconds"], "n_clips": len(test)},
    }
    (C.OUT_DIR / "llm_full_test.json").write_text(json.dumps(full, indent=2))
    print(json.dumps(full, indent=2))

    out = pd.DataFrame({"clip_id": test["clip_id"], "label": truth, "llm_pred": preds})
    out.to_csv(C.OUT_DIR / "llm_test_predictions.csv", index=False)
    # the 200 eval clips are test clips, so pick their rows by clip id
    evals = pd.read_csv(C.OUT_DIR / "eval_set.csv")[["item", "clip_id"]]
    texts = test[["clip_id", "text"]].rename(columns={"text": "heard"})
    evals.merge(out[["clip_id", "llm_pred"]], on="clip_id").merge(texts, on="clip_id").to_csv(
        C.OUT_DIR / "llm_predictions.csv", index=False)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("tune", "test"):
        raise SystemExit("Usage: python llm_prompt.py tune|test")
    tune() if mode == "tune" else final()


if __name__ == "__main__":
    main()
