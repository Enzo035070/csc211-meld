"""Step 14 (Lab 8 version): the test harness for the LLM approach.

The LLM (Llama 3.1 8B, run locally by Ollama) never hears the audio. It reads the words
Whisper large-v3 wrote down from the audio (step 13, llm_transcribe.py) and answers with one
of the four emotions. Nothing is trained: only the prompt changes between versions.

    python llm_harness.py              score every prompt in PROMPTS on the training subset
    python llm_harness.py val v2 v3    compare the best few prompts on dev
    python llm_harness.py test v3      run one prompt on test, once

Needs Ollama running and the model pulled once (ollama pull llama3.1:8b), and the transcripts:
llm_transcribe.py train, examples and dev first; test only at the very end.

Training subset: 200 train clips, 50 per emotion, chosen at random with seed 211, leaving out
the 12 few-shot example clips (llm_transcribe.py train). 50 per emotion so every emotion has
enough clips to score; one clip is worth 0.5 points of accuracy.
Every response is saved to outputs/llm_runs/<version>_<set>.jsonl. The first line is the setup
(model, options, schema, prompt); if that and the clips are unchanged, the saved responses are
used instead of calling the model again.
The answer is forced into a JSON schema that allows only the four labels. Anything else is
counted as INVALID, and INVALID counts as wrong. It is never replaced by a guess.
This replaces llm_prompt.py (the first version, which ran its prompts on dev only, read
answers with a regular expression and turned unreadable ones into neutral). Its three prompts
are kept here as v0, v2 and v3, rewritten in Lab 8's labelled sections (one message instead of
a system message, and few-shot examples inside the prompt instead of as earlier chat turns);
its test result is kept as outputs/llm_attempt1_*.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

SEED = 211
LABELS = ["anger", "joy", "neutral", "sadness"]
MELD_DIR = Path(r"D:\csc211-meld\data")  # manifest.csv and audio
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"  # transcripts, saved responses and the prompt log

# the number instead of "localhost", which made every request wait 2 s on this computer
URL = "http://127.0.0.1:11434/api/chat"
MODEL = "llama3.1:8b"  # Ollama 0.40.15
OPTIONS = {
    "temperature": 0,  # always take the most likely next token, so runs repeat
    "seed": SEED,
    "num_ctx": 4096,  # context window in tokens; the longest prompt (v3) is under 1,000
    "num_predict": 32,  # room for the short JSON answer
}
# the JSON the model must answer in: exactly one of the labels
SCHEMA = {
    "type": "object",
    "properties": {"emotion": {"type": "string", "enum": LABELS}},
    "required": ["emotion"],
}
RUNS = OUT_DIR / "llm_runs"


def load_split(split):
    """Manifest rows for one split: the 4 emotions, clips 1 to 10 s long"""
    df = pd.read_csv(MELD_DIR / "manifest.csv")
    keep = ((df["split"] == split) & df["emotion"].isin(LABELS)
            & df["duration_s"].between(1.0, 10.0))
    return df[keep].reset_index(drop=True)

TASK = """<task>
Label the emotion of one spoken line from the TV show Friends. You only see the words,
written down automatically from the audio, so they may contain small mistakes.
</task>"""
LABELS_V0 = """<labels>
anger
joy
neutral
sadness
</labels>"""
LABELS_V1 = """<labels>
sadness
neutral
joy
anger
</labels>"""
MEANINGS = """<labels>
anger: annoyed, irritated, shouting or furious
joy: happy, amused, excited or laughing
neutral: a plain statement, question or greeting with no strong feeling
sadness: upset, disappointed, hurt or crying
</labels>"""
LINE = """<line>
{line}
</line>

Answer with exactly one of the labels."""


def examples_block():
    """The 12 few-shot lines (3 per emotion) from train, with their labels, in a shuffled
    order so the same emotion is never listed in a row. Their clips are not in any scored set."""
    labels = load_split("train")[["clip_id", "emotion"]]
    shown = labels.merge(pd.read_csv(OUT_DIR / "transcripts_examples.csv"), on="clip_id")
    shown = shown.sample(frac=1, random_state=SEED)
    parts = [f"<example_{i}>\n{text}\nAnswer: {emotion}\n</example_{i}>"
             for i, (text, emotion) in enumerate(zip(shown["text"], shown["emotion"]), 1)]
    return "<examples>\n" + "\n\n".join(parts) + "\n</examples>"


# One entry per prompt version. {line} is replaced by each clip's transcript.
# The change and the hypothesis are written above each version BEFORE it is run.
PROMPTS = {
    # baseline (llm_prompt.py attempt 1): the task and the four labels
    "v0": f"{TASK}\n\n{LABELS_V0}\n\n{LINE}",

    # control: v0 with the labels listed in reverse order
    # hypothesis: this should not matter, so the change in score is the noise floor;
    #             a later change must beat it to count
    "v1": f"{TASK}\n\n{LABELS_V1}\n\n{LINE}",

    # change: a short meaning for each label (llm_prompt.py attempt 2)
    # hypothesis: the model calls many lines neutral; saying what each emotion sounds like in
    #             words (e.g. joy = amused, laughing) will move some of those to the right emotion
    "v2": f"{TASK}\n\n{MEANINGS}\n\n{LINE}",

    # change: v2 plus 12 labelled example lines from train, 3 per emotion (llm_prompt.py attempt 3)
    # hypothesis: real examples show how short and casual the lines are, and how little some
    #             emotions show in the words, so the model will copy the right threshold
    "v3": f"{TASK}\n\n{MEANINGS}\n\n{examples_block()}\n\n{LINE}",

    # Error analysis of v0 on train: the largest group of mistakes is joy called neutral
    # (22 of 50 joy clips), almost all short greetings and thanks ("Hey.", "Thanks.",
    # "Rach. Hi. Hi."). v2's meanings made this worse (37), so v4 and v5 build on v0.
    # change: v0 plus one sentence in <task> about how greetings sound in this show
    # hypothesis: the friends greet each other warmly, and MELD labels many of those lines
    #             joy; saying so will fix joy-as-neutral mistakes without breaking much else
    "v4": f"{TASK[:-7]}In this show, short greetings, thanks and friendly teasing between the\n"
          f"friends are usually said happily.\n</task>\n\n{LABELS_V0}\n\n{LINE}",

    # The second largest group in v0: neutral called anger (14 of 50), mostly questions and
    # mild disagreement ("So what if you saw him with a girl?").
    # change: v4 plus one sentence in <task> saying questions are not anger by themselves
    # hypothesis: the model reads a challenging question as anger; saying that a question or
    # disagreement needs clear annoyance to be anger will fix some of those
    "v5": f"{TASK[:-7]}In this show, short greetings, thanks and friendly teasing between the\n"
          f"friends are usually said happily. A question or a disagreement is not anger unless\n"
          f"the speaker is clearly annoyed.\n</task>\n\n{LABELS_V0}\n\n{LINE}",
}


def load_set(name):
    """Clip id, true emotion and Whisper's text. MELD's own transcript is never loaded."""
    labels = load_split(name)[["clip_id", "emotion"]]
    heard = pd.read_csv(OUT_DIR / f"transcripts_{name}.csv")
    clips = labels.merge(heard, on="clip_id")  # train: only the transcribed subset
    clips["text"] = clips["text"].fillna("")  # a clip Whisper heard nothing in
    return clips


def predict(prompt, text):
    """Ask the model about one line. Returns (label or None, raw reply, seconds, prompt tokens)."""
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt.replace("{line}", text)}],
        "format": SCHEMA,
        "options": OPTIONS,
        "stream": False,
    }).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request) as response:
        reply = json.load(response)
    seconds = time.perf_counter() - start
    raw = reply["message"]["content"]
    try:
        label = json.loads(raw)["emotion"]
    except (json.JSONDecodeError, KeyError, TypeError):
        label = None
    return (label if label in LABELS else None), raw, seconds, reply.get("prompt_eval_count")


def run(version, clips, set_name):
    """Run one prompt on every clip and save every response. Reuses saved responses when
    the setup and the clips are unchanged."""
    prompt = PROMPTS[version]
    setup = {"model": MODEL, "options": OPTIONS, "schema": SCHEMA, "prompt": prompt}
    path = RUNS / f"{version}_{set_name}.jsonl"
    if path.exists():
        lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines and lines[0] == setup and [r["clip_id"] for r in lines[1:]] == list(clips["clip_id"]):
            print(f"\n{version} ({set_name}): unchanged, using the saved responses in {path.name}")
            return lines[1:]

    print(f"\n===== {version} ({set_name}): the exact prompt for {clips['clip_id'].iloc[0]} =====")
    print(prompt.replace("{line}", clips["text"].iloc[0]))
    print("=====")
    results = []
    RUNS.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(setup) + "\n")
        for clip_id, text in zip(clips["clip_id"], clips["text"]):
            label, raw, seconds, tokens = predict(prompt, text)
            result = {"clip_id": clip_id, "prediction": label, "raw": raw,
                      "seconds": round(seconds, 3), "prompt_tokens": tokens}
            f.write(json.dumps(result) + "\n")
            results.append(result)
    return results


def preds_of(results):
    return [r["prediction"] or "INVALID" for r in results]


def macro_f1(truth, preds):
    # INVALID is not one of the labels, so it always counts as wrong
    return f1_score(truth, preds, labels=LABELS, average="macro", zero_division=0)


def compare(versions, clips, set_name):
    """Score each version on the same clips; list fixes and breaks against the first."""
    unknown = [v for v in versions if v not in PROMPTS]
    if unknown:
        sys.exit(f"No such prompt(s): {unknown}")
    truth = clips["emotion"].tolist()
    correct, rows = {}, []
    for version in versions:
        results = run(version, clips, set_name)
        preds = preds_of(results)
        correct[version] = [p == t for p, t in zip(preds, truth)]
        rows.append({
            "version": version,
            "set": set_name,
            "n_clips": len(clips),
            "macro_f1": round(macro_f1(truth, preds), 4),
            "accuracy": round(sum(correct[version]) / len(clips), 4),
            "invalid": preds.count("INVALID"),
            "seconds_per_clip": round(sum(r["seconds"] for r in results) / len(results), 3),
            "prompt_tokens_max": max(r["prompt_tokens"] or 0 for r in results),
            "predicted": {lab: preds.count(lab) for lab in LABELS},
        })
        r = rows[-1]
        print(f"{version}: macro-F1 {r['macro_f1']:.3f}, accuracy {r['accuracy']:.3f} on "
              f"{len(clips)} {set_name} clips, {r['invalid']} invalid, "
              f"{r['seconds_per_clip']:.2f} s per clip, predicted {r['predicted']}")
    base = versions[0]
    for version in versions[1:]:
        fixes = sum(new and not old for old, new in zip(correct[base], correct[version]))
        breaks = sum(old and not new for old, new in zip(correct[base], correct[version]))
        print(f"{version} vs {base}: {fixes} fixes, {breaks} breaks")
        next(r for r in rows if r["version"] == version).update(
            {f"fixes_vs_{base}": fixes, f"breaks_vs_{base}": breaks})
    log = OUT_DIR / "llm_prompt_log.csv"
    old = pd.read_csv(log) if log.exists() else pd.DataFrame()
    if len(old):
        old = old[~((old["set"] == set_name) & old["version"].isin(versions))]
    table = pd.concat([old, pd.DataFrame(rows).drop(columns="predicted")], ignore_index=True)
    table.to_csv(log, index=False)


def test(version):
    """Run one prompt on test, ONCE. Writes the files the evaluation scripts read."""
    clips = load_set("test")
    results = run(version, clips, "test")
    preds = preds_of(results)
    truth = clips["emotion"]
    per_class = f1_score(truth, preds, labels=LABELS, average=None, zero_division=0)
    quality = json.loads((OUT_DIR / "transcripts_test.json").read_text())
    full = {
        "model": f"{MODEL} (Ollama), prompted on Whisper large-v3 transcripts",
        "prompt_version": version,
        "n_clips": len(clips),
        "macro_f1": round(macro_f1(truth, preds), 4),
        "accuracy": round(float((truth == pd.Series(preds)).mean()), 4),
        "per_class_f1": {lab: round(float(f), 4) for lab, f in zip(LABELS, per_class)},
        "invalid_replies": preds.count("INVALID"),
        "empty_transcripts": quality["empty_transcripts"],
        "whisper_word_error_rate": quality["word_error_rate"],
        "options": OPTIONS,
        "timing_seconds_on_test": {"llm": round(sum(r["seconds"] for r in results)),
                                   "transcribing": quality["seconds"], "n_clips": len(clips)},
    }
    (OUT_DIR / "llm_full_test.json").write_text(json.dumps(full, indent=2))
    print(json.dumps(full, indent=2))
    out = pd.DataFrame({"clip_id": clips["clip_id"], "label": truth, "llm_pred": preds})
    out.to_csv(OUT_DIR / "llm_test_predictions.csv", index=False)
    pd.DataFrame({"Example ID": clips["clip_id"], "LLM Prediction": preds}).to_csv(
        ROOT / "llm_eval.csv", index=False)
    # the 200 eval clips are test clips, so pick their rows by clip id
    evals = pd.read_csv(OUT_DIR / "eval_set.csv")[["item", "clip_id"]]
    heard = clips[["clip_id", "text"]].rename(columns={"text": "heard"})
    evals.merge(out[["clip_id", "llm_pred"]], on="clip_id").merge(heard, on="clip_id").to_csv(
        OUT_DIR / "llm_predictions.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        compare(list(PROMPTS), load_set("train"), "train")
    elif len(sys.argv) >= 3 and sys.argv[1] == "val":
        compare(sys.argv[2:], load_set("dev"), "dev")
    elif len(sys.argv) == 3 and sys.argv[1] == "test":
        test(sys.argv[2])
    else:
        sys.exit(__doc__)
