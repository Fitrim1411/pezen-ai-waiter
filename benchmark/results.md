# Pipeline benchmark

A case passes only if the pipeline returns exactly the expected cart actions (type, item, quantity, note, in order).
Text goes straight to the LLM (same path as a suggestion-chip tap), so these numbers measure ordering logic, not STT.

- `test_set.json`: 20 cases (orders, multi-item, notes, quantity changes, removals, clear, checkout, questions, ambiguity, self-repair).
  TC016 was changed from `set_note`, which the app contract doesn't have, to `remove` + `add` with a note.
- `held_out.json`: 12 new cases written **before** the v2 prompt changes and never used to tune them.

Run: start `python server.py`, then `python run.py` and `python run.py --test-set held_out.json`. Apple Silicon (M-series), MLX.

## Results

| Pipeline | Test (20) | Held-out (12) | Median latency |
|---|---|---|---|
| v1: original `server.py`, Llama 3.2 3B | 8 | 3 | 3.6 s |
| **v2, Llama 3.2 3B (default)** | **13** | **7** | **4.7 s** |
| v2, Gemma 3 4B | 9 | 8 | 7.8 s |
| v2, Qwen2.5 7B | 14 | 9 | 10.5 s |

Both sets combined: v1 34% → v2 63% with the same model; Qwen2.5 7B reaches 72% but is twice as slow.
For a spoken conversation, waiting 10 s per turn is too long, so Llama 3.2 3B stays the default
(`LLM_MODEL=mlx-community/Qwen2.5-7B-Instruct-4bit python server.py` for the accurate option).

## What v2 fixed

| Problem found | Fix |
|---|---|
| `python server.py` actually started `coba_server.py` | entrypoint runs this file's `app` |
| Small LLMs can't copy 24-char MongoDB ids; they wrote `"A"`, `"C"`, … and every action was dropped | the LLM writes the menu **name**; the server maps it to the id (exact, then closest name ≥ 0.8) |
| `note` ("jangan pedas") was stripped from every action | kept, lowercased |
| The prompt never listed the action types, so the model invented `"clear"` | action list + examples for quantity change, clear, self-repair, notes, 3-item orders |
| Model loaded on one thread, run on FastAPI's worker threads (MLX Metal crash risk) | every MLX call runs on one worker thread |

## Still failing

- Self-repair inside a sentence ("dua eh tiga", "ayam bakar satu eh nggak ayam goreng dua"): the model often keeps both.
- Ambiguous items ("mau mie satu" with two noodle dishes): the model picks one instead of asking.
- Notes are matched leniently (expected words must appear in the note), so "sedikit" for "es sedikit" still fails.

## Speech-to-text (`stt.py`)

Whisper large-v3-turbo through the same `/infer` audio path, on 10 synthetic (TTS) Indonesian clips.
WER after writing numbers as words on both sides ("2" = "dua"):

| Style | Clips | Mean WER |
|---|---|---|
| Formal | 5 | 0.03 |
| Informal / slang | 5 | 0.21 |

Slang is the weak spot ("bang gue" → "banggu", "nasgor" → "nas gua"). These are synthetic voices, so treat this as a sanity check, not a field result.
