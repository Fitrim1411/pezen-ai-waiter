# Pezen AI Waiter: voice pipeline

The speech-to-order pipeline behind **Pezen**, an iPad table app where diners order by talking.
The iPad records what the customer says and sends it here. This server turns the speech into cart actions and a short spoken reply.

```
WAV from the iPad ──► Whisper large-v3-turbo (MLX) ──► Llama 3.2 3B (MLX) ──► name → menu-id matching ──► {reply, actions, suggestions}
   "es teh dua, nasi goreng satu jangan pedas"                                       add Es Teh ×2 · add Nasi Goreng ×1 (jangan pedas)
```

Everything runs locally on an Apple Silicon Mac. No cloud API.

## Try it

```bash
pip install -r requirements.txt
python server.py                      # http://localhost:8001, downloads the models on first run

# text (what a suggestion-chip tap sends)
curl -s localhost:8001/infer -H 'Content-Type: application/json' \
  -d "{\"input\":{\"transcript\":\"es jeruk dua, ayam goreng satu jangan pedas\"},\"catalog\":$(cat samples/menu.json),\"cart\":[]}"

# voice
curl -s localhost:8001/infer -H 'Content-Type: application/json' \
  -d "{\"input\":{\"audio_base64\":\"$(base64 -i samples/order.wav)\"},\"catalog\":$(cat samples/menu.json),\"cart\":[]}"
```

The response includes the `transcript` (for voice), the `reply` to speak, and `actions` such as
`{"type":"add","menu_id":"d0…0b","quantity":2}`. Use `LLM_MODEL=mlx-community/Qwen2.5-7B-Instruct-4bit` for the more accurate but slower option.

## Benchmark

A case passes only if the exact cart actions come back. The 12 held-out cases were written before tuning and never used to tune.

| Pipeline | Test (20) | Held-out (12) | Median latency |
|---|---|---|---|
| v1 (original) | 8 | 3 | 3.6 s |
| **v2, Llama 3.2 3B** | **13** | **7** | **4.7 s** |
| v2, Qwen2.5 7B | 14 | 9 | 10.5 s |

Speech-to-text: mean WER 0.03 on formal and 0.21 on slang Indonesian (10 synthetic clips).
Details, the fixes, and what still fails are in [benchmark/results.md](benchmark/results.md).

## The fixes that moved the numbers

- **Names, not ids.** Small LLMs can't copy 24-character MongoDB ids. They wrote `"A"` or `"C"`, and every action was thrown away. Now the model writes the dish name and the server matches it to the menu.
- **Notes survive.** "jangan pedas" was being stripped from every action.
- **The prompt lists the actions.** Without that list the model invented types like `"clear"`.
- **One MLX thread.** The models were loaded on one thread and run on FastAPI's worker threads.

## Files

| File | What |
|---|---|
| `server.py` | FastAPI `/infer` and `/health`: audio checks → Whisper → LLM → validated actions |
| `benchmark/run.py` | accuracy and latency on `test_set.json` / `held_out.json` |
| `benchmark/stt.py` | Whisper WER through the same `/infer` audio path |
| `samples/` | demo menu and one recorded order |

## Team

Pezen was built by a team at the Apple Developer Institute for AI/ML. The iPad app, on-device MLX pipeline, and Rust backend live in the team's private repo
(built by Kemal Dwi Heldy Muhammad and the team). This repo holds my part: the server-side voice pipeline and its benchmark.
It follows the team's app contract, so the iPad app can use it by setting its AI Waiter URL to this server.
