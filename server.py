"""
AI Waiter Pipeline — Fitri Maharani
=====================================
STT (Whisper MLX) + LLM (MLX, default Llama 3.2 3B) + FastAPI

Install:
    pip install -r requirements.txt

Jalankan:
    python server.py                                   # Llama 3.2 3B (default)
    LLM_MODEL=mlx-community/Qwen2.5-7B-Instruct-4bit python server.py

Test via curl:
    curl -X POST http://localhost:8001/infer \
      -H "Content-Type: application/json" \
      -d '{"audio_base64_segments":[],"has_transcript_chip":true,"table_number":"A1",
           "restaurant_name":"Warung Test","cart":[],"history":[],
           "catalog":[{"id":"m001","name":"Nasi Goreng","category":"Makanan","price":25000,"available":true}],
           "input":{"transcript":"mau nasi goreng 2","has_transcript_chip":true}}'
"""

import base64
import difflib
import io
import json
import logging
import re
import time
import os
import numpy as np
import urllib.request

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ══════════════════════════════════════════════════════
#  CONFIG — ubah di sini
# ══════════════════════════════════════════════════════

PORT           = 8001
WHISPER_MODEL  = "mlx-community/whisper-large-v3-turbo"
LLM_MODEL      = os.environ.get("LLM_MODEL", "mlx-community/Llama-3.2-3B-Instruct-4bit")
LLM_MAX_TOKENS = 300
TARGET_SR      = 16000
MIN_DURATION_S = 0.5

AI_LOGGER_URL: Optional[str] = None   # set ke URL log viewer Kemal kalau mau

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("ai-waiter")

# ══════════════════════════════════════════════════════
#  PYDANTIC MODELS
# ══════════════════════════════════════════════════════

class AudioInput(BaseModel):
    transcript:            Optional[str]       = None
    audio_segments:        Optional[List[str]] = None   # what the iPad app sends (AI_PIPELINE_CONTRACT)
    audio_base64_segments: Optional[List[str]] = None
    audio_base64:          Optional[str]       = None
    has_transcript_chip:   bool                = False
    pipeline_version:      Optional[str]       = None

    def segments(self) -> List[str]:
        segs = self.audio_segments or self.audio_base64_segments
        if segs:
            return [s for s in segs if s and len(s) > 10]
        if self.audio_base64:
            return [self.audio_base64]
        return []

class CartItem(BaseModel):
    menu_id:  str
    name:     str
    quantity: int
    price:    int
    note:     Optional[str] = None

class CatalogItem(BaseModel):
    id:          str
    name:        str
    category:    str
    price:       int
    description: Optional[str] = ""
    available:   bool          = True

class HistoryTurn(BaseModel):
    role:    str
    content: str

class InferRequest(BaseModel):
    # Format Kemal (top-level audio)
    audio_base64_segments: Optional[List[str]] = None
    audio_segments:        Optional[int]        = None   # count only, ignored
    has_transcript_chip:   bool                 = False
    pipeline_version:      Optional[str]        = None

    # Identitas
    session_id:      Optional[str] = ""
    restaurant_id:   Optional[str] = ""
    restaurant_name: Optional[str] = ""
    table_number:    str           = "A1"

    # Format lama (nested input{})
    input: Optional[AudioInput] = None

    # Data
    cart:    List[CartItem]    = []
    catalog: List[CatalogItem] = []
    history: List[HistoryTurn] = []

    def get_segments(self) -> List[str]:
        if self.audio_base64_segments:
            return [s for s in self.audio_base64_segments if s and len(s) > 100]
        if self.input:
            return self.input.segments()
        return []

    def get_chip_transcript(self) -> Optional[str]:
        if self.has_transcript_chip and self.input and self.input.transcript:
            return self.input.transcript
        if self.input and self.input.has_transcript_chip and self.input.transcript:
            return self.input.transcript
        return None

class Action(BaseModel):
    type:     str
    menu_id:  Optional[str] = None
    quantity: Optional[int] = None
    note:     Optional[str] = None

class InferResponse(BaseModel):
    session_id:  str
    reply:       str
    actions:     List[Dict[str, Any]] = []
    suggestions: List[str]            = []
    transcript:  Optional[str]        = None

# ══════════════════════════════════════════════════════
#  GLOBAL MODEL HOLDERS
# ══════════════════════════════════════════════════════

_whisper_ready = False
_llm_model     = None
_llm_tokenizer = None
# MLX's Metal streams are per-thread: load and run every model on this one worker.
_mlx = ThreadPoolExecutor(max_workers=1)

# ══════════════════════════════════════════════════════
#  STARTUP
# ══════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    _mlx.submit(_load_models).result()
    log.info(f"Server ready at http://localhost:{PORT}")
    yield
    log.info("Shutting down.")

def _load_models():
    global _whisper_ready, _llm_model, _llm_tokenizer
    log.info("Loading Whisper...")
    import mlx_whisper
    dummy = np.zeros(TARGET_SR, dtype=np.float32)
    mlx_whisper.transcribe(dummy, path_or_hf_repo=WHISPER_MODEL)
    _whisper_ready = True
    log.info("Whisper ready.")

    log.info("Loading LLM...")
    from mlx_lm import load
    _llm_model, _llm_tokenizer = load(LLM_MODEL)
    log.info("LLM ready.")

app = FastAPI(title="AI Waiter Pipeline — Fitri", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ══════════════════════════════════════════════════════
#  AI LOGGER
# ══════════════════════════════════════════════════════

def ai_log(session_id: str, step: str, data: dict):
    if not AI_LOGGER_URL:
        return
    try:
        payload = json.dumps({
            "session_id": session_id,
            "step":       step,
            "data":       data,
            "timestamp":  int(time.time() * 1000),
        }).encode()
        req = urllib.request.Request(
            AI_LOGGER_URL, data=payload,
            headers={"Content-Type": "application/json"}, method="POST"
        )
        urllib.request.urlopen(req, timeout=2)
    except Exception:
        pass

# ══════════════════════════════════════════════════════
#  AUDIO UTILS
# ══════════════════════════════════════════════════════

def decode_wav(audio_b64: str) -> tuple:
    """Decode base64 WAV — support PCM, float32, 24-bit via soundfile."""
    import soundfile as sf
    raw_bytes = base64.b64decode(audio_b64)
    audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    log.info(f"WAV: {sr}Hz, 1ch, float32, {len(audio)} frames")
    return audio, sr

def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    from scipy.signal import resample as sp_resample
    n = int(len(audio) * target_sr / orig_sr)
    resampled = sp_resample(audio, n)
    log.info(f"Resampled {orig_sr}Hz → {target_sr}Hz ({len(audio)} → {len(resampled)} samples)")
    return resampled.astype(np.float32)

def quality_check(audio: np.ndarray, sr: int) -> Optional[str]:
    duration = len(audio) / sr
    if duration < MIN_DURATION_S:
        return f"audio terlalu pendek ({duration:.2f}s)"
    peak = float(np.max(np.abs(audio)))
    if peak < 0.005:
        return f"audio terlalu pelan (peak={peak:.4f})"
    clipped = float(np.sum(np.abs(audio) >= 1.0)) / len(audio)
    if clipped > 0.01:
        return f"audio clipping parah ({clipped*100:.1f}%)"
    return None

def normalize_audio(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio)))
    if peak > 1.0:
        audio = audio / peak * 0.95
        log.info(f"Audio normalized: peak {peak:.3f} → 0.95")
    return audio

# ══════════════════════════════════════════════════════
#  STT — WHISPER MLX
# ══════════════════════════════════════════════════════

def run_stt(audio: np.ndarray) -> tuple:
    import mlx_whisper
    t0 = time.time()
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=WHISPER_MODEL,
        language=None,
        task="transcribe",
        condition_on_previous_text=False,
        no_speech_threshold=0.5,
        fp16=True,
    )
    text     = result["text"].strip()
    lang     = result.get("language", "id")
    segments = result.get("segments", [])
    conf     = 0.0
    if segments:
        avg  = float(np.mean([s.get("avg_logprob", -1.0) for s in segments]))
        conf = max(0.0, min(100.0, (avg + 1.0) * 100.0))
    log.info(f"STT [{lang}] conf={conf:.0f}% latency={time.time()-t0:.2f}s: {text[:80]}")
    return text, conf, lang

# ══════════════════════════════════════════════════════
#  LLM — LLAMA 3.2 3B MLX
# ══════════════════════════════════════════════════════

def build_system_prompt(catalog: List[CatalogItem], cart: List[CartItem],
                         table_number: str, restaurant_name: str = "") -> str:
    resto = f" {restaurant_name}" if restaurant_name else ""

    avail   = [c for c in catalog if c.available]
    unavail = [c for c in catalog if not c.available]

    catalog_text = "\n".join(
        f"- {c.name} | {c.category} | Rp {c.price:,} | {c.description or ''}"
        for c in avail
    )
    unavail_text = ""
    if unavail:
        unavail_text = "\n\nMENU HABIS (jangan di-add):\n" + "\n".join(f"- {c.name}" for c in unavail)

    if cart:
        cart_lines = "\n".join(
            f"- {i.name} x{i.quantity}{(' (' + i.note + ')') if i.note else ''} (Rp {i.price:,})"
            for i in cart
        )
        total     = sum(i.price * i.quantity for i in cart)
        cart_text = cart_lines + f"\nTotal: Rp {total:,}"
    else:
        cart_text = "(kosong)"

    return f"""Kamu AI Waiter restoran{resto}, melayani Meja {table_number}. Jawab singkat, natural, bahasa sama dengan pelanggan.

MENU (tulis "menu" persis seperti nama di sini):
{catalog_text}{unavail_text}

CART SEKARANG:
{cart_text}

OUTPUT: JSON saja, tanpa teks lain.
{{"reply":"...","actions":[...],"suggestions":[...]}}

ACTIONS (hanya tipe ini):
- {{"type":"add","menu":"<nama>","quantity":N,"note":"<opsional>"}}  tambah item
- {{"type":"remove","menu":"<nama>"}}  hapus item dari cart
- {{"type":"set_quantity","menu":"<nama>","quantity":N}}  ubah jumlah item yang SUDAH di cart
- {{"type":"clear_cart"}}  kosongkan semua pesanan
- {{"type":"checkout"}}  pelanggan selesai pesan / mau bayar

CONTOH (anggap menu: Nasi Goreng Rp25000, Es Teh Rp5000):
User: "mau nasi goreng 2"
-> {{"reply":"2 Nasi Goreng sudah masuk! Ada yang lain?","actions":[{{"type":"add","menu":"Nasi Goreng","quantity":2}}],"suggestions":["Tambah minuman","Sudah cukup"]}}
User: "es teh 1 sama nasi goreng 1 lagi"
-> {{"reply":"Es Teh 1 dan Nasi Goreng 1 sudah masuk!","actions":[{{"type":"add","menu":"Es Teh","quantity":1}},{{"type":"add","menu":"Nasi Goreng","quantity":1}}],"suggestions":["Sudah cukup"]}}
User: "nasi goreng 1 jangan pedas, es teh 2, nasi goreng 1 lagi"
-> {{"reply":"Siap, Nasi Goreng 1 jangan pedas, Es Teh 2, dan Nasi Goreng 1 sudah masuk.","actions":[{{"type":"add","menu":"Nasi Goreng","quantity":1,"note":"jangan pedas"}},{{"type":"add","menu":"Es Teh","quantity":2}},{{"type":"add","menu":"Nasi Goreng","quantity":1}}],"suggestions":["Sudah cukup"]}}
User: "nasi gorengnya pakai telur ya" (cart: Nasi Goreng x1)
-> {{"reply":"Baik, Nasi Goreng pakai telur.","actions":[{{"type":"remove","menu":"Nasi Goreng","quantity":1}},{{"type":"add","menu":"Nasi Goreng","quantity":1,"note":"pakai telur"}}],"suggestions":["Sudah cukup"]}}
User: "es tehnya jadi empat" (cart: Es Teh x2)
-> {{"reply":"Es Teh jadi 4.","actions":[{{"type":"set_quantity","menu":"Es Teh","quantity":4}}],"suggestions":["Sudah cukup"]}}
User: "nasi goreng dua, eh satu aja"
-> {{"reply":"Nasi Goreng 1 sudah masuk.","actions":[{{"type":"add","menu":"Nasi Goreng","quantity":1}}],"suggestions":["Tambah minuman"]}}
User: "ga jadi pesan semua" (cart: Nasi Goreng x1, Es Teh x1)
-> {{"reply":"Baik, semua pesanan dikosongkan.","actions":[{{"type":"clear_cart"}}],"suggestions":["Pesan lagi"]}}
User: "total berapa?"
-> {{"reply":"Total sekarang Rp 55,000.","actions":[],"suggestions":["Sudah cukup","Tambah lagi"]}}
User: "mau sate" (tidak ada di menu)
-> {{"reply":"Maaf, Sate tidak tersedia. Mau pesan yang lain?","actions":[],"suggestions":["Lihat menu"]}}
User: "sudah, bayar"
-> {{"reply":"Baik! Silakan pilih metode pembayaran.","actions":[{{"type":"checkout"}}],"suggestions":[]}}

ATURAN:
- Item + quantity jelas -> LANGSUNG add, JANGAN tanya konfirmasi
- SETIAP item yang disebut = 1 action sendiri, jangan ada yang terlewat
- Permintaan khusus (pedas, es sedikit, tanpa bawang) -> "note" singkat huruf kecil di action itu
- Item tidak ada di catalog -> actions:[] + bilang tidak tersedia
- Ralat ("eh", "nggak", "maksudnya") -> pakai yang TERAKHIR saja
- Cart tidak kosong + pelanggan bilang sudah cukup/selesai/bayar -> checkout
- "menu" WAJIB nama dari MENU, jangan karang
- reply max 2 kalimat, plain text, tanpa emoji
- suggestions 2-3 opsi relevan, boleh []
- Kalau ambigu -> actions:[] + tanya balik"""

def build_messages(system: str, history: List[HistoryTurn], transcript: str) -> list:
    messages = [{"role": "system", "content": system}]
    for turn in history[-10:]:
        if turn.content == "\U0001f399":
            continue
        messages.append({"role": turn.role, "content": turn.content})
    messages.append({"role": "user", "content": transcript})
    return messages

def _run_llm(messages: list) -> str:
    from mlx_lm import generate
    prompt = _llm_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    log.info(f"LLM prompt length: {len(prompt)} chars")
    prompt += "{"   # paksa output JSON
    raw = generate(
        _llm_model, _llm_tokenizer,
        prompt=prompt, max_tokens=LLM_MAX_TOKENS, verbose=True,
    )
    return "{" + raw

def resolve_menu(name, catalog: List[CatalogItem]) -> Optional[str]:
    """Map the item name the LLM wrote to a catalog id (exact, then closest name)."""
    if not name:
        return None
    by_name = {c.name.lower(): c.id for c in catalog}
    hit = difflib.get_close_matches(str(name).lower().strip(), list(by_name), n=1, cutoff=0.8)
    return by_name[hit[0]] if hit else None

def parse_llm_output(raw: str, catalog: List[CatalogItem]) -> dict:
    original = raw.strip()
    log.info(f"PARSE raw: {raw[:200]}")

    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if m: raw = m.group(1).strip()
    m = re.search(r"\{[\s\S]*\}", raw)
    if m: raw = m.group(0)

    try:
        parsed = json.loads(raw.strip())
    except json.JSONDecodeError:
        plain = re.sub(r"```.*?```", "", original, flags=re.DOTALL).strip()
        if plain:
            return {"reply": plain, "actions": [], "suggestions": []}
        return {"reply": "Maaf, bisa diulangi?", "actions": [], "suggestions": []}

    # Validasi actions
    cmap        = {c.id: c for c in catalog}
    valid       = []
    has_checkout = False
    valid_types = {"add", "remove", "set_quantity", "clear_cart", "checkout"}

    for a in parsed.get("actions", []):
        t = a.get("type")
        if t not in valid_types:
            continue
        if t == "clear_cart":
            valid.append({"type": "clear_cart"})
            continue
        if t == "checkout":
            has_checkout = True
            continue
        mid = a.get("menu_id") if a.get("menu_id") in cmap else resolve_menu(a.get("menu"), catalog)
        if not mid:
            log.warning(f"Unknown menu: {a.get('menu') or a.get('menu_id')} — dibuang")
            continue
        if t == "add" and not cmap[mid].available:
            log.warning(f"Item tidak available: {mid} — dibuang")
            continue
        try:
            qty = int(float(a.get("quantity", 1)))
        except (TypeError, ValueError):
            qty = 1
        if qty < 1:
            continue
        action = {"type": t, "menu_id": mid, "quantity": qty}
        note = str(a.get("note") or "").strip().lower()
        if note:
            action["note"] = note
        valid.append(action)

    if has_checkout:
        valid.append({"type": "checkout"})

    parsed["actions"] = valid

    raw_sugs = parsed.get("suggestions", [])
    if not isinstance(raw_sugs, list):
        raw_sugs = []
    parsed["suggestions"] = [str(s) for s in raw_sugs if s and s not in ("chip 1","chip 2","chip 3")][:3]
    parsed["reply"]       = str(parsed.get("reply", "") or "")

    log.info(f"PARSE OK — actions:{len(valid)} reply:{parsed['reply'][:60]}")
    return parsed

def run_llm_inference(transcript: str, catalog: List[CatalogItem], cart: List[CartItem],
                      history: List[HistoryTurn], table_number: str, restaurant_name: str = "") -> dict:
    system   = build_system_prompt(catalog, cart, table_number, restaurant_name)
    messages = build_messages(system, history, transcript)
    log.info(f"LLM input: {transcript}")
    t0 = time.time()
    try:
        raw = _run_llm(messages)
    except Exception as e:
        import traceback
        log.error(f"LLM error: {e}")
        log.error(traceback.format_exc())
        return {"reply": "Maaf ada gangguan. Silakan coba lagi.", "actions": [], "suggestions": []}
    log.info(f"LLM latency: {time.time()-t0:.2f}s")
    return parse_llm_output(raw, catalog)

# ══════════════════════════════════════════════════════
#  MAIN ENDPOINT
# ══════════════════════════════════════════════════════

@app.post("/infer", response_model=InferResponse)
def infer(req: InferRequest):
    return _mlx.submit(_infer, req).result()

def _infer(req: InferRequest):
    t_start  = time.time()
    segments = req.get_segments()
    session_id = req.session_id or f"sess-{int(time.time())}"

    log.info(f"[{session_id[:8]}] table={req.table_number} segments={len(segments)} "
             f"chip={req.has_transcript_chip} restaurant={req.restaurant_name or ''}")

    ai_log(session_id, "start", {
        "session_id":      session_id,
        "table_number":    req.table_number,
        "restaurant_name": req.restaurant_name or "",
        "audio_segments":  len(segments),
        "whisper_model":   WHISPER_MODEL,
        "llm_model":       LLM_MODEL,
    })

    # ── PATH A: audio segments ──
    if segments:
        transcript_parts = []
        for i, seg_b64 in enumerate(segments):
            try:
                audio, sr = decode_wav(seg_b64)
            except Exception as e:
                log.error(f"WAV decode error segment {i}: {e}")
                continue

            issue = quality_check(audio, sr)
            if issue:
                log.warning(f"Segment {i}: {issue}")
                continue

            audio = resample(audio, sr, TARGET_SR)
            audio = normalize_audio(audio)

            t_stt       = time.time()
            text, conf, lang = run_stt(audio)
            stt_latency = time.time() - t_stt

            ai_log(session_id, "stt", {
                "segment": i, "transcript": text,
                "confidence": round(conf, 1), "language": lang,
                "latency_ms": round(stt_latency * 1000),
            })

            if text and conf >= 40:
                transcript_parts.append(text)
            else:
                log.warning(f"Segment {i} low conf {conf:.0f}%: {text}")

        transcript = " ".join(transcript_parts).strip()
        if not transcript:
            ai_log(session_id, "error", {"reason": "no_transcript"})
            return InferResponse(
                session_id=session_id,
                reply="Maaf, suaranya kurang jelas. Bisa diulangi?",
                actions=[], suggestions=["Ulangi"]
            )

    # ── PATH B: chip tap ──
    elif req.get_chip_transcript():
        transcript = req.get_chip_transcript()
        log.info(f"Chip tap: {transcript}")
        ai_log(session_id, "chip", {"transcript": transcript})

    elif req.input and req.input.transcript:
        transcript = req.input.transcript
        log.info(f"Transcript direct: {transcript}")

    else:
        raise HTTPException(status_code=400, detail="Harus ada audio_base64_segments atau transcript")

    # ── LLM ──
    t_llm  = time.time()
    result = run_llm_inference(
        transcript=transcript,
        catalog=req.catalog,
        cart=req.cart,
        history=req.history,
        table_number=req.table_number,
        restaurant_name=req.restaurant_name or "",
    )
    llm_lat = time.time() - t_llm

    ai_log(session_id, "llm", {
        "transcript": transcript,
        "reply":      result.get("reply", ""),
        "actions":    result.get("actions", []),
        "latency_ms": round(llm_lat * 1000),
        "model":      LLM_MODEL,
    })

    total = time.time() - t_start
    log.info(f"[{session_id[:8]}] total={total:.2f}s actions={len(result.get('actions',[]))} "
             f"reply={result.get('reply','')[:60]}")

    ai_log(session_id, "done", {
        "total_latency_ms": round(total * 1000),
        "actions_count":    len(result.get("actions", [])),
    })

    return InferResponse(
        session_id  = session_id,
        reply       = result.get("reply", ""),
        actions     = result.get("actions", []),
        suggestions = result.get("suggestions", []),
        transcript  = transcript if segments else None,
    )

# ── Health check ──
@app.get("/health")
def health():
    return {
        "status":        "ok",
        "whisper_model": WHISPER_MODEL,
        "llm_model":     LLM_MODEL,
        "whisper_ready": _whisper_ready,
        "llm_ready":     _llm_model is not None,
    }

# ══════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)