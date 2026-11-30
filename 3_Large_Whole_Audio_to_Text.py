import gc
import json
import time
from pathlib import Path
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import soundfile as sf
import numpy as np 
import gc

def find_silence_cut_sample(
    audio: np.ndarray,
    sr: int,
    target_sec: float,
    search_window_sec: float = 20.0,
    min_sec: float = 120.0,
    max_sec: float = 210.0,
    frame_sec: float = 0.05,
) -> int:
  total_samples = len(audio)
  min_sample = int(min_sec * sr)
  max_sample = min(int(max_sec * sr), total_samples)
  if max_sample <= min_sample:
    return total_samples

  target_sample = int(np.clip(target_sec * sr, min_sample, max_sample))
  half_win = int((search_window_sec / 2.0) * sr)
  win_start = max(min_sample, target_sample - half_win)
  win_end = min(max_sample, target_sample + half_win)
  if win_end <= win_start:
    return target_sample

  frame_len = max(1, int(frame_sec * sr))
  window = audio[win_start:win_end].astype(np.float32, copy=False)
  n_frames = len(window) // frame_len
  if n_frames == 0:
    return target_sample

  frames = window[: n_frames * frame_len].reshape(n_frames, frame_len)
  rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
  best_frame = int(np.argmin(rms))
  cut_sample = win_start + best_frame * frame_len + (frame_len // 2)
  return int(np.clip(cut_sample, min_sample, max_sample))


def segment_audio_at_silence(
    wav_path: Path,
    target_sec: float = 165.0,
    min_sec: float = 120.0,
    max_sec: float = 210.0,
    search_window_sec: float = 20.0,
) -> list[dict]:
  
  audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
  if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

  total_samples = len(audio)
  total_sec = total_samples / sr
  if total_sec <= max_sec:
    return [{
        "seg_idx": 0,
        "start_offset_s": 0.0,
        "end_offset_s": round(total_sec, 3),
        "audio": audio,
        "sr": sr,
    }]

  segments = []
  seg_idx = 0
  cur_sample = 0
  next_target_sec = target_sec

  while cur_sample < total_samples:
    remaining_sec = (total_samples - cur_sample) / sr
    if remaining_sec <= max_sec:
      end_sample = total_samples
    else:
      end_sample = find_silence_cut_sample(
          audio=audio,
          sr=sr,
          target_sec=next_target_sec,
          search_window_sec=search_window_sec,
          min_sec=(cur_sample / sr) + min_sec,
          max_sec=(cur_sample / sr) + max_sec,
      )
      if end_sample <= cur_sample:
        end_sample = min(total_samples, cur_sample + int(target_sec * sr))

    start_offset_s = cur_sample / sr
    end_offset_s = end_sample / sr
    segments.append({
        "seg_idx": seg_idx,
        "start_offset_s": round(start_offset_s, 3),
        "end_offset_s": round(end_offset_s, 3),
        "audio": audio[cur_sample:end_sample],
        "sr": sr,
    })

    seg_idx += 1
    cur_sample = end_sample
    next_target_sec = (cur_sample / sr) + target_sec

  return segments


def offset_word_chunks(chunks: list[dict], offset_s: float) -> list[dict]:

  shifted = []
  for ch in chunks:
    ts = ch.get("timestamp")
    if ts is not None and len(ts) == 2:
      start_t = round(float(ts[0]) + offset_s, 3) if ts[0] is not None else None
      end_t = round(float(ts[1]) + offset_s, 3) if ts[1] is not None else None
      new_ts = (start_t, end_t)
    else:
      new_ts = ts
    shifted.append({
        "text": ch.get("text", ""),
        "timestamp": new_ts,
    })
  return shifted


def transcribe_file_by_segments(
    pipe,
    wav_path: Path,
    batch_size: int = 1,
    target_sec: float = 165.0,
    min_sec: float = 120.0,
    max_sec: float = 210.0,
) -> dict:

  segments = segment_audio_at_silence(
      wav_path=wav_path,
      target_sec=target_sec,
      min_sec=min_sec,
      max_sec=max_sec,
  )

  text_parts = []
  all_chunks = []
  segment_summary = []

  for seg in segments:
    offset_s = seg["start_offset_s"]
    res = pipe(
        [{"array": seg["audio"], "sampling_rate": seg["sr"]}],
        batch_size=batch_size,
        return_timestamps="word",
        generate_kwargs={
            "task": "transcribe",
            "language": "en",
        },
    )[0]

    seg_text = res.get("text", "").strip()
    if seg_text:
      text_parts.append(seg_text)

    all_chunks.extend(offset_word_chunks(res.get("chunks", []), offset_s))
    segment_summary.append({
        "seg_idx": seg["seg_idx"],
        "start_offset_s": offset_s,
        "end_offset_s": seg["end_offset_s"],
    })

    del res, seg
    gc.collect()
    if torch.cuda.is_available():
      torch.cuda.empty_cache()

  del segments
  gc.collect()

  return {
      "text": " ".join(text_parts).strip(),
      "chunks": all_chunks,
      "segments": segment_summary,
  }


device = "cuda:0" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device.startswith("cuda") else torch.float32
model_id = "openai/whisper-large-v3"

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id,
    dtype=dtype,
    low_cpu_mem_usage=True,
    use_safetensors=True,
).to(device)

processor = AutoProcessor.from_pretrained(model_id)

pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    dtype=dtype,
    device=device,
)

root_dir = Path(
    "/home/jet/UCDavis/Gesture_Speech_Semantic_Grounding/Semantic Grounding Project/audio/whole"
)
audio_extensions = {".wav"}
audio_data = []

for audio_path in root_dir.rglob("*"):
  if audio_path.is_file() and audio_path.suffix.lower() in audio_extensions:
    audio_data.append({
        "filename": audio_path.name,
        "relative_path": str(audio_path.relative_to(root_dir)),
        "absolute_path": str(audio_path.resolve()),
        "file_size_mb": round(audio_path.stat().st_size / (1024 * 1024), 2),
    })

audio_df = pd.DataFrame(audio_data)
jsonl_out = Path("large_whole_file_to_transcription.jsonl")

# seems like any file larger than 110mb crashes my computer
# test_filenames = {"2-3.wav"}
# df_large = audio_df[audio_df["filename"].isin(test_filenames)].reset_index(
#     drop=True
# )

df_large = (
    audio_df[audio_df["file_size_mb"] > 110.0]
    .sort_values("file_size_mb", ascending=True)
    .reset_index(drop=True)
)

print(f"Audio files to run: {len(df_large)}")

completed = set()
if jsonl_out.exists():
  with jsonl_out.open("r", encoding="utf-8") as f:
    for line in f:
      if line.strip():
        completed.add(json.loads(line)["relative_path"])

t0 = time.perf_counter()
for _, row in tqdm(df_large.iterrows(), total=len(df_large)):
  rel_path = row["relative_path"]
  if rel_path in completed:
    continue

  res = transcribe_file_by_segments(
      pipe=pipe,
      wav_path=Path(row["absolute_path"]),
      target_sec=165.0,
      min_sec=120.0,
      max_sec=210.0,
  )

  entry = {
      "relative_path": rel_path,
      "file_size_mb": row["file_size_mb"],
      "text": res["text"],
      "chunks": res["chunks"],
      "segments": res["segments"],
  }
  with jsonl_out.open("a", encoding="utf-8") as f:
    f.write(json.dumps(entry, ensure_ascii=False) + "\n")

  completed.add(rel_path)
  del res, entry
  gc.collect()
  if torch.cuda.is_available():
    torch.cuda.empty_cache()

print(f"Finished in {time.perf_counter() - t0:.2f}s")