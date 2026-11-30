import gc
import json
import time
from pathlib import Path
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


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

BATCH_SIZE = 1 # ok batchsize 1 vs 8 does nothing

# root_dir = Path("/home/jet/UCDavis/Gesture_Speech_Semantic_Grounding/Semantic Grounding Project/audio/segments")
root_dir = Path("/home/jet/UCDavis/Gesture_Speech_Semantic_Grounding/Semantic Grounding Project/audio/whole")
audio_extensions = {".wav"}
audio_data = []
audio_suffix_set = set()



for audio_path in root_dir.rglob("*"):

 
    if audio_path.suffix.lower() in audio_extensions:

        category = audio_path.parent.name
        filename = audio_path.name
        relative_path = str(audio_path.relative_to(root_dir))
        absolute_path = str(audio_path.resolve())
    
        audio_data.append({
            "filename": filename,
            "category": category,
            "relative_path": relative_path,
            "absolute_path": absolute_path,
            "file_size_mb": round(audio_path.stat().st_size / (1024 * 1024), 2),
        })
#     else:
#         audio_suffix_set.add(audio_path)
#         print(f"{audio_path} extension not processed")
    
# print(audio_suffix_set)

audio_df = pd.DataFrame(audio_data)

# test_filenames = {"1-1.wav", "1-2.wav"}
# df_to_run = audio_df[audio_df["filename"].isin(test_filenames)]
# df_to_run = audio_df
df_to_run = audio_df.sort_values("file_size_mb")
print(f"Total audio files to run: {len(df_to_run)}")

jsonl_out = Path("whole_transcriptions_seq.jsonl")

completed = set()
if jsonl_out.exists():
  with jsonl_out.open("r", encoding="utf-8") as f:
    for line in f:
      if line.strip():
        completed.add(json.loads(line)["relative_path"])

start_time = time.perf_counter()
for _, row in tqdm(df_to_run.iterrows(), total=len(df_to_run)):
  rel_path = row["relative_path"]
  if rel_path in completed:
    continue


  res = pipe(
      [row["absolute_path"]],
      batch_size=BATCH_SIZE,
      return_timestamps="word",
      generate_kwargs={
          "task": "transcribe",
          "language": "en",
      },
  )[0]

  entry = {
      "relative_path": rel_path,
      "text": res.get("text", ""),
      "chunks": res.get("chunks", []),
  }
  with jsonl_out.open("a", encoding="utf-8") as f:
    f.write(json.dumps(entry, ensure_ascii=False) + "\n")

  del res, entry
  gc.collect()
  if torch.cuda.is_available():
    torch.cuda.empty_cache()

print(f"Done in {time.perf_counter() - start_time:.2f}s")
