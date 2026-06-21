import os
import sys
import torch
import subprocess
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL   = "meta-llama/Meta-Llama-3.1-8B-Instruct"
LORA_PATH    = os.path.join("brain", "lora")
MERGED_PATH  = os.path.join("brain", "merged")
GGUF_PATH    = os.path.join("brain", "model.gguf")
MODELFILE    = os.path.join("brain", "Modelfile")

# HF_TOKEN must be set as an environment variable, never hardcoded here.
HF_TOKEN = os.environ.get("HF_TOKEN", "")
if HF_TOKEN:
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
    os.environ["HF_TOKEN"] = HF_TOKEN

print("1. Loading base model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="cpu",   # merge on CPU to avoid blowing VRAM
)

print("2. Loading LoRA adapters...")
model = PeftModel.from_pretrained(model, LORA_PATH)

print("3. Merging LoRA into base model...")
model = model.merge_and_unload()

print(f"4. Saving merged model to: {MERGED_PATH}")
os.makedirs(MERGED_PATH, exist_ok=True)
model.save_pretrained(MERGED_PATH, safe_serialization=True)
tokenizer.save_pretrained(MERGED_PATH)
print("Saved!")

print("5. Downloading llama.cpp conversion script...")
convert_script = os.path.join("brain", "convert_hf_to_gguf.py")
if not os.path.exists(convert_script):
    import urllib.request
    url = "https://raw.githubusercontent.com/ggerganov/llama.cpp/master/convert_hf_to_gguf.py"
    urllib.request.urlretrieve(url, convert_script)
    print("Downloaded!")

print("6. Converting to GGUF (q8_0)...")
result = subprocess.run([
    sys.executable, convert_script,
    MERGED_PATH,
    "--outfile", GGUF_PATH,
    "--outtype", "q8_0",
], capture_output=False)

if result.returncode != 0:
    print("Error converting to GGUF!")
    sys.exit(1)

print("7. Creating Modelfile...")
with open(MODELFILE, "w", encoding="utf-8") as f:
    f.write(f'FROM {os.path.abspath(GGUF_PATH)}\n')
    f.write('PARAMETER temperature 0.8\n')
    f.write('PARAMETER stop "<|eot_id|>"\n')

print(f"""
Done! Now run:
  ollama create my-model -f {os.path.abspath(MODELFILE)}

Then update app.py:
  ChatOllama(model="my-model", ...)
""")
