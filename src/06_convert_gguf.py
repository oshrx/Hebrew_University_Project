import os
import sys
import subprocess
import urllib.request

MERGED_PATH = os.path.join("brain", "merged")
GGUF_PATH   = os.path.join("brain", "model.gguf")
MODELFILE   = os.path.join("brain", "Modelfile")

print("1. Downloading llama.cpp conversion script...")
convert_script = os.path.join("brain", "convert_hf_to_gguf.py")
url = "https://raw.githubusercontent.com/ggerganov/llama.cpp/master/convert_hf_to_gguf.py"
urllib.request.urlretrieve(url, convert_script)

# Compatibility patch: some older versions of the `gguf` package don't
# define the newer arch enums the upstream script expects.
with open(convert_script, "r", encoding="utf-8") as f:
    content = f.read()
patches = [
    ("gguf.MODEL_ARCH.GEMMA4",   "gguf.MODEL_ARCH.GEMMA3"),
    ("gguf.MODEL_ARCH.MISTRAL4", "gguf.MODEL_ARCH.MISTRAL3"),
    ("gguf.MODEL_ARCH.LLAMA4",   "gguf.MODEL_ARCH.LLAMA"),
    ("gguf.MODEL_ARCH.QWEN4",    "gguf.MODEL_ARCH.QWEN2"),
]
for old, new in patches:
    content = content.replace(old, new)
with open(convert_script, "w", encoding="utf-8") as f:
    f.write(content)
print("Downloaded and patched!")

print("2. Converting to GGUF (q8_0)...")
result = subprocess.run([
    sys.executable, convert_script,
    MERGED_PATH,
    "--outfile", GGUF_PATH,
    "--outtype", "q8_0",
])

if result.returncode != 0:
    print("Error!")
    sys.exit(1)

print("3. Creating Modelfile...")
with open(MODELFILE, "w", encoding="utf-8") as f:
    f.write(f'FROM {os.path.abspath(GGUF_PATH)}\n')
    f.write('PARAMETER temperature 0.8\n')
    f.write('PARAMETER stop "<|eot_id|>"\n')

print(f"""
Done! Run:
  ollama create my-model -f {os.path.abspath(MODELFILE)}
""")
