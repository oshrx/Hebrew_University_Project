import json
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig
import os

# HF_TOKEN must be set as an environment variable, never hardcoded here.
HF_TOKEN = os.environ.get("HF_TOKEN", "")
if HF_TOKEN:
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
    os.environ["HF_TOKEN"] = HF_TOKEN

BASE_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
DATA_PATH  = os.path.join("01_Data", "processed", "training_data.json")
OUTPUT_DIR = os.path.join("brain", "lora")
PROMPT_PATH = os.path.join("01_Data", "prompt_assets", "system_prompt.txt")

with open(PROMPT_PATH, encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read().strip()

def build_prompt(instruction, output):
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n"
        f"{SYSTEM_PROMPT}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n"
        f"{instruction}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n"
        f"{output}<|eot_id|>"
    )

print("Loading data...")
with open(DATA_PATH, encoding="utf-8") as f:
    raw = json.load(f)

# Sample a fixed-size subset for a manageable training time on consumer GPUs.
import random
SEED = 42  # change per run
SAMPLE_SIZE = 1500
random.seed(SEED)
if len(raw) > SAMPLE_SIZE:
    raw = random.sample(raw, SAMPLE_SIZE)

texts = [build_prompt(r["instruction"], r["output"]) for r in raw]
dataset = Dataset.from_dict({"text": texts})
split = dataset.train_test_split(test_size=0.02, seed=42)
print(f"Train: {len(split['train'])}  Val: {len(split['test'])}")

print("Loading model...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
model.config.use_cache = False

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    warmup_steps=50,
    lr_scheduler_type="cosine",
    logging_steps=50,
    save_steps=9999,
    eval_strategy="no",
    bf16=True,
    max_length=256,
    dataset_text_field="text",
    report_to="none",
    save_total_limit=1,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=split["train"],
    eval_dataset=split["test"],
    processing_class=tokenizer,
)

print("Starting training...")
trainer.train()

print("Saving LoRA adapters...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Saved to: {OUTPUT_DIR}")
print("Done! Now run 05_export_gguf.py")
