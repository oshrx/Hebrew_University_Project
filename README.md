# Ori-GPT — Memorial RAG + Fine-Tuned LLM Chatbot

A personal project that combines **Retrieval-Augmented Generation (RAG)** and **LoRA fine-tuning** to recreate the conversational voice of a real person from their WhatsApp message history.

> Built in memory of a close friend. The data, model weights, and persona prompt used in the original project are private and intentionally excluded from this repository — what's published here is the pipeline and application code.

---

## קצת מאחורי הקלעים

בניתי את זה כפרויקט גמר שלי באוניברסיטה העברית, אבל הבחירה בנושא הייתה אישית מאוד. היה לי חבר קרוב שנפל בקרב, והיו לנו שנים של שיחות בוואטסאפ. ניסיתי לקחת את כל ההיסטוריה הזו ולבנות איתה משהו - לא בשביל "להחזיר אותו לחיים" באיזה אופן מלאכותי, אלא יותר כדי לראות אם אפשר לתפוס את הסגנון שלו, ההומור, איך הוא היה מדבר.

מבחינה טכנית זה שילוב של RAG (שליפת זיכרונות רלוונטיים מהשיחות האמיתיות) עם פיין-טיונינג של מודל שפה (LoRA על Llama 3.1). הקוד כאן עובד על כל אקספורט וואטסאפ, לא רק על המקרה הספציפי שלי - אם יש לכם מישהו שאתם רוצים לדמות, אפשר להשתמש בזה כבסיס.

חשוב לי להגיד: זה לא היה מושלם. המודל לא תמיד נשמע "נכון", ובגלל המגבלות של חומרה צרכנית (RTX 2060) היו לא מעט קומפרומיסים בדרך. את כל מה שלא עבד ולמה, כתבתי בטבלה למטה.

---

## Architecture

```
User message
     │
     ▼
FAISS retriever ──► top-k relevant message windows from vector DB
     │
     ▼
System prompt (persona) + retrieved context + user message
     │
     ▼
Fine-tuned LLM (Llama 3.1 8B + LoRA, served via Ollama)
     │
     ▼
Response in the target person's voice
```

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `src/01_parser.py` | Parses raw WhatsApp `.txt` exports into a clean DataFrame/CSV |
| 2 | `src/02_database.py` | Builds a FAISS vector index from sliding-window message context, embedded via Ollama (`mxbai-embed-large`) |
| 3 | `src/03_prepare_training.py` | Generates `(context → reply)` instruction pairs for the target person |
| 4 | `src/clean_golden.py` | Filters out fragments/media placeholders and de-duplicates a curated training set |
| 5 | `src/04_finetune.py` | LoRA fine-tuning (4-bit, `trl` + `peft`) of `Meta-Llama-3.1-8B-Instruct` |
| 6 | `src/05_export_gguf.py` / `src/06_convert_gguf.py` | Merges LoRA into the base model and exports to GGUF for Ollama |
| 7 | `app.py` | Flask web chat UI — retrieves context, builds the prompt, calls the fine-tuned model |
| 8 | `main.py` | CLI alternative to the web UI, with RTL support for Hebrew terminal output |

## Tech stack

| Component | Tool |
|---|---|
| Base LLM | Ollama + `llama3.1:8b` |
| Fine-tuning | LoRA (4-bit) via `trl` + `peft` |
| Embeddings | `mxbai-embed-large` via Ollama |
| Vector DB | FAISS (CPU) |
| Web | Flask |
| Data processing | `pandas` + regex |

## Setup

```bash
pip install -r requirements.txt

# 1. Drop your own WhatsApp .txt exports into 01_Data/raw/
# 2. Build the vector index
python src/02_database.py

# 3. Generate training data
python src/03_prepare_training.py
python src/clean_golden.py

# 4. Fine-tune (requires HF_TOKEN env var + a CUDA GPU)
export HF_TOKEN=your_huggingface_token
python src/04_finetune.py

# 5. Export to Ollama
python src/05_export_gguf.py
ollama create my-model -f brain/Modelfile

# 6. Run the app
python app.py
```

See `01_Data/README.md` and `01_Data/prompt_assets/system_prompt.example.txt` for the expected data and persona-prompt format.

## What didn't work / lessons learned

| Issue | Resolution |
|---|---|
| `unsloth` needs `torchao>=0.13` → `torch>=2.11` (doesn't exist) | Used `trl` + `peft` directly instead |
| `eval_strategy` during training caused an 8x slowdown after 500 steps | Disabled in-training evaluation entirely |
| `convert_hf_to_gguf.py` errors on newer arch enums (e.g. `GEMMA4`) | Patched enum names back to the older equivalents |
| 8B model + LoRA on a single consumer GPU (RTX 2060 8GB) wasn't strong enough to hold a consistent persona over free-form chat | Documented as a limitation — a larger base model or more training data would likely be needed |

## Note on privacy

This repo ships **only code**. It does not include:
- Raw WhatsApp exports or any derived training data
- The FAISS index or fine-tuned model weights (also too large for Git)
- The actual persona/system prompt used for the real person being modeled

If you want to build something similar, supply your own conversation export and write your own persona prompt — `01_Data/prompt_assets/system_prompt.example.txt` shows the expected format.
