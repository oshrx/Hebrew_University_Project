import re
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
import os
import requests

BATCH_SIZE = 100
MAX_CHARS = 600
WINDOW = 2          # 2 before + message + 2 after = 5 total
RAW_DIR = os.path.join('01_Data', 'raw')
INDEX_DIR = os.path.join('brain', 'index')
PROCESSED_LOG = os.path.join('brain', 'processed_files.txt')
OMITTED = ['הושמט', 'הושמטה', 'omitted', 'נמחקה', 'נוצרה על ידי', 'צורפת על ידי', 'הוסר על ידי']

# Map raw WhatsApp display names to normalized labels.
# Replace with your own export's display names.
SENDER_MAP = {
    'Ori': 'Ori',
    'Osher': 'Osher',
    'Friend A': 'FriendA',
    'Friend B': 'FriendB',
}

def normalize_sender(name):
    name = name.strip()
    if name in SENDER_MAP:
        return SENDER_MAP[name]
    for key, val in SENDER_MAP.items():
        if key in name:
            return val
    return name

def parse_whatsapp(file_path):
    pattern = r'.*\[(\d{1,2}[./]\d{1,2}[./]\d{4}),\s(\d{1,2}:\d{2}:\d{2}(?:\s?[AP]M)?)\]\s([^:]+):\s(.*)$'
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            match = re.match(pattern, line)
            if match:
                date, time, sender, message = match.groups()
                data.append({'date': date, 'time': time,
                              'sender': normalize_sender(sender),
                              'message': message.strip()})
            elif data:
                data[-1]['message'] += " " + line
    return pd.DataFrame(data)

def check_ollama():
    try:
        requests.get("http://localhost:11434/api/tags", timeout=5).raise_for_status()
        print("Ollama connected.")
    except Exception as e:
        print(f"Error: could not connect to Ollama — {e}")
        raise SystemExit(1)

def load_processed():
    if not os.path.exists(PROCESSED_LOG):
        return set()
    with open(PROCESSED_LOG, 'r', encoding='utf-8') as f:
        return set(line.strip() for line in f if line.strip())

def save_processed(files):
    os.makedirs(os.path.dirname(PROCESSED_LOG), exist_ok=True)
    with open(PROCESSED_LOG, 'w', encoding='utf-8') as f:
        f.write('\n'.join(sorted(files)))

def build_context_documents(fname):
    path = os.path.join(RAW_DIR, fname)
    df = parse_whatsapp(path)
    df = df[~df['message'].str.contains('|'.join(OMITTED), na=False)].reset_index(drop=True)

    docs = []
    rows = df.to_dict('records')
    for i, row in enumerate(rows):
        # Build window: up to WINDOW messages before and after
        start = max(0, i - WINDOW)
        end = min(len(rows), i + WINDOW + 1)
        window_msgs = rows[start:end]

        text = "\n".join(
            f"{m['sender']}: {m['message']}" for m in window_msgs
        )[:MAX_CHARS]

        docs.append(Document(
            page_content=text,
            metadata={"date": row['date'], "time": row['time'],
                      "sender": row['sender'], "source": fname}
        ))
    return docs

def rebuild_vector_db():
    check_ollama()

    all_files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith('.txt'))
    print(f"Building from {len(all_files)} files: {all_files}")

    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    print("Checking model connection...")
    embeddings.embed_query("test")
    print("Model OK. Starting...")

    vector_db = None
    for fname in all_files:
        print(f"\nProcessing: {fname}...")
        docs = build_context_documents(fname)
        print(f"  {len(docs)} context windows")

        for i in range(0, len(docs), BATCH_SIZE):
            batch = docs[i:i + BATCH_SIZE]
            if vector_db is None:
                vector_db = FAISS.from_documents(batch, embeddings)
            else:
                vector_db.add_documents(batch)
            print(f"  ... {min(i + BATCH_SIZE, len(docs))}/{len(docs)}")

    os.makedirs(INDEX_DIR, exist_ok=True)
    vector_db.save_local(INDEX_DIR)
    save_processed(set(all_files))
    print(f"\n--- Done! Index saved to: {INDEX_DIR} ---")

if __name__ == "__main__":
    rebuild_vector_db()
