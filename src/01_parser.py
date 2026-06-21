import re
import pandas as pd
import os

# Map raw WhatsApp display names to normalized labels.
# Replace with your own export's display names.
SENDER_MAP = {
    'Ori': 'Ori',
    'Osher': 'Osher',
    'Friend A': 'FriendA',
    'Friend B': 'FriendB',
}

def normalize_sender(name):
    for key, val in SENDER_MAP.items():
        if key in name:
            return val
    return name.strip()

def parse_whatsapp(file_path):
    pattern = r'.*\[(\d{1,2}[./]\d{1,2}[./]\d{4}),\s(\d{2}:\d{2}:\d{2})\]\s([^:]+):\s(.*)$'
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                match = re.match(pattern, line)
                if match:
                    date, time, sender, message = match.groups()
                    data.append({
                        'date': date,
                        'time': time,
                        'sender': normalize_sender(sender),
                        'message': message.strip()
                    })
                elif data:
                    data[-1]['message'] += " " + line
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
    return pd.DataFrame(data)

raw_dir     = os.path.join('01_Data', 'raw')
output_dir  = os.path.join('01_Data', 'processed')
output_file = os.path.join(output_dir, 'chat_cleaned.csv')

omitted_keywords = ['הושמט', 'הושמטה', 'omitted', 'נמחקה', 'נוצרה על ידי', 'צורפת על ידי', 'הוסר על ידי']

txt_files = [f for f in os.listdir(raw_dir) if f.endswith('.txt')]
if not txt_files:
    print(f"No .txt files found in {raw_dir}")
    exit()

print(f"Found {len(txt_files)} files: {txt_files}")

all_dfs = []
for fname in txt_files:
    path = os.path.join(raw_dir, fname)
    print(f"  Processing: {fname}...")
    df = parse_whatsapp(path)
    if df is not None and not df.empty:
        df['source'] = fname
        all_dfs.append(df)
        print(f"    Extracted {len(df)} messages")

if not all_dfs:
    print("Error: no data extracted from any file")
    exit()

combined = pd.concat(all_dfs, ignore_index=True)
combined = combined[~combined['message'].str.contains('|'.join(omitted_keywords), na=False)]
combined = combined.sort_values(['date', 'time']).reset_index(drop=True)

os.makedirs(output_dir, exist_ok=True)
combined.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"\nSaved {len(combined)} messages to: {output_file}")
print(combined['sender'].value_counts().to_string())
