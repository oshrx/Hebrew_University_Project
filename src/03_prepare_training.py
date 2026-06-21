import re
import json
import os
import random

# Map raw WhatsApp display names to normalized labels.
# Replace with your own export's display names.
SENDER_MAP = {
    'Ori': 'Ori',
    'Osher': 'Osher',
    'Friend A': 'FriendA',
    'Friend B': 'FriendB',
}

OMITTED = ['הושמט', 'הושמטה', 'omitted', 'נמחקה', 'נוצרה על ידי', 'צורפת על ידי', 'הוסר על ידי']

TARGET_SENDER = 'Ori'  # the person whose voice the model should learn

def normalize(name):
    name = name.strip()
    if name in SENDER_MAP:
        return SENDER_MAP[name]
    for k, v in SENDER_MAP.items():
        if k in name:
            return v
    return name

def parse(path):
    pattern = r'.*\[(\d{1,2}[./]\d{1,2}[./]\d{4}),\s(\d{1,2}:\d{2}:\d{2}(?:\s?[AP]M)?)\]\s([^:]+):\s(.*)$'
    data = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            m = re.match(pattern, line)
            if m:
                _, _, sender, msg = m.groups()
                if not any(o in msg for o in OMITTED):
                    data.append({'sender': normalize(sender), 'message': msg.strip()})
            elif data:
                data[-1]['message'] += ' ' + line
    return data

raw_dir = os.path.join('01_Data', 'raw')
out_path = os.path.join('01_Data', 'processed', 'training_data.json')

pairs = []
for fname in sorted(os.listdir(raw_dir)):
    if not fname.endswith('.txt'):
        continue
    msgs = parse(os.path.join(raw_dir, fname))
    print(f"  {fname}: {len(msgs)} messages")

    # Build pairs within each file separately — no cross-file mixing
    for i, msg in enumerate(msgs):
        if msg['sender'] != TARGET_SENDER:
            continue
        context_msgs = msgs[max(0, i - 3):i]
        if not context_msgs:
            continue
        context = '\n'.join(f"{m['sender']}: {m['message']}" for m in context_msgs)
        response = msg['message'].strip()
        if len(response) < 3:
            continue
        pairs.append({
            "instruction": context,
            "input": "",
            "output": response
        })

print(f"\nTotal: {len(pairs)} pairs")

random.shuffle(pairs)

with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(pairs, f, ensure_ascii=False, indent=2)

print(f"Created {len(pairs)} training pairs → {out_path}")
ex = pairs[0]
print("\nExample:")
print("INPUT:\n", ex['instruction'])
print("OUTPUT:", ex['output'])
