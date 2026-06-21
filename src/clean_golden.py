import json
import sys

INPUT  = sys.argv[1] if len(sys.argv) > 1 else "01_Data/processed/training_data.json"
OUTPUT = INPUT

with open(INPUT, encoding="utf-8") as f:
    pairs = json.load(f)

def is_bad(p):
    instruction = p["instruction"].strip()
    output = p["output"].strip()

    # media placeholders
    if "הושמט" in output:
        return True

    # instruction is a single letter or number or phone number
    last_line = instruction.split("\n")[-1]
    content_after_colon = last_line.split(":")[-1].strip() if ":" in last_line else last_line
    if len(content_after_colon) <= 2:
        return True

    # output is 1-2 words AND short (likely a cut sentence fragment)
    words = output.split()
    if len(words) <= 2 and len(output) <= 10:
        return True

    # output starts with a continuation conjunction and is short
    if output.startswith("ו") and len(words) <= 4:
        return True

    return False

before = len(pairs)
cleaned = [p for p in pairs if not is_bad(p)]
after = len(cleaned)

# deduplicate by output
seen_outputs = set()
deduped = []
for p in cleaned:
    key = p["output"].strip()
    if key not in seen_outputs:
        seen_outputs.add(key)
        deduped.append(p)

final = len(deduped)

with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(deduped, f, ensure_ascii=False, indent=2)

print(f"before: {before} | after dedup-filter: {after} | after dedup: {final}")
