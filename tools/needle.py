#!/usr/bin/env python3
"""Long-context retrieval check: five facts hidden at fixed depths in a long prompt.

    python3 needle.py <base url> <api key file> <target prompt tokens> [model]

Builds a deterministic haystack of numbered stock records, hides five access phrases at 10%,
30%, 50%, 70% and 90% depth, and asks for all five. One long prefill therefore tests five
positions. Prints the real prompt length, the time to the first token (the prefill time), the
decode speed, and how many of the five phrases came back exactly.

The haystack is sized by a small calibration request, so the target is met to within about 1%.
"""

import json
import random
import sys
import time
import urllib.request

CITIES = ["Lyon", "Porto", "Gdansk", "Bergen", "Split", "Turku", "Cork", "Graz", "Ghent", "Brno"]
ITEMS = ["copper wire", "glass jars", "wool blankets", "steel bolts", "oak planks",
         "paper reels", "clay tiles", "rubber seals", "linen sheets", "brass hinges"]
ARCHIVES = ["Halvorsen", "Quillfeather", "Ostrander", "Venndale", "Marrowby"]
WORDS = ["copper", "lantern", "meadow", "quartz", "harbour", "violet", "ember", "thistle",
         "falcon", "granite", "willow", "saffron"]
DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]
QUESTION = ("\n\nUsing only the records above, give the access phrase for each of these archives: "
            + ", ".join(ARCHIVES)
            + ". Reply with one line per archive in the form `Archive: phrase` and nothing else.")


def record(rng: random.Random, number: int) -> str:
    return (f"Record {number:07d}: the warehouse in {rng.choice(CITIES)} holds "
            f"{rng.randint(10, 9999)} crates of {rng.choice(ITEMS)}, last counted on day "
            f"{rng.randint(1, 365)}.")


def build(records: int) -> tuple[str, dict[str, str]]:
    rng = random.Random(20261218)
    phrases = {name: f"{rng.choice(WORDS)}-{rng.choice(WORDS)}-{rng.randint(1000, 9999)}"
               for name in ARCHIVES}
    places = {int(records * depth): name for depth, name in zip(DEPTHS, ARCHIVES)}
    lines = []
    for number in range(records):
        if number in places:
            name = places[number]
            lines.append(f"Record {number:07d}: the access phrase for the {name} archive is "
                         f"{phrases[name]}.")
        else:
            lines.append(record(rng, number))
    return "\n".join(lines) + QUESTION, phrases


def ask(url: str, key: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = dict(model=model, messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=0, stream=True,
                stream_options={"include_usage": True})
    request = urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(),
        {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    start = time.time()
    first = last = None
    usage, text = {}, ""
    for line in urllib.request.urlopen(request, timeout=7200):
        if not line.startswith(b"data: ") or b"[DONE]" in line:
            continue
        chunk = json.loads(line[6:])
        usage = chunk.get("usage") or usage
        if chunk.get("choices"):
            delta = chunk["choices"][0]["delta"]
            if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                last = time.time()
                first = first or last
            text += delta.get("content") or ""
    return dict(usage=usage, text=text, first=(first or time.time()) - start,
                decode=(last - first) if first and last else 0.0)


def main() -> None:
    url, key_file, target = sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3])
    model = sys.argv[4] if len(sys.argv) > 4 else "mistral-5-flash"
    key = open(key_file).read().strip().split("=", 1)[-1]
    sample = 400
    probe = ask(url, key, model, build(sample)[0], 1)["usage"]["prompt_tokens"]
    overhead = ask(url, key, model, QUESTION, 1)["usage"]["prompt_tokens"]
    per_record = (probe - overhead) / sample
    records = int((target - overhead) / per_record)
    prompt, phrases = build(records)
    result = ask(url, key, model, prompt, 600)
    usage, text = result["usage"], result["text"]
    found = [name for name in ARCHIVES if phrases[name] in text]
    tokens = usage.get("completion_tokens", 0)
    speed = (tokens - 1) / result["decode"] if result["decode"] > 0 else 0.0
    print(json.dumps(dict(
        target=target, prompt_tokens=usage.get("prompt_tokens"), records=records,
        first_token_s=round(result["first"], 1),
        prefill_tok_s=round(usage.get("prompt_tokens", 0) / result["first"]),
        completion_tokens=tokens, decode_tok_s=round(speed, 1),
        found=len(found), missed=[n for n in ARCHIVES if n not in found])))
    if len(found) < len(ARCHIVES):
        print("answer was:\n" + text, file=sys.stderr)


if __name__ == "__main__":
    main()
