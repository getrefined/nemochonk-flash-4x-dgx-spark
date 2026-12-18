#!/usr/bin/env python3
"""Capture teacher-forced log-probabilities for a fixed prompt set.

    python3 logprob_capture.py <base url> <api key file> <out.json> [model name]

For every prompt in PROMPTS it asks /v1/completions for one token with
prompt_logprobs=20: the engine scores the prompt it was given, position by
position, and returns the top 20 candidates plus the actual next token. No
sampling is involved, so two engines (or two settings of one engine) can be
compared on exactly the same inputs with tools/logprob_compare.py.
"""
import json
import sys
import urllib.request

PROMPTS = {
    "prose": "The tide rises and falls twice a day because the Moon pulls on the oceans. The side of the Earth "
             "nearest the Moon feels a slightly stronger pull than the centre, and the far side a slightly weaker "
             "one, so the water bulges on both sides. As the Earth turns, a harbour passes through both bulges, "
             "which is why most coasts see two high tides and two low tides each day. When the Sun and Moon line "
             "up, at new and full moon, their pulls add and the range is largest: these are spring tides. At the "
             "quarter moons the Sun works against the Moon and the range is smallest: neap tides. Around Jersey "
             "the shape of the bay funnels the water, and the range can exceed eleven metres.",
    "code": "def merge_sorted(a, b):\n    \"\"\"Merge two sorted lists into one sorted list.\"\"\"\n    out = []\n"
            "    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n"
            "            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n"
            "    out.extend(b[j:])\n    return out\n\n\ndef merge_sort(xs):\n    if len(xs) <= 1:\n        return xs\n"
            "    mid = len(xs) // 2\n    return merge_sorted(merge_sort(xs[:mid]), merge_sort(xs[mid:]))\n",
    "json": "{\"tool\": \"get_weather\", \"arguments\": {\"city\": \"St Helier\", \"unit\": \"c\"}}\n"
            "{\"tool\": \"search_flights\", \"arguments\": {\"from\": \"JER\", \"to\": \"LGW\", \"date\": \"2027-01-14\", "
            "\"passengers\": 2, \"cabin\": \"economy\"}}\n"
            "{\"tool\": \"create_invoice\", \"arguments\": {\"customer_id\": 48213, \"lines\": [{\"sku\": \"A-100\", "
            "\"qty\": 3, \"unit_price\": 19.5}, {\"sku\": \"B-220\", \"qty\": 1, \"unit_price\": 240.0}], "
            "\"currency\": \"GBP\", \"due_days\": 30}}\n",
    "maths": "Question: A train leaves at 09:40 and travels 156 km at 78 km/h, waits 25 minutes, then travels a "
             "further 90 km at 60 km/h. When does it arrive?\nAnswer: The first leg takes 156 / 78 = 2 hours, so it "
             "reaches the stop at 11:40. It leaves at 12:05. The second leg takes 90 / 60 = 1.5 hours, so it arrives "
             "at 13:35.\nQuestion: What is 17 * 23 + 19 * 21?\nAnswer: 17 * 23 = 391 and 19 * 21 = 399, so the sum "
             "is 790.\n",
    "french": "Les marees montent et descendent deux fois par jour parce que la Lune attire les oceans. Quand le "
              "Soleil et la Lune sont alignes, a la nouvelle lune et a la pleine lune, leurs effets s'ajoutent et "
              "l'amplitude est maximale : ce sont les vives-eaux. Aux quartiers de lune, le Soleil contrarie la "
              "Lune et l'amplitude est minimale : ce sont les mortes-eaux.",
    "dialogue": "User: My build fails with 'undefined reference to pthread_create'. What should I check?\n"
                "Assistant: That is a link error, not a compile error. The compiler found the declaration but the "
                "linker did not find the library. Add -pthread to both the compile and the link command, and make "
                "sure it comes after the object files if you pass -lpthread by hand.\nUser: I use CMake.\n"
                "Assistant: Then add find_package(Threads REQUIRED) and link your target with "
                "target_link_libraries(app PRIVATE Threads::Threads).\n",
}


def main() -> None:
    url, key_file, out = sys.argv[1:4]
    model = sys.argv[4] if len(sys.argv) > 4 else "mistral-5-flash"
    key = open(key_file).read().strip().split("=", 1)[-1]
    result = {}
    for name, prompt in PROMPTS.items():
        body = {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 20}
        request = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(),
                                         {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as response:
            positions = json.load(response)["choices"][0]["prompt_logprobs"]
        result[name] = [None if p is None else
                        {tok: [round(v["logprob"], 5), v["rank"]] for tok, v in p.items()} for p in positions]
        print(f"{name}: {len(positions)} positions", flush=True)
    json.dump(result, open(out, "w"))


if __name__ == "__main__":
    main()
