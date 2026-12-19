#!/usr/bin/env python3
"""Build tools/gate/prompts.jsonl, the prompt set for capture.py. Deterministic.

    python3 make_prompts.py [out.jsonl]

All text here was written for this repo; nothing is taken from a published benchmark.
Changing this file changes the prompt set, which invalidates existing reference captures
(capture.py records the file's hash and compare.py refuses to mix sets).
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []


def add(category: str, user: str, system: str | None = None, tools: list | None = None) -> None:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    row = {"id": f"{category}-{sum(r['category'] == category for r in OUT) + 1:03d}", "category": category,
           "messages": messages}
    if tools:
        row["tools"] = tools
    OUT.append(row)


# ---- coding: 80 ---------------------------------------------------------------------------
LANGS = ["Python", "JavaScript", "TypeScript", "Go", "Rust", "C", "C++", "Java", "C#", "Ruby", "Kotlin",
         "Swift", "Haskell", "Lua", "PHP"]
CODE_TASKS = [
    "returns the n-th Fibonacci number using an iterative loop",
    "checks whether a string is a palindrome, ignoring case and non-letter characters",
    "counts how many times each word appears in a text and returns the three most common words",
    "merges two sorted arrays of integers into one sorted array",
    "parses a line of comma-separated values where fields may be quoted with double quotes",
    "converts a Roman numeral such as MCMXCIV to an integer",
    "rotates a square matrix of integers by 90 degrees clockwise in place",
    "returns all prime numbers below a given limit using the sieve of Eratosthenes",
    "implements binary search over a sorted array and returns the index or -1",
    "removes duplicate values from a list while keeping the first occurrence of each",
    "validates that a string of brackets ()[]{} is balanced",
    "formats a number of seconds as H:MM:SS",
    "computes the Levenshtein edit distance between two strings",
    "flattens a nested list of integers of arbitrary depth",
    "implements a fixed-capacity least-recently-used cache with get and put",
    "reads a text file line by line and prints the longest line and its line number",
    "converts a temperature table from Celsius to Fahrenheit and prints it with two decimals",
    "groups a list of words into anagram groups",
    "returns the greatest common divisor and least common multiple of two integers",
    "implements a stack-based evaluator for expressions in reverse Polish notation",
    "finds the length of the longest substring without repeating characters",
    "transposes a rectangular matrix",
    "implements run-length encoding and decoding of a string",
    "counts the set bits in a 32-bit unsigned integer",
    "checks whether two rectangles given by their corners overlap",
    "shuffles an array in place with the Fisher-Yates algorithm using a seeded random generator",
    "returns the k largest elements of an array using a heap",
    "computes a running average over a sliding window of size k",
    "splits a URL query string into a map of keys to lists of values",
    "performs a breadth-first search on a grid and returns the shortest path length between two cells",
]
for i, task in enumerate(CODE_TASKS):
    for j in range(2):
        lang = LANGS[(i * 2 + j * 7) % len(LANGS)]
        add("code", f"Write a {lang} function that {task}. Include a short comment explaining the approach.")

SNIPPETS = [
    ("Python", "def average(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total / len(xs) - 1\n",
     "This function should return the mean of a list but gives wrong answers. Find and fix the bug."),
    ("JavaScript", "function sumTo(n) {\n  let s = 0;\n  for (let i = 0; i < n; i++) s += i;\n  return s;\n}\n",
     "sumTo(3) should return 6 (1 + 2 + 3) but returns 3. Explain why and fix it."),
    ("C", "char *copy(const char *s) {\n    char *out = malloc(strlen(s));\n    strcpy(out, s);\n    return out;\n}\n",
     "This C function has a memory bug. What is it, and what is the corrected code?"),
    ("Python", "items = []\ndef add(x, bucket=items):\n    bucket.append(x)\n    return bucket\n",
     "Explain what this code does if add is called twice, and whether that is likely intended."),
    ("Go", "for i := 0; i < 3; i++ {\n    go func() {\n        fmt.Println(i)\n    }()\n}\n",
     "In older Go versions this printed 3 3 3. Explain why, and how Go 1.22 changed the behaviour."),
    ("SQL", "SELECT customer_id, COUNT(*)\nFROM orders\nWHERE COUNT(*) > 5\nGROUP BY customer_id;\n",
     "This query fails. Explain the error and rewrite it correctly."),
    ("Rust", "fn longest(a: &str, b: &str) -> &str {\n    if a.len() > b.len() { a } else { b }\n}\n",
     "Why does this not compile, and how do lifetimes fix it?"),
    ("Java", "String a = \"hi\";\nString b = new String(\"hi\");\nSystem.out.println(a == b);\n",
     "What does this print and why? What should be used to compare strings?"),
    ("Bash", "for f in $(ls *.txt); do\n  wc -l $f\ndone\n",
     "This script breaks on file names with spaces. Explain why and give a robust version."),
    ("Python", "def is_even(n):\n    if n % 2 == 0:\n        return True\n    else:\n        return False\n",
     "Simplify this function and explain why the simpler version is equivalent."),
]
for lang, code, ask in SNIPPETS:
    add("code", f"{ask}\n\n```{lang.lower()}\n{code}```")

REVIEWS = [
    "Explain the difference between a process and a thread, with one example of when to use each.",
    "What is the difference between `git merge` and `git rebase`? When would you avoid rebasing?",
    "Explain what a race condition is and show a minimal Python example that has one and a fixed version.",
    "Describe how a hash map handles collisions. Compare chaining with open addressing.",
    "Write a SQL query that returns, for each department, the employee with the highest salary, given "
    "tables employees(id, name, salary, department_id) and departments(id, name).",
    "Write a Dockerfile for a small Python web application that installs dependencies from "
    "requirements.txt and runs app.py as a non-root user.",
    "Explain Big-O notation and give the time complexity of quicksort in the best, average and worst case.",
    "Write a regular expression that matches dates in the form YYYY-MM-DD and explain each part.",
    "Write a Makefile with targets build, test and clean for a C project with sources in src/.",
    "Explain what dependency injection is, with a short example in TypeScript.",
]
for text in REVIEWS:
    add("code", text)

# ---- tools: 50 ------------------------------------------------------------------------------


def tool(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


S = lambda d: {"type": "string", "description": d}  # noqa: E731
I = lambda d: {"type": "integer", "description": d}  # noqa: E731
SCHEMAS = {
    "weather": [tool("get_weather", "Current weather for a city.", {"city": S("City name."),
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Unit."}}, ["city"])],
    "calendar": [tool("create_event", "Create a calendar event.", {"title": S("Title."), "date": S("YYYY-MM-DD."),
                      "start": S("HH:MM, 24-hour."), "minutes": I("Duration in minutes.")}, ["title", "date", "start"]),
                 tool("list_events", "List events on a date.", {"date": S("YYYY-MM-DD.")}, ["date"])],
    "files": [tool("read_file", "Read a text file.", {"path": S("Relative path.")}, ["path"]),
              tool("search_files", "Search file contents for a string.", {"pattern": S("Text to find."),
                   "directory": S("Directory to search.")}, ["pattern"])],
    "shop": [tool("search_products", "Search the product catalogue.", {"query": S("Search words."),
                  "max_price": {"type": "number", "description": "Highest price."}}, ["query"]),
             tool("track_order", "Track an order.", {"order_id": S("Order id.")}, ["order_id"])],
    "maths": [tool("calculate", "Evaluate an arithmetic expression exactly.", {"expression": S("Expression.")},
                   ["expression"]),
              tool("convert_units", "Convert a value between units.", {"value": {"type": "number", "description":
                   "Value."}, "from_unit": S("Unit to convert from."), "to_unit": S("Unit to convert to.")},
                   ["value", "from_unit", "to_unit"])],
    "home": [tool("set_thermostat", "Set a room's target temperature.", {"room": S("Room."),
                  "celsius": {"type": "number", "description": "Target in Celsius."}}, ["room", "celsius"]),
             tool("set_light", "Switch a light.", {"room": S("Room."), "on": {"type": "boolean", "description":
                  "On or off."}}, ["room", "on"])],
    "tickets": [tool("create_ticket", "Open an issue ticket.", {"title": S("Short title."), "priority": {
                     "type": "string", "enum": ["low", "medium", "high"], "description": "Priority."}},
                     ["title", "priority"]),
                tool("get_ticket", "Fetch a ticket by key.", {"key": S("Ticket key such as OPS-12.")}, ["key"])],
}
TOOL_REQUESTS = {
    "weather": ["What's the weather like in Bergen right now?", "Is it raining in Gdansk? Give me Fahrenheit.",
                "Compare the current temperature in Lyon and in Split.", "Should I take a coat in Brno today?",
                "Tell me a fun fact about clouds.", "How is the weather in Turku, in celsius?",
                "What does a barometer measure?"],
    "calendar": ["Put 'dentist' in my calendar on 2027-03-04 at 09:30 for 45 minutes.",
                 "What do I have on 2027-02-11?", "Schedule a team retro on 2027-01-29 at 15:00.",
                 "How many minutes are there in three and a half hours?",
                 "Add a one-hour lunch with Priya on 2027-04-02 at 12:30.",
                 "Am I free on 2027-05-19?", "What is a good way to keep meetings short?"],
    "files": ["Show me what is in docs/setup.md.", "Find every file under src that mentions TODO.",
              "Open config/settings.toml please.", "Where in tests/ do we use 'mock_server'?",
              "What is the difference between a relative and an absolute path?",
              "Read README.txt and tell me what the project does.", "Search lib for the string 'deprecated'."],
    "shop": ["Find me a kettle under 40.", "Where is my order K-5521?", "Search for running socks.",
             "Track order A-0192, it's late.", "What should I look for in a good chef's knife?",
             "Look for a desk lamp, no more than 25.", "Has order Q-7788 shipped?"],
    "maths": ["What is 4873 * 219?", "Convert 26.2 miles to kilometres.", "How much is 17% of 2,340?",
              "Convert 350 degrees Fahrenheit to Celsius.", "Explain why dividing by zero is undefined.",
              "Compute (128 + 64) / 12 - 3.", "How many ounces are in 2.5 kilograms?"],
    "home": ["Set the bedroom to 19 degrees.", "Turn off the hallway light.",
             "It's cold in the study, make it 22.", "Switch the porch light on.",
             "What temperature is best for sleeping?", "Lights off in the kitchen please.",
             "Warm the living room to 21.5 degrees."],
    "tickets": ["Open a high-priority ticket: login page returns 500.", "What's the status of OPS-118?",
                "File a low priority ticket about a typo on the pricing page.", "Show me ticket WEB-42.",
                "How should a good bug report be written?",
                "Create a medium priority ticket: export to CSV drops the last row.",
                "Look up ticket DATA-7, and tell me who it is assigned to."],
}
for group, requests in TOOL_REQUESTS.items():
    for k, request in enumerate(requests):
        system = "You are a helpful assistant. Use the tools when they help; otherwise answer directly." \
            if k % 3 == 0 else None
        add("tools", request, system=system, tools=SCHEMAS[group])
add("tools", "Book a table for two at 19:00 tomorrow.", tools=SCHEMAS["calendar"] + SCHEMAS["home"])

# ---- json: 50 ------------------------------------------------------------------------------
JSON_TEXTS = [
    "Invoice 2219 from Harbour Supplies, dated 2027-01-08: 12 rolls of tape at 2.40 each, 3 boxes of "
    "staples at 4.15 each. Payment due in 30 days.",
    "Lemon cake. Serves 8. Takes 70 minutes. You need 200 g butter, 200 g sugar, 4 eggs, 200 g flour and "
    "two lemons.",
    "We are hiring a junior data analyst in Porto. Full time, hybrid, salary 28,000 to 32,000 euros. "
    "Requirements: SQL, spreadsheets, and some Python.",
    "The Riverside Book Fair runs from 14 to 16 May 2027 at the Old Mill, opening 10:00 to 18:00 daily. "
    "Entry is free for children under 12 and 5 pounds for adults.",
    "I bought the Aerolite 2 headphones last month. Battery life is great, about 30 hours, but the ear "
    "cushions get warm. Sound is clear. Four stars from me.",
    "Bug: when I click Save twice quickly in the editor, the document is saved twice and the second copy "
    "has no title. Happens on version 3.2.1 on Windows 11, not on macOS.",
    "Flight BA 8073 from Jersey to London Gatwick departs at 07:15 and arrives at 08:05. Gate 4. "
    "Passenger: M. Laurent, seat 12C.",
    "Meeting notes, 3 March: Ana will draft the budget by Friday; Tom to book the venue; the launch date "
    "moves from 1 April to 15 April. Next meeting 10 March.",
    "Apartment for rent: two bedrooms, one bathroom, 68 square metres, third floor with a lift, "
    "1,150 per month, available from 1 June, pets allowed.",
    "Sensor report: unit T-14 read 21.4 C at 08:00, 23.9 C at 12:00 and 19.8 C at 20:00. Humidity stayed "
    "between 40% and 47%.",
    "Order confirmation: 1 x walking boots size 42 at 89.00, 2 x wool socks at 7.50. Shipping 4.95. "
    "Delivery expected 22 to 24 November.",
    "Clinic memo: the Thursday evening clinic closes at 19:30 instead of 20:00 from next week, "
    "and Saturday mornings open at 08:30.",
    "Library loan: 'The Quiet Atlas' by R. Okafor, borrowed 2 February, due 23 February, renewals left: 1.",
    "Recipe card: Tomato soup, 4 portions, 35 minutes, vegetarian. Ingredients: 1 kg tomatoes, 1 onion, "
    "2 cloves garlic, 500 ml stock, salt.",
    "Car listing: 2019 hatchback, petrol, manual gearbox, 48,000 km, one owner, full service history, "
    "asking 11,900.",
    "Weather station summary for Tuesday: high 14 C, low 6 C, 3 mm of rain, wind from the south-west at "
    "25 km/h, gusting 40.",
    "Course: Introduction to Pottery, six Wednesday evenings from 7 April, 18:30 to 20:30, maximum 10 "
    "people, fee 120 including clay and firing.",
    "Support chat: customer Lena reports that her router's light blinks orange since this morning. She has "
    "restarted it twice. Account number 55-2091.",
    "Train timetable change: the 06:42 service to Brighton will now leave at 06:50 and will not stop at "
    "Hove, from Monday 12 April.",
    "Volunteer sign-up: Sam, available Saturdays, can drive, speaks French and Spanish, prefers outdoor "
    "tasks, phone on file.",
    "Product spec: the K3 kettle holds 1.7 litres, uses 2200 watts, has a stainless steel body, auto "
    "shut-off, and a two-year warranty.",
    "Expense claim: taxi 23.50 on 4 May, lunch with client 41.20 on 4 May, hotel 118.00 for the night of "
    "4 May. Project code PR-77.",
    "Garden plan: plant tomatoes and basil in the south bed in May, garlic in the east bed in October, and "
    "leave the north bed fallow this year.",
    "Concert: the City Youth Orchestra plays Dvorak's Ninth Symphony on 9 October at 19:30 in St Paul's "
    "Hall. Tickets 12, students 6.",
    "Server alert: disk usage on db-02 reached 91% at 03:14 UTC; threshold is 85%; the largest directory "
    "is /var/lib/postgres at 412 GB.",
]
for k, text in enumerate(JSON_TEXTS):
    add("json", "Extract the key facts from the text below as a single JSON object. Use snake_case keys, "
                "numbers as JSON numbers, dates as YYYY-MM-DD where the year is given, and lists where "
                f"there are several items. Reply with the JSON only.\n\nText: {text}")
    add("json", "Turn this text into JSON with exactly these top-level keys: \"summary\" (one sentence), "
                "\"entities\" (a list of names, places or products mentioned), \"numbers\" (a list of "
                "objects with \"value\" and \"meaning\"). Output valid JSON and nothing else.\n\n"
                f"{text}",
        system="You are a data extraction service. You output strict JSON." if k % 2 else None)

# ---- maths: 70 ------------------------------------------------------------------------------
rng = random.Random(20261219)
MATH_TEMPLATES = [
    lambda r: f"A shop sells pencils at {r.randint(15, 45)} pence each and erasers at {r.randint(30, 90)} "
              f"pence each. How much do {r.randint(3, 12)} pencils and {r.randint(2, 6)} erasers cost? "
              "Show your working.",
    lambda r: f"A train travels {r.randint(120, 480)} km at an average of {r.choice([60, 72, 80, 90, 96, 120])} "
              "km/h. How long does the journey take, in hours and minutes? Explain step by step.",
    lambda r: f"Solve for x: {r.randint(2, 9)}x + {r.randint(1, 30)} = {r.randint(40, 120)}. Show each step "
              "and give the answer as a fraction if it is not whole.",
    lambda r: f"A rectangle has a perimeter of {2 * r.randint(20, 60)} cm and its length is "
              f"{r.randint(2, 9)} cm more than its width. Find its area, step by step.",
    lambda r: f"What is {r.randint(11, 99)}% of {r.randint(120, 4000)}? Explain how you calculate it.",
    lambda r: f"A bag contains {r.randint(2, 8)} red, {r.randint(2, 8)} blue and {r.randint(2, 8)} green "
              "marbles. Two are drawn without replacement. What is the probability that both are the same "
              "colour? Give the exact fraction and reason step by step.",
    lambda r: f"An investment of {r.randint(5, 50) * 100} grows by {r.randint(2, 7)}% per year, compounded "
              f"yearly. What is it worth after {r.randint(2, 6)} years? Round to two decimals and show your "
              "working.",
    lambda r: f"Find the greatest common divisor of {r.randint(100, 999)} and {r.randint(100, 999)} using "
              "the Euclidean algorithm, showing each division.",
    lambda r: f"A recipe for {r.randint(2, 6)} people uses {r.randint(150, 600)} g of flour. How much flour "
              f"is needed for {r.randint(7, 15)} people? Explain your reasoning.",
    lambda r: f"Work out the sum of all integers from {r.randint(1, 50)} to {r.randint(100, 400)} inclusive, "
              "and explain the method.",
]
for template in MATH_TEMPLATES:
    for _ in range(5):
        add("maths", template(rng))
MATH_HAND = [
    "Prove that the square root of 2 is irrational.",
    "Prove that there are infinitely many prime numbers.",
    "Show that the sum of the first n odd numbers is n squared, by induction.",
    "Three friends split a bill. Ana pays twice what Ben pays, and Ben pays 6 more than Cal. The bill is "
    "106. How much does each pay? Reason step by step.",
    "A clock shows 3:40. What is the angle between the hour and minute hands? Explain.",
    "If you flip a fair coin 4 times, what is the probability of getting at least one head? Explain.",
    "A snail climbs 3 metres up a 10-metre wall each day and slips back 2 metres each night. On which day "
    "does it reach the top? Explain carefully.",
    "Explain why 0.999... (repeating) equals 1.",
    "Differentiate f(x) = x^3 sin(x) and explain which rules you use.",
    "Integrate 2x e^(x^2) with respect to x, showing the substitution.",
    "A box with a square base and no lid must hold 32 litres. What dimensions minimise the material used? "
    "Work through it with calculus.",
    "In how many ways can the letters of the word LEVEL be arranged? Explain.",
    "Two trains 300 km apart travel towards each other at 70 km/h and 80 km/h. When and where do they "
    "meet? Show the reasoning.",
    "Every person in a village either always lies or always tells the truth. A says 'B is a liar.' B says "
    "'A and I are the same type.' What are A and B? Reason it out.",
    "Find all real solutions of x^2 - 5x + 6 = 0 and check them.",
    "What is the expected number of rolls of a fair six-sided die until a six appears? Derive it.",
    "Convert the binary number 101101 to decimal and to hexadecimal, showing the steps.",
    "A tank fills in 6 hours with pipe A and in 4 hours with pipe B. How long with both open? Explain.",
    "Explain the Monty Hall problem and why switching doors wins two thirds of the time.",
    "Is 2027 a prime number? Check it step by step.",
]
for text in MATH_HAND:
    add("maths", text)

# ---- prose: 55 ------------------------------------------------------------------------------
PROSE = [
    "Write a short story of about 200 words about a lighthouse keeper who finds a message in a bottle.",
    "Describe a busy fish market at dawn in vivid detail.",
    "Write a polite email to a landlord asking for a leaking tap to be repaired.",
    "Explain to a ten-year-old how rainbows form.",
    "Write a product description for a handmade oak chopping board.",
    "Write a cover letter opening paragraph for a junior software developer position.",
    "Write a haiku sequence of three haiku about the sea in winter.",
    "Explain the causes of the French Revolution in three paragraphs.",
    "Write a dialogue between a baker and a customer who wants a cake by tomorrow.",
    "Give advice to someone starting to run for the first time.",
    "Describe the water cycle in plain language.",
    "Write a speech of about 150 words for a retirement party of a long-serving school caretaker.",
    "Explain how vaccines train the immune system.",
    "Write a limerick about a cat who learned to type.",
    "Write a short review of an imaginary restaurant that serves only soup.",
    "Explain what inflation is and why central banks raise interest rates to fight it.",
    "Write the opening paragraph of a mystery novel set on a small island.",
    "Describe how to make a good cup of tea, step by step.",
    "Explain the difference between weather and climate.",
    "Write a letter from a soldier in 1916 to his sister, about 150 words.",
    "Write a motivational message for a team that has just missed an important deadline.",
    "Explain how a bicycle stays upright when it is moving.",
    "Write a travel blog paragraph about walking along a cliff path in spring.",
    "Explain photosynthesis to a secondary school student.",
    "Write a fable with a moral about patience, featuring a heron and a frog.",
    "Write a short apology from a company to customers whose deliveries were delayed by a storm.",
    "Explain why the sky is blue.",
    "Describe the feeling of the first warm day after a long winter.",
    "Give five tips for writing clear documentation.",
    "Explain what a black hole is, without equations.",
    "Write a short biography of an invented 19th-century botanist named Elsa Marrin.",
    "Explain how compound interest works with a simple example.",
    "Write a poem in free verse about an old railway station.",
    "Explain why sleep matters for memory.",
    "Write instructions for planting a tree.",
    "Argue for and against a four-day working week, in two balanced paragraphs.",
    "Write a short scene where two old friends meet again at a train platform after twenty years.",
    "Explain the rules of chess for a complete beginner, briefly.",
    "Describe a thunderstorm from the point of view of a dog.",
    "Explain how a refrigerator keeps food cold.",
    "Write a thank-you note to a neighbour who looked after your plants.",
    "Explain the main ideas of the theory of evolution by natural selection.",
    "Write a bedtime story about a small cloud that wanted to rain on a desert.",
    "Explain the difference between a virus and a bacterium.",
    "Write a short persuasive paragraph encouraging people to use public libraries.",
    "Describe the history of the printing press in about 200 words.",
    "Write a sonnet about a city at night.",
    "Explain how tides work, briefly.",
    "Write the minutes of an imaginary community garden meeting.",
    "Explain why bread rises.",
    "Write an encouraging note to a student before an exam.",
    "Explain what the internet is, physically, in plain words.",
    "Describe an autumn forest using all five senses.",
    "Write a short announcement that a village fete has been moved indoors because of rain.",
    "Explain the idea of opportunity cost with an everyday example.",
]
for k, text in enumerate(PROSE):
    add("prose", text, system="You are a thoughtful writer. Keep answers well organised." if k % 5 == 0 else None)

# ---- summarise: 55 -----------------------------------------------------------------------------
PASSAGES = [
    "The town council met on Tuesday to discuss the future of the old bus depot. Officers proposed "
    "turning it into a covered market with twenty stalls, a small stage and a cafe, at a cost of about "
    "1.2 million, of which half would come from a regional grant. Several councillors worried about "
    "parking and about competition with existing shops on the high street. Traders who spoke at the "
    "meeting were divided: some welcomed new visitors, others feared higher rents. The council agreed to "
    "run a six-week public consultation before making a decision in the spring.",
    "Honeybees communicate the location of food through a movement called the waggle dance. A forager "
    "returning to the hive runs in a straight line while shaking her body, then circles back and repeats. "
    "The angle of the straight run relative to vertical shows the direction of the food relative to the "
    "sun, and the length of the run indicates distance. Other bees follow the dancer, pick up the scent "
    "of the flowers, and fly out to find them. The dance was decoded in the twentieth century and remains "
    "one of the best-studied examples of symbolic communication in animals.",
    "Our quarterly results show revenue of 4.8 million, up 12% on the same quarter last year, driven mainly "
    "by the new subscription plan. Costs rose 9%, largely because of hiring in customer support. Operating "
    "profit reached 610,000. Churn fell from 3.1% to 2.4% per month. For the next quarter we expect slower "
    "growth because of seasonal effects, and we will pause hiring until the new office opens in July.",
    "To replace a bicycle inner tube, first remove the wheel by opening the brake and the quick-release "
    "lever or undoing the axle nuts. Use tyre levers to lift one side of the tyre off the rim, then pull "
    "out the old tube. Run your fingers carefully around the inside of the tyre to find any thorn or "
    "glass. Inflate the new tube slightly so it holds its shape, insert the valve through the rim, tuck "
    "the tube inside the tyre, and push the tyre bead back on with your thumbs. Inflate to the pressure "
    "printed on the tyre wall and refit the wheel.",
    "The Great Fire of London began on 2 September 1666 in a bakery on Pudding Lane. Fanned by a strong "
    "east wind and fed by timber houses and warehouses full of oil and pitch, it burned for four days. "
    "It destroyed more than 13,000 houses, 87 parish churches and St Paul's Cathedral. The recorded death "
    "toll was low, though historians think many deaths went unrecorded. Afterwards, new building rules "
    "required brick and stone, and Christopher Wren designed the new St Paul's.",
    "Researchers followed 2,000 adults for ten years to study the link between daily walking and heart "
    "health. Those who walked at least 7,000 steps a day had a 40% lower rate of heart disease than those "
    "who walked fewer than 4,000, after adjusting for age, smoking and income. The benefit levelled off "
    "above about 10,000 steps. The authors caution that the study was observational, so it cannot prove "
    "that walking itself caused the difference.",
    "Starting next month, the office will move to a hybrid schedule. Teams will be in the office on "
    "Tuesdays and Thursdays and may work from home on the other days. Desks will no longer be assigned; "
    "staff should book a desk through the new app by 6 pm the day before. The kitchen will be restocked "
    "on office days only. Managers may agree other arrangements with their teams if client work "
    "requires it.",
    "Sourdough bread is leavened by a culture of wild yeasts and lactic acid bacteria rather than by "
    "commercial yeast. The baker keeps the culture, called a starter, alive by feeding it flour and water. "
    "The bacteria produce acids that give the bread its sour taste and help it keep longer, while the "
    "yeasts produce the gas that makes the dough rise. Because the culture works slowly, sourdough often "
    "needs a long fermentation, sometimes overnight, which also develops more flavour.",
    "The lighthouse on Grey Point was built in 1874 after three ships were wrecked on the reef in a "
    "single winter. Its keepers lived in the cottages at its base and tended the oil lamp through the "
    "night. The light was electrified in 1931 and fully automated in 1989, when the last keeper left. "
    "Today the cottages are a small museum, and volunteers open the tower to visitors on summer weekends.",
    "Customer complaint: I ordered a blue sofa in March and was promised delivery within six weeks. It "
    "arrived in late June, three weeks late, and it was grey. When I called, I was put on hold for forty "
    "minutes and then told to send photographs, which I did. That was ten days ago and I have heard "
    "nothing. I would like either the correct sofa or a full refund, and compensation for the time I "
    "took off work for two deliveries.",
    "Machine learning models can overfit when they learn the noise in their training data instead of the "
    "underlying pattern. An overfit model scores well on the examples it has seen and badly on new ones. "
    "Common remedies are to collect more data, to use a simpler model, to stop training early when "
    "performance on a held-out validation set stops improving, and to add regularisation, which "
    "penalises overly complex solutions.",
]
SUMMARY_ASKS = [
    "Summarise the following passage in one sentence.",
    "Summarise the following passage as three bullet points.",
    "Write a headline of at most ten words for the following passage.",
    "Explain the following passage to a twelve-year-old in two or three sentences.",
    "List the key facts and numbers in the following passage, then give a one-line summary.",
]
for passage in PASSAGES:
    for ask in SUMMARY_ASKS:
        add("summarise", f"{ask}\n\n{passage}")

# ---- multilingual: 40 ----------------------------------------------------------------------------
MULTI = [
    "Explique en quelques phrases pourquoi les marées montent et descendent deux fois par jour.",
    "Écris un court poème sur la pluie à Paris.",
    "Quelle est la différence entre « savoir » et « connaître » ? Donne des exemples.",
    "Rédige un courriel poli pour annuler un rendez-vous chez le médecin.",
    "Erkläre in einfachen Worten, wie eine Wärmepumpe funktioniert.",
    "Schreibe eine kurze Geschichte über einen Fuchs, der im Winter Futter sucht.",
    "Was ist der Unterschied zwischen „seit“ und „seid“? Gib Beispiele.",
    "Fasse die Vorteile des Radfahrens in der Stadt in drei Punkten zusammen.",
    "Explica qué es la fotosíntesis de forma sencilla.",
    "Escribe una receta corta de tortilla de patatas.",
    "¿Cuál es la diferencia entre «ser» y «estar»? Da ejemplos.",
    "Escribe un mensaje de cumpleaños para una abuela que cumple noventa años.",
    "Spiega in breve la storia dell'Impero romano.",
    "Scrivi una breve descrizione di un mercato in Sicilia al mattino.",
    "Come si prepara un buon caffè con la moka? Spiega i passaggi.",
    "Explique o que é a inflação e como ela afeta as famílias.",
    "Escreva um pequeno poema sobre o mar de Lisboa.",
    "Quais são as dicas para aprender uma nova língua mais depressa?",
    "Leg uit hoe dijken Nederland beschermen tegen het water.",
    "Schrijf een korte e-mail om een vergadering te verzetten naar volgende week.",
    "Wyjaśnij krótko, dlaczego niebo jest niebieskie.",
    "Napisz krótkie opowiadanie o kocie, który zgubił się w Krakowie.",
    "Förklara vad allemansrätten innebär i Sverige.",
    "Skriv en kort dikt om midsommar.",
    "Kerro lyhyesti, miksi saunominen on suomalaisille tärkeää.",
    "Объясни простыми словами, как работает электрический ток.",
    "Напиши короткое письмо другу о поездке на море.",
    "Εξήγησε με απλά λόγια τι είναι η δημοκρατία.",
    "İstanbul'un tarihini kısaca anlat.",
    "اشرح باختصار كيف تعمل الألواح الشمسية.",
    "כתוב פסקה קצרה על חשיבות המים במדבר.",
    "समझाइए कि पेड़ पर्यावरण के लिए क्यों ज़रूरी हैं।",
    "请用简单的语言解释什么是人工智能。",
    "写一首关于秋天的短诗。",
    "用三句话介绍一下长城的历史。",
    "日本の四季について短く説明してください。",
    "おいしいお茶の入れ方を手順で教えてください。",
    "한국의 전통 음식인 김치에 대해 간단히 설명해 주세요.",
    "Giải thích ngắn gọn vì sao cần ngủ đủ giấc.",
    "Jelaskan secara singkat cara kerja gunung berapi.",
]
for text in MULTI:
    add("multilingual", text)


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "prompts.jsonl")
    ids = [r["id"] for r in OUT]
    assert len(ids) == len(set(ids)), "duplicate ids"
    texts = [json.dumps(r["messages"]) for r in OUT]
    assert len(texts) == len(set(texts)), "duplicate prompts"
    with open(out, "w", encoding="utf-8") as handle:
        for row in OUT:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {}
    for r in OUT:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    print(f"{len(OUT)} prompts -> {out}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
