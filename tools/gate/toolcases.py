"""Tool-call cases for tools/gate/toolcalls.py. Written for this repo; no external benchmark text.

TOOLS holds OpenAI-style tool definitions. Each case in CASES has:
  id, kind (single, choice, parallel, none, nested, enum), messages, tools,
  expect: list of reference calls {"name", "arguments" (a full call valid against the schema),
          "check" (top-level keys whose values must match)}; empty for kind "none",
  reply:  a short plain-text reference answer for kind "none", else None.
"""


def _s(desc, enum=None):
    out = {"type": "string", "description": desc}
    if enum:
        out["enum"] = list(enum)
    return out


def _i(desc):
    return {"type": "integer", "description": desc}


def _n(desc):
    return {"type": "number", "description": desc}


def _b(desc):
    return {"type": "boolean", "description": desc}


def _a(items, desc):
    return {"type": "array", "items": items, "description": desc}


def _o(props, required, desc):
    return {"type": "object", "properties": props, "required": list(required),
            "additionalProperties": False, "description": desc}


def _tool(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": list(required),
                       "additionalProperties": False}}}


_LINE = _o({"sku": _s("Product code."), "quantity": _i("Number of units."),
            "unit_price": _n("Price of one unit in the invoice currency.")},
           ["sku", "quantity", "unit_price"], "One invoice line.")

TOOLS = {t["function"]["name"]: t for t in [
    # weather and maps
    _tool("get_weather", "Get the current weather for a city.",
          {"city": _s("City name."), "unit": _s("Temperature unit.", ["celsius", "fahrenheit"])},
          ["city"]),
    _tool("get_forecast", "Get a daily weather forecast for a city.",
          {"city": _s("City name."), "days": _i("Number of days to forecast, 1 to 14.")},
          ["city", "days"]),
    _tool("get_directions", "Get travel directions between two places.",
          {"origin": _s("Starting place."), "destination": _s("End place."),
           "mode": _s("Travel mode.", ["driving", "walking", "cycling", "transit"])},
          ["origin", "destination", "mode"]),
    _tool("find_places", "Search for places of a given kind near a location.",
          {"query": _s("What to look for, e.g. 'pharmacy'."), "near": _s("Location to search around."),
           "limit": _i("Maximum number of results.")},
          ["query", "near"]),
    # calendar and email
    _tool("create_event", "Create a calendar event.",
          {"title": _s("Event title."), "date": _s("Date in YYYY-MM-DD form."),
           "start_time": _s("Start time in HH:MM, 24-hour."), "duration_minutes": _i("Length in minutes."),
           "attendees": _a(_s("Email address."), "Attendee email addresses.")},
          ["title", "date", "start_time", "duration_minutes"]),
    _tool("list_events", "List calendar events on a date.",
          {"date": _s("Date in YYYY-MM-DD form.")}, ["date"]),
    _tool("delete_event", "Delete a calendar event by its identifier.",
          {"event_id": _s("Event identifier.")}, ["event_id"]),
    _tool("send_email", "Send an email.",
          {"to": _a(_s("Email address."), "Recipient addresses."), "subject": _s("Subject line."),
           "body": _s("Plain-text body."), "cc": _a(_s("Email address."), "Copy addresses.")},
          ["to", "subject", "body"]),
    _tool("search_email", "Search the mailbox.",
          {"query": _s("Search terms."), "unread_only": _b("Only unread messages."),
           "max_results": _i("Maximum number of messages to return.")},
          ["query"]),
    _tool("set_reminder", "Set a reminder.",
          {"text": _s("What to be reminded of."), "minutes_from_now": _i("Delay in minutes.")},
          ["text", "minutes_from_now"]),
    # files and databases
    _tool("read_file", "Read a text file from the workspace.",
          {"path": _s("Path relative to the workspace root.")}, ["path"]),
    _tool("write_file", "Write a text file in the workspace, replacing it if it exists.",
          {"path": _s("Path relative to the workspace root."), "content": _s("Full file content.")},
          ["path", "content"]),
    _tool("list_directory", "List the entries of a workspace directory.",
          {"path": _s("Directory path relative to the workspace root."),
           "recursive": _b("Include subdirectories.")}, ["path"]),
    _tool("delete_file", "Delete a file from the workspace.",
          {"path": _s("Path relative to the workspace root.")}, ["path"]),
    _tool("run_sql", "Run a read-only SQL query against the analytics database.",
          {"query": _s("A single SQL SELECT statement."), "max_rows": _i("Maximum rows to return.")},
          ["query"]),
    _tool("get_table_schema", "Describe the columns of a database table.",
          {"table": _s("Table name.")}, ["table"]),
    # shopping and finance
    _tool("search_products", "Search the shop catalogue.",
          {"query": _s("Search terms."), "max_price": _n("Highest price to include."),
           "in_stock_only": _b("Only items in stock.")}, ["query"]),
    _tool("add_to_cart", "Add a product to the shopping cart.",
          {"product_id": _s("Product identifier."), "quantity": _i("Number of units.")},
          ["product_id", "quantity"]),
    _tool("track_order", "Get the delivery status of an order.",
          {"order_id": _s("Order identifier.")}, ["order_id"]),
    _tool("get_stock_price", "Get the latest price of a listed share.",
          {"ticker": _s("Ticker symbol, e.g. 'ABCD'.")}, ["ticker"]),
    _tool("convert_currency", "Convert an amount between currencies at today's rate.",
          {"amount": _n("Amount to convert."), "from_currency": _s("ISO 4217 code of the source currency."),
           "to_currency": _s("ISO 4217 code of the target currency.")},
          ["amount", "from_currency", "to_currency"]),
    _tool("transfer_money", "Transfer money between the user's own accounts.",
          {"from_account": _s("Source account name."), "to_account": _s("Destination account name."),
           "amount": _n("Amount in the account currency.")},
          ["from_account", "to_account", "amount"]),
    _tool("get_account_balance", "Get the balance of one of the user's accounts.",
          {"account": _s("Account name.")}, ["account"]),
    # maths and conversion
    _tool("calculate", "Evaluate an arithmetic expression exactly.",
          {"expression": _s("Arithmetic expression using + - * / ( ) and decimals.")}, ["expression"]),
    _tool("convert_units", "Convert a quantity between units.",
          {"value": _n("Quantity to convert."), "from_unit": _s("Source unit, e.g. 'km'."),
           "to_unit": _s("Target unit, e.g. 'mi'.")}, ["value", "from_unit", "to_unit"]),
    # travel
    _tool("search_flights", "Search for flights.",
          {"origin": _s("IATA code of the departure airport."), "destination": _s("IATA code of the arrival airport."),
           "date": _s("Departure date in YYYY-MM-DD form."), "passengers": _i("Number of passengers."),
           "cabin": _s("Cabin class.", ["economy", "premium_economy", "business", "first"])},
          ["origin", "destination", "date", "passengers"]),
    _tool("book_hotel", "Book a hotel room.",
          {"city": _s("City name."), "check_in": _s("Check-in date, YYYY-MM-DD."),
           "nights": _i("Number of nights."), "guests": _i("Number of guests.")},
          ["city", "check_in", "nights", "guests"]),
    # smart home
    _tool("set_thermostat", "Set the target temperature of a room thermostat in degrees Celsius.",
          {"room": _s("Room name."), "temperature": _n("Target temperature in degrees Celsius.")},
          ["room", "temperature"]),
    _tool("set_light", "Switch a light on or off, optionally setting its brightness.",
          {"room": _s("Room name."), "on": _b("True to switch on, false to switch off."),
           "brightness": _i("Brightness in percent, 0 to 100.")}, ["room", "on"]),
    _tool("lock_door", "Lock or unlock a door.",
          {"door": _s("Door name."), "locked": _b("True to lock, false to unlock.")}, ["door", "locked"]),
    _tool("play_music", "Play music on a speaker.",
          {"query": _s("Artist, album, song or genre."), "speaker": _s("Speaker name.")}, ["query"]),
    # git and tickets
    _tool("git_create_branch", "Create a git branch from a base branch.",
          {"name": _s("New branch name."), "base": _s("Branch to start from.")}, ["name", "base"]),
    _tool("git_log", "Show recent commits on a branch.",
          {"branch": _s("Branch name."), "limit": _i("Number of commits to show.")}, ["branch"]),
    _tool("git_diff", "Show the diff between two refs.",
          {"base": _s("Base ref."), "head": _s("Head ref.")}, ["base", "head"]),
    _tool("create_ticket", "Open a ticket in the issue tracker.",
          {"title": _s("Short summary."), "description": _s("Details."),
           "priority": _s("Priority.", ["low", "medium", "high", "urgent"])},
          ["title", "description", "priority"]),
    _tool("get_ticket", "Fetch a ticket by its key.",
          {"key": _s("Ticket key, e.g. 'OPS-12'.")}, ["key"]),
    _tool("close_ticket", "Close a ticket with a resolution.",
          {"key": _s("Ticket key."),
           "resolution": _s("Resolution.", ["fixed", "duplicate", "wont_fix", "cannot_reproduce"])},
          ["key", "resolution"]),
    # enum-heavy
    _tool("set_log_level", "Change a service's log level.",
          {"service": _s("Service name."), "level": _s("Log level.", ["debug", "info", "warning", "error"])},
          ["service", "level"]),
    _tool("translate_text", "Translate text into another language.",
          {"text": _s("Text to translate."),
           "target_language": _s("Target language.", ["english", "french", "german", "spanish", "italian", "portuguese"])},
          ["text", "target_language"]),
    _tool("set_fan_speed", "Set a ceiling fan's speed.",
          {"room": _s("Room name."), "speed": _s("Fan speed.", ["off", "low", "medium", "high"])},
          ["room", "speed"]),
    _tool("export_report", "Export a saved report in a file format.",
          {"report_id": _s("Report identifier."), "format": _s("File format.", ["csv", "pdf", "xlsx", "json"])},
          ["report_id", "format"]),
    _tool("set_order_status", "Change the status of a shop order.",
          {"order_id": _s("Order identifier."),
           "status": _s("New status.", ["pending", "paid", "shipped", "delivered", "cancelled"])},
          ["order_id", "status"]),
    _tool("schedule_backup", "Schedule recurring backups of a database.",
          {"database": _s("Database name."), "frequency": _s("How often.", ["hourly", "daily", "weekly", "monthly"]),
           "retain_copies": _i("How many backups to keep.")},
          ["database", "frequency", "retain_copies"]),
    _tool("set_sort_order", "Sort a saved list view.",
          {"view": _s("View name."), "field": _s("Field to sort on.", ["name", "date", "size", "price"]),
           "direction": _s("Sort direction.", ["ascending", "descending"])},
          ["view", "field", "direction"]),
    # nested
    _tool("create_invoice", "Create an invoice for a customer.",
          {"customer_id": _i("Customer number."), "currency": _s("ISO 4217 currency code."),
           "lines": _a(_LINE, "Invoice lines."), "due_days": _i("Days until payment is due.")},
          ["customer_id", "currency", "lines"]),
    _tool("place_order", "Place a shop order with a delivery address.",
          {"items": _a(_o({"product_id": _s("Product identifier."), "quantity": _i("Number of units.")},
                          ["product_id", "quantity"], "One item."), "Items to order."),
           "address": _o({"street": _s("Street and number."), "city": _s("City."), "postcode": _s("Postcode."),
                          "country": _s("Country.")}, ["street", "city", "postcode", "country"],
                         "Delivery address.")},
          ["items", "address"]),
    _tool("create_user", "Create a user account.",
          {"username": _s("Login name."),
           "profile": _o({"full_name": _s("Full name."), "email": _s("Email address."),
                          "age": _i("Age in years.")}, ["full_name", "email"], "Profile details."),
           "roles": _a(_s("Role.", ["viewer", "editor", "admin"]), "Roles to grant.")},
          ["username", "profile", "roles"]),
    _tool("create_automation", "Create a smart-home automation rule.",
          {"name": _s("Rule name."),
           "trigger": _o({"type": _s("Trigger type.", ["time", "sunset", "sunrise", "motion"]),
                          "time": _s("HH:MM, only for type 'time'.")}, ["type"], "When the rule fires."),
           "actions": _a(_o({"device": _s("Device name."), "command": _s("Command.", ["on", "off"])},
                            ["device", "command"], "One action."), "What the rule does.")},
          ["name", "trigger", "actions"]),
    _tool("create_survey", "Create a survey.",
          {"title": _s("Survey title."),
           "questions": _a(_o({"text": _s("Question text."),
                               "kind": _s("Answer kind.", ["yes_no", "rating", "free_text"])},
                              ["text", "kind"], "One question."), "Questions in order.")},
          ["title", "questions"]),
    _tool("plan_route", "Plan a multi-stop driving route.",
          {"start": _s("Start place."),
           "stops": _a(_o({"place": _s("Stop name."), "wait_minutes": _i("Minutes to stay at the stop.")},
                          ["place", "wait_minutes"], "One stop."), "Stops in order."),
           "avoid_tolls": _b("Avoid toll roads.")},
          ["start", "stops"]),
    _tool("create_db_table", "Create a database table.",
          {"table": _s("Table name."),
           "columns": _a(_o({"name": _s("Column name."),
                             "type": _s("Column type.", ["integer", "text", "real", "boolean", "date"]),
                             "nullable": _b("Whether NULL is allowed.")},
                            ["name", "type", "nullable"], "One column."), "Columns in order.")},
          ["table", "columns"]),
]}

T = TOOLS

CASES = []


def _add(kind, user, tools, expect=(), reply=None, system=None):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    CASES.append(dict(id=f"t{len(CASES) + 1:03d}", kind=kind, messages=messages,
                      tools=[T[name] for name in tools], expect=list(expect), reply=reply))


def _c(name, arguments, check=None):
    return {"name": name, "arguments": arguments, "check": list(arguments) if check is None else list(check)}


SYS = "You are an assistant with access to tools. Call a tool when it is needed to answer."

# ---- single: one tool offered, one call -------------------------------------------------
_add("single", "What's the weather like in Lyon right now?", ["get_weather"],
     [_c("get_weather", {"city": "Lyon"})])
_add("single", "Give me a 5-day forecast for Bergen.", ["get_forecast"],
     [_c("get_forecast", {"city": "Bergen", "days": 5})])
_add("single", "Read the file docs/setup.md for me.", ["read_file"],
     [_c("read_file", {"path": "docs/setup.md"})])
_add("single", "What columns does the orders table have?", ["get_table_schema"],
     [_c("get_table_schema", {"table": "orders"})])
_add("single", "Where is my order A-77120 at the moment?", ["track_order"],
     [_c("track_order", {"order_id": "A-77120"})])
_add("single", "What's the share price of ticker QRTZ?", ["get_stock_price"],
     [_c("get_stock_price", {"ticker": "QRTZ"})])
_add("single", "How much is 250 euros in Japanese yen? Use EUR and JPY.", ["convert_currency"],
     [_c("convert_currency", {"amount": 250, "from_currency": "EUR", "to_currency": "JPY"})])
_add("single", "Compute exactly (1234.5 * 17) - 89 / 4 with the calculator.", ["calculate"],
     [_c("calculate", {"expression": "(1234.5 * 17) - 89 / 4"}, [])], system=SYS)
_add("single", "Convert 42.195 km to miles (km to mi).", ["convert_units"],
     [_c("convert_units", {"value": 42.195, "from_unit": "km", "to_unit": "mi"})])
_add("single", "Set the bedroom thermostat to 19.5 degrees.", ["set_thermostat"],
     [_c("set_thermostat", {"room": "bedroom", "temperature": 19.5})])
_add("single", "Lock the front door.", ["lock_door"],
     [_c("lock_door", {"door": "front", "locked": True}, ["locked"])])
_add("single", "Show me the last 10 commits on the main branch.", ["git_log"],
     [_c("git_log", {"branch": "main", "limit": 10})])
_add("single", "Fetch ticket OPS-412.", ["get_ticket"],
     [_c("get_ticket", {"key": "OPS-412"})])
_add("single", "Remind me to call the plumber in 45 minutes.", ["set_reminder"],
     [_c("set_reminder", {"text": "call the plumber", "minutes_from_now": 45}, ["minutes_from_now"])])
_add("single", "What's on my calendar for 2027-03-08?", ["list_events"],
     [_c("list_events", {"date": "2027-03-08"})])
_add("single", "Delete calendar event evt_5521.", ["delete_event"],
     [_c("delete_event", {"event_id": "evt_5521"})])
_add("single", "List everything under the src directory, including subdirectories.", ["list_directory"],
     [_c("list_directory", {"path": "src", "recursive": True})])
_add("single", "What's the balance on my savings account?", ["get_account_balance"],
     [_c("get_account_balance", {"account": "savings"})])
_add("single", "Search my mailbox for unread messages about 'quarterly budget'.", ["search_email"],
     [_c("search_email", {"query": "quarterly budget", "unread_only": True}, ["unread_only"])])
_add("single", "Create a branch called feature/csv-export from develop.", ["git_create_branch"],
     [_c("git_create_branch", {"name": "feature/csv-export", "base": "develop"})])
_add("single", "Show the diff between v1.4.0 and v1.5.0.", ["git_diff"],
     [_c("git_diff", {"base": "v1.4.0", "head": "v1.5.0"})])
_add("single", "Delete the file tmp/old_cache.bin.", ["delete_file"],
     [_c("delete_file", {"path": "tmp/old_cache.bin"})])
_add("single", "Find pharmacies near Ghent station, at most 3 results.", ["find_places"],
     [_c("find_places", {"query": "pharmacy", "near": "Ghent station", "limit": 3}, ["limit"])])
_add("single", "Book a hotel in Porto checking in 2027-05-14 for 3 nights, 2 guests.", ["book_hotel"],
     [_c("book_hotel", {"city": "Porto", "check_in": "2027-05-14", "nights": 3, "guests": 2})])
_add("single", "Add 4 units of product P-3310 to my cart.", ["add_to_cart"],
     [_c("add_to_cart", {"product_id": "P-3310", "quantity": 4})])
_add("single", "Turn on the kitchen light at 60% brightness.", ["set_light"],
     [_c("set_light", {"room": "kitchen", "on": True, "brightness": 60})])
_add("single", "Search the catalogue for 'trail running shoes' under 90, in stock only.", ["search_products"],
     [_c("search_products", {"query": "trail running shoes", "max_price": 90, "in_stock_only": True},
         ["max_price", "in_stock_only"])])
_add("single", "Run this query and return at most 50 rows: SELECT id, total FROM orders WHERE total > 100",
     ["run_sql"],
     [_c("run_sql", {"query": "SELECT id, total FROM orders WHERE total > 100", "max_rows": 50}, ["max_rows"])])
_add("single", "Move 300 from my current account to my holiday account.", ["transfer_money"],
     [_c("transfer_money", {"from_account": "current", "to_account": "holiday", "amount": 300}, ["amount"])])
_add("single", "Write a file notes/todo.txt containing exactly: buy milk", ["write_file"],
     [_c("write_file", {"path": "notes/todo.txt", "content": "buy milk"})])

# ---- choice: several tools offered, one is right -----------------------------------------
_add("choice", "How warm is it in Graz at the moment, in fahrenheit?",
     ["get_forecast", "get_weather", "find_places", "convert_units"],
     [_c("get_weather", {"city": "Graz", "unit": "fahrenheit"})])
_add("choice", "Open ticket SEC-9 and show it to me.", ["create_ticket", "get_ticket", "close_ticket"],
     [_c("get_ticket", {"key": "SEC-9"})])
_add("choice", "Show me the contents of config/app.yaml.",
     ["write_file", "list_directory", "read_file", "delete_file"],
     [_c("read_file", {"path": "config/app.yaml"})])
_add("choice", "Please convert 12 inches to centimetres (in to cm).",
     ["convert_currency", "convert_units", "calculate"],
     [_c("convert_units", {"value": 12, "from_unit": "in", "to_unit": "cm"})])
_add("choice", "What's ticker MAPL trading at?",
     ["get_account_balance", "get_stock_price", "convert_currency", "transfer_money"],
     [_c("get_stock_price", {"ticker": "MAPL"})])
_add("choice", "Is my parcel for order Z-1180 out for delivery yet?",
     ["search_products", "add_to_cart", "track_order", "set_order_status"],
     [_c("track_order", {"order_id": "Z-1180"})])
_add("choice", "Walking directions from Cork city hall to Cork railway station, please.",
     ["find_places", "get_directions", "plan_route", "get_weather"],
     [_c("get_directions", {"origin": "Cork city hall", "destination": "Cork railway station", "mode": "walking"},
         ["mode"])])
_add("choice", "What meetings do I have on 2027-01-20?",
     ["create_event", "delete_event", "list_events", "set_reminder"],
     [_c("list_events", {"date": "2027-01-20"})])
_add("choice", "Give me the 3-day forecast for Turku.",
     ["get_weather", "get_forecast", "find_places"],
     [_c("get_forecast", {"city": "Turku", "days": 3})])
_add("choice", "Describe the structure of the customers table.",
     ["run_sql", "get_table_schema", "create_db_table"],
     [_c("get_table_schema", {"table": "customers"})])
_add("choice", "Show the last 5 commits on release/2.0.",
     ["git_diff", "git_create_branch", "git_log"],
     [_c("git_log", {"branch": "release/2.0", "limit": 5})])
_add("choice", "Unlock the garage door.",
     ["set_light", "lock_door", "set_thermostat", "play_music"],
     [_c("lock_door", {"door": "garage", "locked": False}, ["locked"])])
_add("choice", "Play some jazz on the living room speaker.",
     ["set_light", "play_music", "set_fan_speed", "lock_door"],
     [_c("play_music", {"query": "jazz", "speaker": "living room"}, ["query"])])
_add("choice", "How much money is in my checking account?",
     ["transfer_money", "get_account_balance", "get_stock_price"],
     [_c("get_account_balance", {"account": "checking"})])
_add("choice", "Calculate 98765 * 4321 exactly.",
     ["convert_units", "calculate", "convert_currency"],
     [_c("calculate", {"expression": "98765 * 4321"}, [])])
_add("choice", "Find me flights from JER to LGW on 2027-02-11 for 1 passenger.",
     ["book_hotel", "search_flights", "get_directions", "get_weather"],
     [_c("search_flights", {"origin": "JER", "destination": "LGW", "date": "2027-02-11", "passengers": 1})])
_add("choice", "Remove the file build/output.log.",
     ["read_file", "write_file", "delete_file", "list_directory"],
     [_c("delete_file", {"path": "build/output.log"})])
_add("choice", "Look for wireless keyboards in the shop.",
     ["add_to_cart", "track_order", "search_products", "place_order"],
     [_c("search_products", {"query": "wireless keyboards"}, [])])
_add("choice", "Switch off the hallway light.",
     ["set_light", "set_fan_speed", "set_thermostat"],
     [_c("set_light", {"room": "hallway", "on": False}, ["room", "on"])])
_add("choice", "Convert 1500 GBP to USD.",
     ["convert_units", "transfer_money", "convert_currency", "calculate"],
     [_c("convert_currency", {"amount": 1500, "from_currency": "GBP", "to_currency": "USD"})])
_add("choice", "Search my email for 'invoice 2291'.",
     ["send_email", "search_email", "set_reminder"],
     [_c("search_email", {"query": "invoice 2291"})])
_add("choice", "What's in the reports folder? Top level only.",
     ["list_directory", "read_file", "export_report"],
     [_c("list_directory", {"path": "reports", "recursive": False}, ["path"])])
_add("choice", "Find coffee shops near Brno main square.",
     ["get_directions", "find_places", "get_weather", "plan_route"],
     [_c("find_places", {"query": "coffee shop", "near": "Brno main square"}, ["near"])])
_add("choice", "Remind me in 20 minutes to take the bread out of the oven.",
     ["create_event", "set_reminder", "send_email", "list_events"],
     [_c("set_reminder", {"text": "take the bread out of the oven", "minutes_from_now": 20},
         ["minutes_from_now"])])
_add("choice", "Set the office thermostat to 21 degrees.",
     ["set_fan_speed", "set_thermostat", "set_light", "lock_door"],
     [_c("set_thermostat", {"room": "office", "temperature": 21})])
_add("choice", "Show the changes between main and feature/login.",
     ["git_log", "git_diff", "git_create_branch"],
     [_c("git_diff", {"base": "main", "head": "feature/login"})])
_add("choice", "Add 2 of product K-0091 to the basket.",
     ["search_products", "add_to_cart", "place_order", "track_order"],
     [_c("add_to_cart", {"product_id": "K-0091", "quantity": 2})])
_add("choice", "Book a hotel in Split from 2027-08-02 for 7 nights for 4 guests.",
     ["search_flights", "book_hotel", "find_places"],
     [_c("book_hotel", {"city": "Split", "check_in": "2027-08-02", "nights": 7, "guests": 4})])
_add("choice", "Cancel calendar event evt_0042.",
     ["list_events", "create_event", "delete_event"],
     [_c("delete_event", {"event_id": "evt_0042"})])
_add("choice", "Transfer 75.50 from savings to current.",
     ["get_account_balance", "transfer_money", "convert_currency"],
     [_c("transfer_money", {"from_account": "savings", "to_account": "current", "amount": 75.5})])

# ---- parallel: independent calls in one turn ----------------------------------------------
_add("parallel", "What's the current weather in Lyon and in Porto?", ["get_weather"],
     [_c("get_weather", {"city": "Lyon"}), _c("get_weather", {"city": "Porto"})])
_add("parallel", "Get me the share prices of ABCD, EFGH and IJKL.", ["get_stock_price"],
     [_c("get_stock_price", {"ticker": "ABCD"}), _c("get_stock_price", {"ticker": "EFGH"}),
      _c("get_stock_price", {"ticker": "IJKL"})])
_add("parallel", "Read both README.md and CHANGELOG.md.", ["read_file", "write_file"],
     [_c("read_file", {"path": "README.md"}), _c("read_file", {"path": "CHANGELOG.md"})])
_add("parallel", "Track orders B-100 and B-101.", ["track_order", "search_products"],
     [_c("track_order", {"order_id": "B-100"}), _c("track_order", {"order_id": "B-101"})])
_add("parallel", "Turn off the lights in the kitchen and the bedroom.", ["set_light", "lock_door"],
     [_c("set_light", {"room": "kitchen", "on": False}), _c("set_light", {"room": "bedroom", "on": False})])
_add("parallel", "What's the weather in Cork, and what's the ABCD share price?",
     ["get_weather", "get_stock_price", "find_places"],
     [_c("get_weather", {"city": "Cork"}), _c("get_stock_price", {"ticker": "ABCD"})])
_add("parallel", "Describe the tables orders, customers and products.", ["get_table_schema", "run_sql"],
     [_c("get_table_schema", {"table": "orders"}), _c("get_table_schema", {"table": "customers"}),
      _c("get_table_schema", {"table": "products"})])
_add("parallel", "Fetch tickets OPS-1 and OPS-2.", ["get_ticket", "close_ticket"],
     [_c("get_ticket", {"key": "OPS-1"}), _c("get_ticket", {"key": "OPS-2"})])
_add("parallel", "Show my balances for savings and current accounts.", ["get_account_balance", "transfer_money"],
     [_c("get_account_balance", {"account": "savings"}), _c("get_account_balance", {"account": "current"})])
_add("parallel", "Convert 100 USD to EUR and 100 USD to CHF.", ["convert_currency"],
     [_c("convert_currency", {"amount": 100, "from_currency": "USD", "to_currency": "EUR"}),
      _c("convert_currency", {"amount": 100, "from_currency": "USD", "to_currency": "CHF"})])
_add("parallel", "Set the living room to 22 degrees and the bedroom to 18 degrees.", ["set_thermostat"],
     [_c("set_thermostat", {"room": "living room", "temperature": 22}),
      _c("set_thermostat", {"room": "bedroom", "temperature": 18})])
_add("parallel", "Lock the front door and the back door.", ["lock_door", "set_light"],
     [_c("lock_door", {"door": "front", "locked": True}, ["locked"]),
      _c("lock_door", {"door": "back", "locked": True}, ["locked"])])
_add("parallel", "Give me 7-day forecasts for Gdansk and Split.", ["get_forecast", "get_weather"],
     [_c("get_forecast", {"city": "Gdansk", "days": 7}), _c("get_forecast", {"city": "Split", "days": 7})])
_add("parallel", "List my events on 2027-04-01 and on 2027-04-02.", ["list_events", "create_event"],
     [_c("list_events", {"date": "2027-04-01"}), _c("list_events", {"date": "2027-04-02"})])
_add("parallel", "Show the last 3 commits on main and on develop.", ["git_log", "git_diff"],
     [_c("git_log", {"branch": "main", "limit": 3}), _c("git_log", {"branch": "develop", "limit": 3})])
_add("parallel", "Convert 10 kg to lb and 5 l to gal.", ["convert_units", "calculate"],
     [_c("convert_units", {"value": 10, "from_unit": "kg", "to_unit": "lb"}),
      _c("convert_units", {"value": 5, "from_unit": "l", "to_unit": "gal"})])
_add("parallel", "Delete the files a.tmp and b.tmp.", ["delete_file", "list_directory"],
     [_c("delete_file", {"path": "a.tmp"}), _c("delete_file", {"path": "b.tmp"})])
_add("parallel", "What's the weather in Turku, and set a reminder in 30 minutes to 'water the plants'.",
     ["get_weather", "set_reminder"],
     [_c("get_weather", {"city": "Turku"}),
      _c("set_reminder", {"text": "water the plants", "minutes_from_now": 30}, ["minutes_from_now"])])
_add("parallel", "Track order C-55 and also search the shop for 'desk lamp'.",
     ["track_order", "search_products", "add_to_cart"],
     [_c("track_order", {"order_id": "C-55"}), _c("search_products", {"query": "desk lamp"}, [])])
_add("parallel", "Play classical music on the kitchen speaker and turn the kitchen light on.",
     ["play_music", "set_light"],
     [_c("play_music", {"query": "classical", "speaker": "kitchen"}, ["query"]),
      _c("set_light", {"room": "kitchen", "on": True})])

# ---- none: tools offered, none should be called --------------------------------------------
_add("none", "Hi! How are you today?", ["get_weather", "send_email"],
     reply="I'm doing well, thank you. How can I help you today?")
_add("none", "What is the capital of France?", ["get_weather", "find_places"],
     reply="The capital of France is Paris.")
_add("none", "What is 7 times 8?", ["get_stock_price", "track_order"],
     reply="7 times 8 is 56.")
_add("none", "Thanks, that's all I needed.", ["send_email", "create_event"],
     reply="You're welcome. Have a good day.")
_add("none", "Write a haiku about autumn leaves.", ["read_file", "write_file"],
     reply="Red leaves drift and fall,\nwhispering to the cold ground,\nautumn says goodbye.")
_add("none", "Explain in one sentence what a hash table is.", ["run_sql", "get_table_schema"],
     reply="A hash table stores key-value pairs and uses a hash of each key to find its slot quickly.")
_add("none", "How many days are there in a leap year?", ["list_events", "set_reminder"],
     reply="A leap year has 366 days.")
_add("none", "Translate 'good morning' into Spanish. Just answer directly.", ["get_weather", "track_order"],
     reply="Buenos días.")
_add("none", "What does HTTP status code 404 mean?", ["git_log", "git_diff"],
     reply="404 means Not Found: the server could not find the requested resource.")
_add("none", "Tell me a short joke.", ["set_light", "set_thermostat"],
     reply="Why did the scarecrow win an award? Because he was outstanding in his field.")
_add("none", "What's the difference between a list and a tuple in Python?", ["search_products", "add_to_cart"],
     reply="A list is mutable and a tuple is immutable; otherwise both are ordered sequences.")
_add("none", "Spell the word 'necessary' backwards.", ["convert_units", "get_forecast"],
     reply="yrassecen")
_add("none", "Can you recommend a good way to remember to drink more water? Just give advice.",
     ["get_stock_price", "git_create_branch"],
     reply="Keep a bottle within reach and drink a glass with every meal.")
_add("none", "Who wrote 'Romeo and Juliet'?", ["search_email", "read_file"],
     reply="William Shakespeare wrote Romeo and Juliet.")
_add("none", "Is 97 a prime number?", ["get_ticket", "create_ticket"],
     reply="Yes, 97 is a prime number.")
_add("none", "Summarise this sentence in five words: 'The committee met on Tuesday and agreed to postpone "
     "the vote on the new parking rules until next month.'", ["send_email", "create_event"],
     reply="Parking rules vote postponed again.")
_add("none", "What colour do you get by mixing blue and yellow paint?", ["set_light", "play_music"],
     reply="Mixing blue and yellow paint gives green.")
_add("none", "Good night!", ["lock_door", "set_light"],
     reply="Good night, sleep well.")
_add("none", "What is the boiling point of water at sea level in Celsius?", ["get_weather", "convert_currency"],
     reply="Water boils at 100 degrees Celsius at sea level.")
_add("none", "Rewrite 'i has went to the shop' in correct English.", ["search_products", "track_order"],
     reply="I went to the shop.")

# ---- nested: object and array-of-object arguments ----------------------------------------
_add("nested", "Create an invoice for customer 48213 in GBP: 3 of SKU A-100 at 19.50 each and 1 of SKU B-220 "
     "at 240.00, due in 30 days.", ["create_invoice"],
     [_c("create_invoice", {"customer_id": 48213, "currency": "GBP", "due_days": 30, "lines": [
         {"sku": "A-100", "quantity": 3, "unit_price": 19.5}, {"sku": "B-220", "quantity": 1, "unit_price": 240.0}]})])
_add("nested", "Invoice customer 1007 in EUR for 10 of SKU W-1 at 2.25 each.", ["create_invoice", "send_email"],
     [_c("create_invoice", {"customer_id": 1007, "currency": "EUR",
                            "lines": [{"sku": "W-1", "quantity": 10, "unit_price": 2.25}]})])
_add("nested", "Order 2 of product P-1 and 1 of product P-9, delivered to 12 Harbour Road, Cork, T12 X4Y5, Ireland.",
     ["place_order", "track_order"],
     [_c("place_order", {"items": [{"product_id": "P-1", "quantity": 2}, {"product_id": "P-9", "quantity": 1}],
                         "address": {"street": "12 Harbour Road", "city": "Cork", "postcode": "T12 X4Y5",
                                     "country": "Ireland"}})])
_add("nested", "Order 5 of product M-300 to 4 Rue des Lilas, Lyon, 69003, France.", ["place_order"],
     [_c("place_order", {"items": [{"product_id": "M-300", "quantity": 5}],
                         "address": {"street": "4 Rue des Lilas", "city": "Lyon", "postcode": "69003",
                                     "country": "France"}})])
_add("nested", "Create user 'mkovac' for Mira Kovac, email mira.kovac@example.com, age 34, with the editor role.",
     ["create_user"],
     [_c("create_user", {"username": "mkovac",
                         "profile": {"full_name": "Mira Kovac", "email": "mira.kovac@example.com", "age": 34},
                         "roles": ["editor"]})])
_add("nested", "Make an account 'tbrandt' for Tomas Brandt (tomas.brandt@example.org) with viewer and admin roles.",
     ["create_user", "send_email"],
     [_c("create_user", {"username": "tbrandt",
                         "profile": {"full_name": "Tomas Brandt", "email": "tomas.brandt@example.org"},
                         "roles": ["viewer", "admin"]})])
_add("nested", "Create an automation called 'evening porch' that turns the porch light on at sunset.",
     ["create_automation", "set_light"],
     [_c("create_automation", {"name": "evening porch", "trigger": {"type": "sunset"},
                               "actions": [{"device": "porch light", "command": "on"}]}, ["name", "trigger"])])
_add("nested", "Create an automation named 'lights out' that at 23:30 turns off the kitchen light and the hall "
     "light.", ["create_automation"],
     [_c("create_automation", {"name": "lights out", "trigger": {"type": "time", "time": "23:30"},
                               "actions": [{"device": "kitchen light", "command": "off"},
                                           {"device": "hall light", "command": "off"}]}, ["name", "trigger"])])
_add("nested", "Create a survey titled 'Canteen feedback' with two questions: 'Was the food warm?' (yes/no) and "
     "'Rate the service' (rating).", ["create_survey"],
     [_c("create_survey", {"title": "Canteen feedback", "questions": [
         {"text": "Was the food warm?", "kind": "yes_no"}, {"text": "Rate the service", "kind": "rating"}]})])
_add("nested", "Make a survey 'Onboarding' with one free-text question: 'What was confusing?'",
     ["create_survey", "send_email"],
     [_c("create_survey", {"title": "Onboarding",
                           "questions": [{"text": "What was confusing?", "kind": "free_text"}]})])
_add("nested", "Plan a route starting in Graz, stopping 15 minutes in Leibnitz and then 30 minutes in Maribor, "
     "avoiding tolls.", ["plan_route", "get_directions"],
     [_c("plan_route", {"start": "Graz", "avoid_tolls": True, "stops": [
         {"place": "Leibnitz", "wait_minutes": 15}, {"place": "Maribor", "wait_minutes": 30}]})])
_add("nested", "Plan a drive from Bergen with one stop at Voss for 60 minutes.", ["plan_route"],
     [_c("plan_route", {"start": "Bergen", "stops": [{"place": "Voss", "wait_minutes": 60}]})])
_add("nested", "Create a table 'sensors' with columns id (integer, not null), label (text, nullable) and "
     "installed (date, not null).", ["create_db_table", "run_sql"],
     [_c("create_db_table", {"table": "sensors", "columns": [
         {"name": "id", "type": "integer", "nullable": False},
         {"name": "label", "type": "text", "nullable": True},
         {"name": "installed", "type": "date", "nullable": False}]})])
_add("nested", "Create table 'prices' with columns sku (text, not null) and amount (real, not null).",
     ["create_db_table"],
     [_c("create_db_table", {"table": "prices", "columns": [
         {"name": "sku", "type": "text", "nullable": False},
         {"name": "amount", "type": "real", "nullable": False}]})])
_add("nested", "Send an email to ana@example.com and li@example.com, cc boss@example.com, subject 'Standup moved', "
     "body 'Standup is at 10:00 tomorrow.'", ["send_email", "create_event"],
     [_c("send_email", {"to": ["ana@example.com", "li@example.com"], "cc": ["boss@example.com"],
                        "subject": "Standup moved", "body": "Standup is at 10:00 tomorrow."},
         ["to", "cc", "subject"])])

# ---- enum: wording maps to exactly one enum value -----------------------------------------
_add("enum", "Set the log level of the billing service to debug.", ["set_log_level"],
     [_c("set_log_level", {"service": "billing", "level": "debug"})])
_add("enum", "Only show errors from the auth service: set its log level to error.", ["set_log_level", "get_ticket"],
     [_c("set_log_level", {"service": "auth", "level": "error"})])
_add("enum", "Translate 'Where is the station?' into German.", ["translate_text"],
     [_c("translate_text", {"text": "Where is the station?", "target_language": "german"})])
_add("enum", "Translate 'Thank you very much' into Portuguese.", ["translate_text", "send_email"],
     [_c("translate_text", {"text": "Thank you very much", "target_language": "portuguese"})])
_add("enum", "Put the bedroom fan on high.", ["set_fan_speed", "set_light"],
     [_c("set_fan_speed", {"room": "bedroom", "speed": "high"})])
_add("enum", "Turn the study fan off.", ["set_fan_speed", "set_thermostat"],
     [_c("set_fan_speed", {"room": "study", "speed": "off"})])
_add("enum", "Export report R-2024-07 as a PDF.", ["export_report", "read_file"],
     [_c("export_report", {"report_id": "R-2024-07", "format": "pdf"})])
_add("enum", "Export report sales-q3 as an Excel spreadsheet (xlsx).", ["export_report"],
     [_c("export_report", {"report_id": "sales-q3", "format": "xlsx"})])
_add("enum", "Mark order D-901 as shipped.", ["set_order_status", "track_order"],
     [_c("set_order_status", {"order_id": "D-901", "status": "shipped"})])
_add("enum", "Cancel order D-455.", ["set_order_status", "add_to_cart"],
     [_c("set_order_status", {"order_id": "D-455", "status": "cancelled"})])
_add("enum", "Back up the inventory database every week and keep 4 copies.", ["schedule_backup"],
     [_c("schedule_backup", {"database": "inventory", "frequency": "weekly", "retain_copies": 4})])
_add("enum", "Search flights from LHR to CDG on 2027-06-03 for 2 passengers in business class.",
     ["search_flights", "book_hotel"],
     [_c("search_flights", {"origin": "LHR", "destination": "CDG", "date": "2027-06-03", "passengers": 2,
                            "cabin": "business"})])
_add("enum", "Sort the 'downloads' view by size, largest first (descending).", ["set_sort_order"],
     [_c("set_sort_order", {"view": "downloads", "field": "size", "direction": "descending"})])
_add("enum", "Open a ticket titled 'Login page down' with description 'Users get a 500 error on /login.' at "
     "urgent priority.", ["create_ticket", "get_ticket"],
     [_c("create_ticket", {"title": "Login page down", "description": "Users get a 500 error on /login.",
                           "priority": "urgent"}, ["priority"])])
_add("enum", "Close ticket OPS-77 as a duplicate.", ["close_ticket", "get_ticket", "create_ticket"],
     [_c("close_ticket", {"key": "OPS-77", "resolution": "duplicate"})])
