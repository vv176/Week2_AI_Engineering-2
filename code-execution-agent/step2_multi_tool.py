"""
Step 2: Multi-Tool — Explore Before Executing

Step 1 had a single tool (execute_python). The agent had to guess the data
structure. Now we add two exploration tools:

  1. list_available_datasets() — see what CSV files exist
  2. read_dataset(filename, n_rows) — preview first N rows

The agent's workflow becomes:
  Question → list datasets → read relevant ones → write code → execute

This is MULTI-HOP tool calling: the agent calls tools SEQUENTIALLY,
where each call informs the next decision.

Watch the logs: the agent will call list_available_datasets first, THEN
decide which file to read, THEN write code using the actual column names.

Test queries:
  - "How many orders were placed in January 2024?"
  - "What's the average order amount?"
  - "Which city has the most restaurants?"

Dependencies:
    pip install openai e2b-code-interpreter python-dotenv

Run:
    python step2_multi_tool.py
"""

import os
import json
from openai import OpenAI
from e2b_code_interpreter import Sandbox
from dotenv import load_dotenv

load_dotenv()

MODEL = "gpt-4o-mini"
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


# ─────────────────────────────────────────────
# DATASET METADATA
# ─────────────────────────────────────────────

DATASETS = {
    "orders.csv": "Order transactions — columns: order_id, customer_id, restaurant_id, order_date, total_amount, status",
    "customers.csv": "Customer profiles — columns: customer_id, name, city, signup_date, is_premium",
    "restaurants.csv": "Restaurant info — columns: restaurant_id, name, cuisine, city, avg_rating",
    "deliveries.csv": "Delivery tracking — columns: delivery_id, order_id, rider_id, pickup_ts, dropoff_ts, distance_km",
    "riders.csv": "Delivery riders — columns: rider_id, name, vehicle_type, city, total_deliveries",
    "menu_items.csv": "Menu catalog — columns: item_id, restaurant_id, item_name, price, category",
}


# ─────────────────────────────────────────────
# E2B SANDBOX SETUP
# ─────────────────────────────────────────────

def create_sandbox():
    """Create E2B sandbox and upload all data files."""
    sandbox = Sandbox.create()

    # Upload all CSVs to the sandbox
    for filename in DATASETS:
        filepath = os.path.join(DATA_DIR, filename)
        with open(filepath, "rb") as f:
            sandbox.files.write(f"/home/user/{filename}", f.read())

    return sandbox


# ─────────────────────────────────────────────
# TOOL IMPLEMENTATIONS
# ─────────────────────────────────────────────

def list_available_datasets():
    """Return descriptions of all available datasets."""
    print("  [TOOL] list_available_datasets()")
    result = "\n".join(f"- {name}: {desc}" for name, desc in DATASETS.items())
    print(f"  [RESULT] {len(DATASETS)} datasets available")
    return result


def read_dataset(filename, n_rows=5):
    """Read first N rows of a CSV file locally for preview."""
    print(f"  [TOOL] read_dataset(\"{filename}\", n_rows={n_rows})")
    filepath = os.path.join(DATA_DIR, filename)
    if not os.path.exists(filepath):
        return f"ERROR: File '{filename}' not found"

    with open(filepath, "r") as f:
        lines = f.readlines()

    preview = "".join(lines[:n_rows + 1])  # header + n_rows
    print(f"  [RESULT] Showing {min(n_rows, len(lines)-1)} rows of {filename}")
    return preview


def execute_python(sandbox, code):
    """Execute Python code in the E2B sandbox."""
    print(f"\n  [CODE TO EXECUTE]")
    for line in code.split("\n"):
        print(f"    {line}")
    print()

    execution = sandbox.run_code(code)

    if execution.error:
        result = f"ERROR: {execution.error.name}: {execution.error.value}\n{execution.error.traceback}"
        print(f"  [RESULT] Error!\n    {execution.error.name}: {execution.error.value}")
    else:
        stdout = "\n".join(execution.logs.stdout).strip()
        result = stdout if stdout else "(no output)"
        print(f"  [RESULT] {result}")

    return result


# ─────────────────────────────────────────────
# TOOL DEFINITIONS (OpenAI format)
# ─────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_available_datasets",
            "description": "List all available CSV datasets with their column descriptions. "
                           "You can call this to understand what data is available & its schema.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_dataset",
            "description": "Preview the first N rows of a CSV dataset. "
                           "This is ONLY a preview to understand column names and data types. "
                           "Mind it that it's not the full data, so you can't use it for actual analysis. "
                           "For actual analysis, use execute_python with pd.read_csv('/home/user/<filename>').",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Name of the CSV file (e.g., 'orders.csv')"
                    },
                    "n_rows": {
                        "type": "integer",
                        "description": "Number of rows to preview (default: 5)",
                        "default": 5
                    }
                },
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "execute_python",
            "description": "Execute Python code in a sandboxed environment. "
                           "Whenever you're eready with the python code to perform the analysis, you can call this tool to execute that code. "
                           "pandas is available. ALWAYS load data using pd.read_csv('/home/user/<filename>') "
                           "to read the FULL dataset — never hardcode the preview rows. "
                           "Always use print() to output results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute. Must use print() for output."
                    }
                },
                "required": ["code"]
            }
        }
    }
]


# ─────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a data analyst for QuickBite, a food delivery startup.
You have access to following tools to answer business questions by exploring data and writing Python code.

Tools : -
1. list_available_datasets() : List all available CSV datasets with their column descriptions. You can call this to understand what data is available & its schema.
2. read_dataset() : preview the first N rows of a CSV dataset. This is ONLY a preview to understand column names and data types. Mind it that it's not the full data, so you can't use it for actual analysis. For actual analysis, use execute_python with pd.read_csv('/home/user/<filename>').
3. execute_python() : run the python code in a sandboxed environment. Whenever you're eready with the python code to perform the analysis, you can call this tool to execute that code. pandas is available. ALWAYS load data using pd.read_csv('/home/user/<filename>') to read the FULL dataset — never hardcode the preview rows. Always use print() to output results.

CRITICAL: read_dataset() only shows a preview. Your execute_python code must
ALWAYS load the full data using pd.read_csv('/home/user/<filename>').
NEVER hardcode or copy-paste the preview rows into your code.

Rules:
- Files in the sandbox are at '/home/user/<filename>'
- pandas is available — use it for data manipulation
- Use print() to output results
- After execution, explain the result in plain English
"""


# ─────────────────────────────────────────────
# TOOL EXECUTOR
# ─────────────────────────────────────────────

def execute_tool(name, args, sandbox):
    if name == "list_available_datasets":
        return list_available_datasets()
    elif name == "read_dataset":
        return read_dataset(args["filename"], args.get("n_rows", 5))
    elif name == "execute_python":
        return execute_python(sandbox, args["code"])
    else:
        return f"Unknown tool: {name}"


# ─────────────────────────────────────────────
# AGENT LOOP
# ─────────────────────────────────────────────

def run_agent(user_query, sandbox):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query}
    ]

    print(f"\n  [AGENT] Thinking...")
    tool_calls_count = 0

    while True:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            max_tokens=1500,
        )

        choice = response.choices[0]

        if choice.finish_reason == "tool_calls" or choice.message.tool_calls:
            messages.append(choice.message)

            for tool_call in choice.message.tool_calls:
                name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)
                tool_calls_count += 1

                result = execute_tool(name, args, sandbox)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

            continue

        print(f"\n  [STATS] Total tool calls: {tool_calls_count}")
        return choice.message.content


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("   STEP 2: Multi-Tool — Explore Before Executing")
    print("=" * 60)
    print("""
  Now the agent has 3 tools:
    1. list_available_datasets() — discover what data exists
    2. read_dataset(file, n) — preview columns and sample rows
    3. execute_python(code) — run analysis in sandbox

  Watch the SEQUENCE: list → read → execute.
  Each tool call informs the next decision. This is multi-hop.

  Type 'quit' to exit.
""")

    sandbox = create_sandbox()
    print("  [SANDBOX] Created + uploaded 6 CSV files\n")

    try:
        while True:
            query = input("  You: ").strip()
            if not query:
                continue
            if query.lower() == "quit":
                break

            answer = run_agent(query, sandbox)
            print(f"\n  Agent: {answer}\n")

    finally:
        sandbox.kill()
        print("\n  [SANDBOX] Closed")
