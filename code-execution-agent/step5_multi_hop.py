"""
Step 5: Multi-Hop Execution — Chain of Reasoning

Previous steps: agent executes code ONCE and responds.
This step: the agent executes code MULTIPLE TIMES, where each execution's
output informs the NEXT piece of code it writes.

This is multi-hop EXECUTION (not just multi-hop tool calling).
The agent reasons in steps:
  Step 1: "Let me find who the top customer is" → executes → gets C042
  Step 2: "Now let me find C042's order history" → executes → gets restaurant list
  Step 3: "Let me count cuisines from those restaurants" → executes → gets answer

Each code execution builds on the previous result. The LLM uses the
OUTPUT of step N as INPUT context for writing step N+1's code.

Test queries:
  - "Who is our most valuable customer and what's their favorite cuisine?"
  - "Find the restaurant with most cancelled orders and check its avg rating"
  - "Which city has the slowest avg delivery? What cuisines are popular there?"

Dependencies:
    pip install openai e2b-code-interpreter python-dotenv

Run:
    python step5_multi_hop.py
"""

import os
import json
from openai import OpenAI
from e2b_code_interpreter import Sandbox
from dotenv import load_dotenv

load_dotenv()

MODEL = "gpt-4o-mini"
MAX_RETRIES = 3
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
    sandbox = Sandbox.create()
    for filename in DATASETS:
        filepath = os.path.join(DATA_DIR, filename)
        with open(filepath, "rb") as f:
            sandbox.files.write(f"/home/user/{filename}", f.read())
    return sandbox


# ─────────────────────────────────────────────
# TOOL IMPLEMENTATIONS
# ─────────────────────────────────────────────

def list_available_datasets():
    print("  [TOOL] list_available_datasets()")
    result = "\n".join(f"- {name}: {desc}" for name, desc in DATASETS.items())
    print(f"  [RESULT] {len(DATASETS)} datasets available")
    return result


def read_dataset(filename, n_rows=5):
    print(f"  [TOOL] read_dataset(\"{filename}\", n_rows={n_rows})")
    filepath = os.path.join(DATA_DIR, filename)
    if not os.path.exists(filepath):
        return f"ERROR: File '{filename}' not found"
    with open(filepath, "r") as f:
        lines = f.readlines()
    preview = "".join(lines[:n_rows + 1])
    print(f"  [RESULT] Showing {min(n_rows, len(lines)-1)} rows of {filename}")
    return preview


def execute_python(sandbox, code):
    print(f"\n  [CODE TO EXECUTE]")
    for line in code.split("\n"):
        print(f"    {line}")
    print()

    execution = sandbox.run_code(code)
    if execution.error:
        error_msg = f"ERROR: {execution.error.name}: {execution.error.value}\n{execution.error.traceback}"
        print(f"  [RESULT] ERROR!")
        print(f"    {execution.error.name}: {execution.error.value}")
        return error_msg
    else:
        stdout = "\n".join(execution.logs.stdout).strip()
        result = stdout if stdout else "(no output)"
        print(f"  [RESULT] {result}")
        return result


# ─────────────────────────────────────────────
# TOOL DEFINITIONS
# ─────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_available_datasets",
            "description": "List all available CSV datasets with their column descriptions.",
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
                           "Do NOT use this preview data in your code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Name of the CSV file"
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
                           "If the code errors, you will see the full traceback. "
                           "You can then fix the code and try again. "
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
# SYSTEM PROMPT — encourages multi-step execution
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

MULTI-STEP EXECUTION:
For complex questions, DO NOT try to cram everything into one code block.
Break it into clear steps:
  - Step 1: Load and explore relevant data
  - Step 2: Compute intermediate results (aggregations, joins, filters)
  - Step 3: Derive the final answer from intermediate results

Print intermediate results so you can verify each step before proceeding.

SELF-CORRECTION:
If code errors, read the traceback, check column names with read_dataset(),
fix the code, and retry. Max 3 execution attempts total.

Rules:
- Files in the sandbox are at '/home/user/<filename>'
- pandas is available
- Use print() for ALL outputs (intermediate AND final)
- Explain your reasoning between steps
- After all steps complete, give a clear final answer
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
# AGENT LOOP — tracks execution hops
# ─────────────────────────────────────────────

def run_agent(user_query, sandbox):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query}
    ]

    print(f"\n  [AGENT] Thinking...")
    total_tool_calls = 0
    execution_count = 0
    total_errors = 0
    consecutive_errors = 0

    while True:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            max_tokens=2000,
        )

        choice = response.choices[0]

        if choice.finish_reason == "tool_calls" or choice.message.tool_calls:
            messages.append(choice.message)

            num_calls = len(choice.message.tool_calls)
            if num_calls > 1:
                print(f"\n  [PARALLEL] {num_calls} tool calls in ONE turn!")

            for tool_call in choice.message.tool_calls:
                name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)
                total_tool_calls += 1

                if name == "execute_python":
                    execution_count += 1
                    print(f"  [EXECUTION HOP #{execution_count}]")

                result = execute_tool(name, args, sandbox)

                # Track CONSECUTIVE errors for self-correction
                if name == "execute_python":
                    if result.startswith("ERROR"):
                        consecutive_errors += 1
                        total_errors += 1
                        print(f"  [RETRY] Consecutive errors: {consecutive_errors}/{MAX_RETRIES}")
                        if consecutive_errors >= MAX_RETRIES:
                            result = "MAX RETRIES REACHED. Summarize what you've found so far."
                    else:
                        consecutive_errors = 0  # Reset on success

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

            continue

        # Final response
        successful_hops = execution_count - total_errors
        print(f"\n  [STATS] Tool calls: {total_tool_calls} | Execution hops: {execution_count} | Errors: {total_errors} | Successful hops: {successful_hops}")
        return choice.message.content


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("   STEP 5: Multi-Hop Execution — Chain of Reasoning")
    print("=" * 60)
    print("""
  The agent now executes code MULTIPLE times in sequence.
  Each execution's output feeds the next piece of code.

  This is the full "Code Interpreter" pattern:
    Think → Code → Execute → Read output → Think → Code → Execute → ...

  Try complex queries that need multiple steps:
    - "Who's our most valuable customer & their favorite cuisine?"
    - "Find the restaurant with most cancellations and its avg rating"
    - "Which city has slowest delivery? What cuisines are popular there?"

  Watch [EXECUTION HOP #N] — each hop is a separate reasoning step.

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
