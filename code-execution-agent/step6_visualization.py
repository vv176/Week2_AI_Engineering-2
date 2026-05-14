"""
Step 6: Visualization — Agent Generates Charts

The final step. Everything from steps 1-5 plus: the agent can now
produce matplotlib charts that are saved as PNG and displayed.

New tool: execute_python_with_viz()
- Same as execute_python, but also checks for saved chart files
- Agent writes matplotlib code → chart saved to sandbox → we download it
- Chart is saved locally so you can open and view it

This completes the ChatGPT Code Interpreter experience:
  Question → Explore → Code → Execute → Chart/Table → Explain

Test queries:
  - "Plot monthly revenue trend for 2024"
  - "Show a bar chart of top 5 cuisines by number of orders"
  - "Create a pie chart of order status distribution"
  - "Plot delivery time distribution as a histogram"
  - "Compare avg order value across cities with a bar chart"

Dependencies:
    pip install openai e2b-code-interpreter python-dotenv

Run:
    python step6_visualization.py
"""

import os
import json
import base64
from openai import OpenAI
from e2b_code_interpreter import Sandbox
from dotenv import load_dotenv

load_dotenv()

MODEL = "gpt-4o-mini"
MAX_RETRIES = 3
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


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


chart_counter = 0

def execute_python_with_viz(sandbox, code):
    """Execute code that may produce a matplotlib chart.
    E2B automatically captures matplotlib output in execution.results.
    We extract the base64 PNG and save it locally."""
    global chart_counter

    # Inject plt.show() if matplotlib is used — E2B captures the display output
    if "plt." in code and "plt.show()" not in code:
        code = code.rstrip()
        code += "\nplt.tight_layout()\nplt.show()"

    print(f"\n  [CODE TO EXECUTE — with visualization]")
    for line in code.split("\n"):
        print(f"    {line}")
    print()

    execution = sandbox.run_code(code)

    if execution.error:
        error_msg = f"ERROR: {execution.error.name}: {execution.error.value}\n{execution.error.traceback}"
        print(f"  [RESULT] ERROR!")
        print(f"    {execution.error.name}: {execution.error.value}")
        return error_msg

    stdout = "\n".join(execution.logs.stdout).strip() if execution.logs.stdout else ""

    # Check execution.results for chart images (E2B captures matplotlib output)
    chart_saved = False
    for res in execution.results:
        png_data = res._repr_png_()
        if png_data:
            chart_counter += 1
            local_path = os.path.join(OUTPUT_DIR, f"chart_{chart_counter}.png")
            with open(local_path, "wb") as f:
                f.write(base64.b64decode(png_data))
            print(f"  [CHART] Saved to: {local_path}")
            chart_saved = True
            break

    if chart_saved:
        result = f"{stdout}\n\nCHART GENERATED: saved as chart_{chart_counter}.png in output/ folder"
    else:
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
            "description": "Execute Python code for data analysis (no charts). "
                           "pandas is available. ALWAYS load data using pd.read_csv('/home/user/<filename>') "
                           "to read the FULL dataset — never hardcode the preview rows. "
                           "Use print() for output.",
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
    },
    {
        "type": "function",
        "function": {
            "name": "execute_python_with_viz",
            "description": "Execute Python code that generates a matplotlib visualization. "
                           "Use this when the user asks for a chart, plot, or graph. "
                           "matplotlib and seaborn are available. "
                           "Use plt.figure() and standard matplotlib plotting. "
                           "Call plt.show() at the end to display the chart. "
                           "The chart will be automatically captured and saved. "
                           "Also print() any numerical results alongside the chart.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code with matplotlib plotting. Do NOT call plt.show()."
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

SYSTEM_PROMPT = """You are a senior data analyst for QuickBite, a food delivery startup.
You answer business questions with data analysis AND visualizations.

Your tools:
1. list_available_datasets() — discover available data
2. read_dataset(file, n) — preview column names and types (use parallel for multiple)
3. execute_python(code) — run analysis code (numbers, tables)
4. execute_python_with_viz(code) — run code that creates a chart

CRITICAL: read_dataset() only shows a preview. Your code must ALWAYS load the
full data using pd.read_csv('/home/user/<filename>'). NEVER hardcode or
copy-paste the preview rows into your code.

WHEN TO USE WHICH:
- If the user asks for numbers/facts → use execute_python
- If the user asks for a chart/plot/visualization → use execute_python_with_viz
- If the user asks a question that would benefit from a visual → offer a chart

VISUALIZATION RULES:
- Use matplotlib (import matplotlib.pyplot as plt)
- Use seaborn for prettier plots when appropriate
- Call plt.show() at the end to render the chart
- Add clear titles, axis labels, and legends
- Use a clean style (plt.style.use('seaborn-v0_8-whitegrid') or similar)

MULTI-STEP ANALYSIS:
For complex questions, break into steps:
- Step 1: Explore data
- Step 2: Compute metrics
- Step 3: Visualize results

SELF-CORRECTION:
If code errors, read the traceback, fix, and retry (max 3 attempts).

Rules:
- Files at '/home/user/<filename>'
- pandas, matplotlib, seaborn, numpy all available
- Use print() for all text output
- After the chart, explain what it shows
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
    elif name == "execute_python_with_viz":
        return execute_python_with_viz(sandbox, args["code"])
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
    total_tool_calls = 0
    execution_count = 0
    total_errors = 0
    consecutive_errors = 0
    charts_generated = 0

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

                if name in ("execute_python", "execute_python_with_viz"):
                    execution_count += 1
                    print(f"  [EXECUTION HOP #{execution_count}]")

                result = execute_tool(name, args, sandbox)

                if name in ("execute_python", "execute_python_with_viz"):
                    if result.startswith("ERROR"):
                        consecutive_errors += 1
                        total_errors += 1
                        print(f"  [RETRY] Consecutive errors: {consecutive_errors}/{MAX_RETRIES}")
                        if consecutive_errors >= MAX_RETRIES:
                            result = "MAX RETRIES REACHED. Summarize what you've found so far."
                    else:
                        consecutive_errors = 0

                if "CHART GENERATED" in result:
                    charts_generated += 1

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

            continue

        # Final response
        print(f"\n  [STATS] Tool calls: {total_tool_calls} | Executions: {execution_count} | Errors: {total_errors} | Charts: {charts_generated}")
        return choice.message.content


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("   STEP 6: Visualization — Agent Generates Charts")
    print("=" * 60)
    print(f"""
  The FULL Code Interpreter experience. Everything from steps 1-5 PLUS
  the agent can now create matplotlib charts.

  Charts are saved to: {OUTPUT_DIR}/

  All patterns combined:
    - Multi-tool (explore → analyze → visualize)
    - Parallel reads (multiple datasets at once)
    - Self-correction (fix errors, retry)
    - Multi-hop execution (step-by-step analysis)
    - Visualization (charts saved as PNG)

  Try:
    - "Plot monthly revenue trend for 2024"
    - "Bar chart of top 5 cuisines by order count"
    - "Pie chart of order status distribution"
    - "Histogram of delivery times"
    - "Compare avg order value across cities"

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


# ─────────────────────────────────────────────
# WHAT WE BUILT
# ─────────────────────────────────────────────

"""
THE FULL PROGRESSION (Steps 1-6):

Step 1: Single tool (execute_python)
        → "It can run code!"

Step 2: Multi-tool (list + read + execute)
        → "It explores data before coding!"

Step 3: Parallel tool calls (read multiple files at once)
        → "It reads 3 files simultaneously!"

Step 4: Self-correction (error → fix → retry)
        → "It fixed its own bug!"

Step 5: Multi-hop execution (code → result → code → result)
        → "It reasons in steps, building on each result!"

Step 6: Visualization (code → chart)
        → "It drew a graph from my English question!"


THIS IS HOW THE FOLLOWING PRODUCTS WORK:

  ChatGPT Code Interpreter / Advanced Data Analysis:
    - Steps 1-6 (all of the above) + file upload + GPT-4

  Devin / Cursor / Windsurf:
    - Steps 4-5 (self-correction + multi-hop) + file system tools

  Perplexity / Gemini Deep Research:
    - Step 5 (multi-hop) + web search tools instead of code execution

  Any "AI Data Analyst" product:
    - Steps 2-6 + database query tools instead of pandas


WHAT'S LEFT FOR PRODUCTION:

  1. Timeout handling — what if code runs forever?
  2. Output size limits — what if code prints 10,000 lines?
  3. Security — sandboxing is critical (never exec on your own machine)
  4. Cost control — each tool call = tokens, each execution = compute
  5. Streaming — show the user what's happening in real-time
  6. Memory — remember past analyses for follow-up questions
"""
