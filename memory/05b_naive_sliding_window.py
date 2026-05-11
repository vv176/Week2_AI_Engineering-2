"""
Script 5b: The Naive Sliding Window Bug — Why You Can't Blindly Slice

Script 05 uses memory-as-a-tool with an agentic loop. The agent calls
save_memory, search_memory, etc. via OpenAI tool calls.

But there's a subtle problem with context window management.

In a normal chatbot (no tools), the message history looks clean:
    [system, user, assistant, user, assistant, user, assistant]

You can safely slice: messages = [system] + messages[-6:]
Every message is independent — no message depends on a previous one.

In an AGENTIC loop with tool calls, the history looks like this:
    [system, user, assistant(tool_calls), tool_result, tool_result,
     assistant(reply), user, assistant, user, ...]

The OpenAI API enforces a rule:
    "Messages with role 'tool' must be a response to a preceding
     message with 'tool_calls'."

If your sliding window cuts BETWEEN the assistant(tool_calls) and its
tool_result messages, you get an instant 400 error. The tool results
are orphaned — they reference tool_call_ids that no longer exist in
the context.

This script demonstrates the bug. Run it, chat for 5-6 turns (make
sure at least one triggers a tool call), and watch it crash.

Script 05 fixes this with a safe sliding window that only cuts at
user message boundaries.

Dependencies:
    pip install openai python-dotenv numpy

Run:
    python 05b_naive_sliding_window.py
"""

import os
import json
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ═══════════════════════════════════════════════════════════════
# MEMORY STORE (same as script 05)
# ═══════════════════════════════════════════════════════════════

class MemoryStore:
    def __init__(self):
        self.memories = []  # [{"fact": str, "embedding": list}]

    def save(self, fact):
        embedding = get_embedding(fact)
        for m in self.memories:
            sim = cosine_sim(embedding, m["embedding"])
            if sim > 0.92:
                return f"Already know this: '{m['fact']}'"
        self.memories.append({"fact": fact, "embedding": embedding})
        return f"Saved: '{fact}'"

    def search(self, query, top_k=5):
        if not self.memories:
            return "No memories stored yet."
        query_emb = get_embedding(query)
        scored = []
        for m in self.memories:
            sim = cosine_sim(query_emb, m["embedding"])
            if sim > 0.25:
                scored.append((m["fact"], sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        if not scored:
            return "No relevant memories found."
        results = scored[:top_k]
        return "\n".join(f"- {fact} (relevance: {sim:.2f})" for fact, sim in results)

    def update(self, old_fact, new_fact):
        old_emb = get_embedding(old_fact)
        best_idx, best_sim = -1, 0
        for i, m in enumerate(self.memories):
            sim = cosine_sim(old_emb, m["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        if best_idx == -1 or best_sim < 0.5:
            return f"Could not find a memory matching: '{old_fact}'"
        old_text = self.memories[best_idx]["fact"]
        self.memories[best_idx] = {"fact": new_fact, "embedding": get_embedding(new_fact)}
        return f"Updated: '{old_text}' -> '{new_fact}'"

    def forget(self, fact):
        fact_emb = get_embedding(fact)
        best_idx, best_sim = -1, 0
        for i, m in enumerate(self.memories):
            sim = cosine_sim(fact_emb, m["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        if best_idx == -1 or best_sim < 0.5:
            return f"No memory found matching: '{fact}'"
        removed = self.memories.pop(best_idx)
        return f"Forgot: '{removed['fact']}'"

    def list_all(self):
        if not self.memories:
            return "No memories stored."
        return "\n".join(f"- {m['fact']}" for m in self.memories)


def get_embedding(text):
    response = client.embeddings.create(model=EMBED_MODEL, input=text)
    return response.data[0].embedding


def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ═══════════════════════════════════════════════════════════════
# TOOL DEFINITIONS (same as script 05)
# ═══════════════════════════════════════════════════════════════

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": "Save an important fact about the user for future reference. "
                           "Use this when the user shares personal information, preferences, "
                           "plans, or constraints that might be useful later. Store atomic facts, "
                           "not entire conversations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": "The atomic fact to remember, e.g. 'User is allergic to peanuts'"
                    }
                },
                "required": ["fact"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": "Search your memories about the user. Use this when you need to "
                           "recall something the user told you before — their preferences, "
                           "personal details, past plans, dietary restrictions, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for, e.g. 'dietary restrictions' or 'work info'"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_memory",
            "description": "Update an existing memory when the user corrects or changes "
                           "a previously stated fact. Use this when a fact has CHANGED, "
                           "not when you're learning something new (use save_memory for that).",
            "parameters": {
                "type": "object",
                "properties": {
                    "old_fact": {
                        "type": "string",
                        "description": "The outdated fact to replace"
                    },
                    "new_fact": {
                        "type": "string",
                        "description": "The corrected/updated fact"
                    }
                },
                "required": ["old_fact", "new_fact"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "forget_memory",
            "description": "Remove a memory that is no longer relevant or that the user "
                           "asks you to forget. Use sparingly.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": "The fact to forget"
                    }
                },
                "required": ["fact"]
            }
        }
    }
]


# ═══════════════════════════════════════════════════════════════
# TOOL EXECUTOR
# ═══════════════════════════════════════════════════════════════

store = MemoryStore()


def execute_tool(name, args):
    """Execute a memory tool and return the result."""
    if name == "save_memory":
        return store.save(args["fact"])
    elif name == "search_memory":
        return store.search(args["query"])
    elif name == "update_memory":
        return store.update(args["old_fact"], args["new_fact"])
    elif name == "forget_memory":
        return store.forget(args["fact"])
    else:
        return f"Unknown tool: {name}"


# ═══════════════════════════════════════════════════════════════
# THE AGENT LOOP — WITH THE NAIVE (BROKEN) SLIDING WINDOW
# ═══════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are a helpful personal assistant with a memory system.

You have 4 memory tools:
- save_memory: Store important facts about the user (preferences, personal info, plans)
- search_memory: Look up what you know about the user
- update_memory: Correct an outdated fact
- forget_memory: Remove a memory (if user asks, or it's no longer relevant)

GUIDELINES:
- When the user shares personal facts, SAVE them proactively
- When the user asks something that might relate to their past info, SEARCH first
- When the user corrects a fact, UPDATE the old memory (don't just save a new one)
- Be selective — don't save trivial conversation filler
- You can use multiple tools in one turn if needed (e.g., search then save)
- Never mention the tools by name to the user. Act naturally.
"""

print("=" * 65)
print("NAIVE SLIDING WINDOW — This Will Crash!")
print("=" * 65)

print("""
  This is the BROKEN version of script 05.

  It uses a naive sliding window that blindly keeps the last 6 messages:
      if len(messages) > 8:
          messages = [messages[0]] + messages[-6:]

  This works fine for a normal chatbot. But in an agentic loop,
  messages include tool calls and tool results:

      [system, user, assistant(tool_calls), tool, tool, assistant,
       user, assistant, user, ...]

  The naive slice can cut BETWEEN an assistant(tool_calls) message
  and its tool results, creating orphaned tool messages.

  The OpenAI API rejects this with:
      "messages with role 'tool' must be a response to a
       preceding message with 'tool_calls'"

  Try this conversation to trigger the crash:
    1. "I'm Vivek, vegetarian, allergic to peanuts"  (triggers save_memory x3)
    2. "What's healthy for lunch?"                    (may trigger search)
    3. "Is green tea healthy?"                        (simple chat)
    4. "How about yoga?"                              (simple chat)
    5. "My week is packed with meetings"              (triggers save → CRASH)

  After the crash, run 05_memory_as_tool.py to see the fix.
""")

messages = [{"role": "system", "content": SYSTEM_PROMPT}]

while True:
    user_input = input("\n  You: ").strip()
    if not user_input:
        continue
    if user_input.lower() == "quit":
        break
    if user_input.lower() == "memories":
        print(f"\n  Raw memory store:")
        print(f"  {store.list_all()}")
        continue

    messages.append({"role": "user", "content": user_input})

    # Agent loop: keep calling LLM until it stops requesting tools
    while True:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            max_tokens=500,
        )

        choice = response.choices[0]

        if choice.finish_reason == "tool_calls" or choice.message.tool_calls:
            messages.append(choice.message)

            for tool_call in choice.message.tool_calls:
                name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)

                args_str = json.dumps(args, ensure_ascii=False)
                print(f"  [TOOL] {name}({args_str})")

                result = execute_tool(name, args)
                print(f"         -> {result}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

            continue

        else:
            reply = choice.message.content
            messages.append({"role": "assistant", "content": reply})
            print(f"  AI:  {reply}")
            break

    # ┌─────────────────────────────────────────────────────────┐
    # │  THE BUG: Naive sliding window — blind slice            │
    # │                                                         │
    # │  This treats all messages as equal. But tool messages    │
    # │  DEPEND on the assistant(tool_calls) message before      │
    # │  them. Slicing mid-group = orphaned tool results = 400.  │
    # └─────────────────────────────────────────────────────────┘
    if len(messages) > 8:
        messages = [messages[0]] + messages[-6:]

    # Debug: show what's in the window
    print(f"\n  [Window: {len(messages)} messages | roles: ", end="")
    roles = []
    for msg in messages:
        role = msg.get("role") if isinstance(msg, dict) else msg.role
        has_tc = ""
        if isinstance(msg, dict):
            has_tc = "(tc)" if msg.get("tool_calls") else ""
        else:
            has_tc = "(tc)" if getattr(msg, "tool_calls", None) else ""
        roles.append(f"{role}{has_tc}")
    print(", ".join(roles) + "]")


# ═══════════════════════════════════════════════════════════════
# THE FIX (in script 05)
# ═══════════════════════════════════════════════════════════════

print(f"""
{'='*65}
WHY IT CRASHED — AND HOW 05 FIXES IT
{'='*65}

  The naive approach:
      messages = [system] + messages[-6:]

  The problem — a single agentic turn creates MULTIPLE messages:

      Turn 1 (with tools):
        [user]                          <- 1 msg
        [assistant with tool_calls]     <- 1 msg (has tool_call_ids)
        [tool result for call 1]        <- 1 msg (references tool_call_id)
        [tool result for call 2]        <- 1 msg (references tool_call_id)
        [assistant reply]               <- 1 msg
                                        = 5 messages for ONE turn!

      Turn 2 (no tools):
        [user]                          <- 1 msg
        [assistant]                     <- 1 msg
                                        = 2 messages

  If you blindly keep the "last 6 messages", you might get:
      [system, tool_result, tool_result, assistant, user, assistant, user]
                ^^^^^^^^^   ^^^^^^^^^
                ORPHANED! Their parent assistant(tool_calls) was sliced off.

  Script 05 fixes this by cutting at USER MESSAGE BOUNDARIES:
      - Walk backwards, count user messages
      - The 3rd user message from the end = safe cut point
      - Everything from that user message onward stays intact
      - No tool results are ever orphaned

  This is a real production bug — any agent with tools + sliding window
  will hit it eventually.
""")
