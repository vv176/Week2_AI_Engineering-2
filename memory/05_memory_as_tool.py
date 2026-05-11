"""
Script 5: Memory as a Tool — Hybrid (Auto-Retrieve + Agent-Controlled Storage)

In scripts 03 and 04, memory was FULLY PASSIVE:
  - Every turn, extract facts automatically
  - Store everything the LLM finds interesting
  - Retrieve on every query

The pure tool-based approach (giving the agent save/search/update/forget
tools and letting it decide everything) sounds elegant but has a fatal flaw:

  THE AGENT DOESN'T ALWAYS KNOW WHEN TO SEARCH.

  Example: user says "I'm busy next week." Agent saves it.
  Later: "Should I schedule my visa appointment for next week?"
  Agent goes straight to answering — it doesn't think to search for
  schedule-related memories. The relevant fact exists but is never retrieved.

  This is exactly the "memory retrieved but not used" problem from script 04,
  except worse — here the memory isn't even RETRIEVED.

The fix: HYBRID approach — retrieve automatically, store intentionally.
  - RETRIEVAL is automatic: every turn, we search the memory store and
    inject relevant facts into the system prompt (like Mem0/passive)
  - STORAGE is agent-controlled: the agent decides what to save, update,
    or forget via tool calls (like Letta/MemGPT)

This is what production systems actually do:
  - ChatGPT: auto-retrieves memories, agent decides "Memory updated"
  - Claude: auto-loads CLAUDE.md, agent writes memory files on demand
  - Letta/MemGPT: core memory (always visible) + archival (agent searches)

This script builds an agent with 3 storage tools + automatic retrieval:
  Tools (agent-controlled):
    1. save_memory(fact)         — store a new fact
    2. update_memory(old, new)   — replace an outdated fact
    3. forget_memory(fact)       — delete a memory
  Automatic (every turn):
    4. search is done BEFORE the LLM call, results injected into prompt

Dependencies:
    pip install openai python-dotenv numpy

Run:
    python 05_memory_as_tool.py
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
# MEMORY STORE (same as script 03, simplified)
# ═══════════════════════════════════════════════════════════════

class MemoryStore:
    def __init__(self):
        self.memories = []  # [{"fact": str, "embedding": list}]

    def save(self, fact):
        embedding = get_embedding(fact)
        # Simple dedup — don't store if very similar fact exists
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
        # Find and replace the closest matching memory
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
        return f"Updated: '{old_text}' → '{new_fact}'"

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
# TOOL DEFINITIONS — Memory operations as OpenAI function tools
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
    # search_memory REMOVED — retrieval is now automatic (hybrid approach).
    # The agent no longer decides when to search. Every turn, we search
    # the memory store and inject relevant facts into the system prompt.
    # This prevents the "agent forgot to search" failure mode.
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
    elif name == "update_memory":
        return store.update(args["old_fact"], args["new_fact"])
    elif name == "forget_memory":
        return store.forget(args["fact"])
    else:
        return f"Unknown tool: {name}"


# ═══════════════════════════════════════════════════════════════
# THE AGENT LOOP
# ═══════════════════════════════════════════════════════════════

SYSTEM_PROMPT_BASE = """You are a helpful personal assistant with a memory system.

You have 3 memory tools:
- save_memory: Store important facts about the user (preferences, personal info, plans)
- update_memory: Correct an outdated fact (when something CHANGED, not new info)
- forget_memory: Remove a memory (if user asks, or it's no longer relevant)

Relevant memories about the user are AUTOMATICALLY provided to you below.
You do NOT need to search — it's done for you every turn.

GUIDELINES:
- When the user shares personal facts, SAVE them proactively
- When the user corrects a fact, UPDATE the old memory (don't just save a new one)
- Be selective — don't save trivial conversation filler
- You can use multiple tools in one turn if needed
- Never mention the tools or memory system to the user. Act naturally.
- IMPORTANT: Before answering, check if the retrieved memories conflict with
  or complicate what the user is asking. If they do, flag it directly.
  Do NOT give a generic "yes" when your knowledge about the user suggests otherwise.
"""

print("=" * 65)
print("MEMORY AS A TOOL — Hybrid (Auto-Retrieve + Agent Storage)")
print("=" * 65)

print("""
  This agent uses HYBRID memory:
    - RETRIEVAL is automatic (every turn, relevant memories injected)
    - STORAGE is agent-controlled (save/update/forget via tool calls)

  Try:
    1. "I'm Vivek, I live in Delhi, and I'm allergic to shellfish"
       → Watch it SAVE multiple facts
    2. "My next week is packed with meetings"
       → Watch it SAVE the schedule constraint
    3. "What's a good recipe for dinner?"
       → Memories auto-injected — respects allergies without searching
    4. "Should I schedule my dentist for next week?"
       → Memories auto-injected — flags the busy week!
    5. "Actually I moved to Bangalore last month"
       → Watch it UPDATE the location memory
    6. "Forget that I'm allergic to shellfish, I outgrew it"
       → Watch it FORGET

  Type 'memories' to see raw memory store.
  Type 'quit' to exit.
""")

messages = [{"role": "system", "content": SYSTEM_PROMPT_BASE}]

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

    # ── HYBRID FIX: Automatic pre-search ──
    # Before the LLM sees the message, we search the memory store
    # and inject relevant facts into the system prompt. The agent
    # never needs to decide "should I search?" — it's already done.
    relevant = store.search(user_input, top_k=5)
    system_prompt = SYSTEM_PROMPT_BASE
    if relevant != "No memories stored yet." and relevant != "No relevant memories found.":
        system_prompt += f"\nRelevant memories about this user:\n{relevant}\n"
        print(f"  [AUTO-RETRIEVE] Memories injected into context:")
        for line in relevant.strip().split("\n"):
            print(f"    {line}")
    # Update the system message in-place (always index 0)
    messages[0] = {"role": "system", "content": system_prompt}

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

        # If the model wants to call tools
        if choice.finish_reason == "tool_calls" or choice.message.tool_calls:
            # Append the assistant message (with tool calls)
            messages.append(choice.message)

            # Execute each tool call
            for tool_call in choice.message.tool_calls:
                name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)

                # Log the tool call for the audience
                args_str = json.dumps(args, ensure_ascii=False)
                print(f"  [TOOL] {name}({args_str})")

                result = execute_tool(name, args)
                print(f"         → {result}")

                # Append tool result
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

            # Loop again — the model might want to call more tools or respond
            continue

        else:
            # No more tool calls — the model is responding to the user
            reply = choice.message.content
            messages.append({"role": "assistant", "content": reply})
            print(f"  AI:  {reply}")
            break

    # Sliding window: keep last 3 user turns.
    # Can't slice blindly — a tool-calling turn is: [user, assistant(tool_calls),
    # tool_result, ..., tool_result, assistant(reply)]. Cutting mid-group leaves
    # orphaned tool messages and the API rejects it.
    # Strategy: walk backwards, count user messages. The 3rd user message from
    # the end is the oldest we keep — cut everything before it.
    user_count = 0
    cut = None
    for i in range(len(messages) - 1, 0, -1):
        msg = messages[i]
        role = msg.get("role") if isinstance(msg, dict) else msg.role
        if role == "user":
            user_count += 1
            if user_count == 3:
                cut = i  # this is the 3rd-from-end user msg — keep from here
                break
    if cut and cut > 1:
        messages = [messages[0]] + messages[cut:]


# ═══════════════════════════════════════════════════════════════
# WHAT CHANGED — Passive vs Active Memory
# ═══════════════════════════════════════════════════════════════

print(f"""
{'='*65}
THREE APPROACHES TO MEMORY — And Why Hybrid Wins
{'='*65}

  1. FULLY PASSIVE (scripts 03, 04, Mem0):
     Every turn → extract facts → store everything
     Every query → retrieve automatically

     Problem: stores too much noise ("user was advised to stay hydrated")

  2. FULLY ACTIVE (pure tool approach — what we tried first):
     Agent has save/search/update/forget tools, decides everything.

     Problem: agent forgets to search! User says "busy next week",
     agent saves it. User asks "schedule appointment next week?" —
     agent answers "sure!" without searching. The fact EXISTED in
     memory but was never RETRIEVED.

  3. HYBRID (this script — retrieve automatically, store intentionally):
     Retrieval: automatic every turn (no tool needed)
     Storage: agent decides via save/update/forget tools

     This is what production systems actually do.

  ┌─────────────────────┬──────────────┬──────────────┬──────────────┐
  │                     │ Passive      │ Pure Active  │ Hybrid       │
  │                     │ (Mem0)       │ (tool-only)  │ (this script)│
  ├─────────────────────┼──────────────┼──────────────┼──────────────┤
  │ What gets stored    │ Everything   │ Agent        │ Agent        │
  │                     │ LLM extracts │ decides      │ decides      │
  ├─────────────────────┼──────────────┼──────────────┼──────────────┤
  │ When retrieval runs │ Every turn   │ Only when    │ Every turn   │
  │                     │ (automatic)  │ agent calls  │ (automatic)  │
  │                     │              │ search tool  │              │
  ├─────────────────────┼──────────────┼──────────────┼──────────────┤
  │ Storage noise       │ High         │ Low          │ Low          │
  ├─────────────────────┼──────────────┼──────────────┼──────────────┤
  │ Missed retrievals   │ None         │ YES — agent  │ None         │
  │                     │              │ forgets to   │              │
  │                     │              │ search!      │              │
  ├─────────────────────┼──────────────┼──────────────┼──────────────┤
  │ Contradiction       │ Depends on   │ Agent must   │ Agent must   │
  │ handling            │ library      │ call update  │ call update  │
  ├─────────────────────┼──────────────┼──────────────┼──────────────┤
  │ Cost per turn       │ 2+ LLM calls │ 1+ LLM call │ 1 embedding  │
  │ (memory ops)        │ (extract +   │ (only when   │ + 1 LLM call │
  │                     │ classify)    │ agent acts)  │ (when agent  │
  │                     │              │              │ stores)      │
  └─────────────────────┴──────────────┴──────────────┴──────────────┘

  WHO USES THE HYBRID PATTERN:
    - ChatGPT: auto-retrieves memories + "Memory updated" (agent stores)
    - Claude Code: auto-loads CLAUDE.md + agent writes memory files
    - Letta/MemGPT: core memory (always visible) + archival (agent writes)
    - Cursor/Windsurf: .cursorrules auto-loaded + agent edits on demand

  Key insight: RETRIEVAL should be automatic because the agent can't
  reliably predict when it needs context. STORAGE should be intentional
  because the agent CAN judge what's worth remembering.
""")
