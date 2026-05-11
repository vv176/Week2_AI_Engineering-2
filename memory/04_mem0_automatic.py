"""
Script 4: Mem0 — Production Memory in 5 Lines

In script 03, we built fact extraction, dedup, contradiction resolution,
and retrieval from scratch. It was ~200 lines of code.

Mem0 does ALL of that in a few lines:
    m = Memory.from_config(config)
    m.add("I'm allergic to peanuts", user_id="vivek")
    m.search("what should I eat?", filters={"user_id": "vivek"})

Internally, Mem0 does exactly what we built:
  1. LLM extracts atomic facts from the text
  2. Embeds each fact, checks for duplicates via similarity
  3. LLM classifies: ADD / UPDATE / DELETE / NOOP
  4. Stores in vector DB (Qdrant by default, in-memory)
  5. Retrieves via hybrid search (vector + BM25 + entity boost)

This script shows:
  A. Basic add/search cycle
  B. Contradiction handling (the killer feature)
  C. A full chatbot with Mem0 as the memory layer

Dependencies:
    pip install mem0ai python-dotenv

Run:
    python 04_mem0_automatic.py
"""

import os
import sys
import atexit
import logging
import warnings
from openai import OpenAI
from mem0 import Memory
from dotenv import load_dotenv

load_dotenv()


# Suppress noisy warnings from optional deps (spaCy, fastembed, tokenizers)
warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("mem0").setLevel(logging.ERROR)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL = "gpt-4o-mini"
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ═══════════════════════════════════════════════════════════════
# MEM0 SETUP
# ═══════════════════════════════════════════════════════════════

# Mem0 v2 defaults to gpt-5-mini which has a parameter incompatibility
# with the OpenAI SDK (max_tokens vs max_completion_tokens).
# We pin gpt-4o-mini to avoid this.
config = {
    "llm": {
        "provider": "openai",
        "config": {
            "model": "gpt-4o-mini",
            "temperature": 0.1,
        }
    }
}

# Single instance used throughout the script.
# Different user_ids isolate memories between Part A/B and Part C.
m = Memory.from_config(config)

# m.reset() only drops the "history" table, but Mem0 also stores session
# messages in a "messages" table — those leak into extraction via
# get_last_messages(). We clear that too for a truly clean slate.
m.reset()
if hasattr(m.db, "connection") and m.db.connection:
    m.db.connection.execute("DELETE FROM messages")
    m.db.connection.commit()


# Suppress ugly Qdrant shutdown traceback (harmless ImportError during Python exit).
# Qdrant's __del__ fires during interpreter teardown and hits ImportError.
# We neuter __del__ entirely after closing the client ourselves.
def _quiet_shutdown():
    try:
        m.vector_store.client.close()
    except Exception:
        pass
    # Prevent __del__ from firing again during teardown
    from qdrant_client import QdrantClient
    QdrantClient.__del__ = lambda self: None
atexit.register(_quiet_shutdown)


# ═══════════════════════════════════════════════════════════════
# PART A: Basic Add & Search
# ═══════════════════════════════════════════════════════════════

print("=" * 65)
print("PART A: Mem0 Basics — Add & Search")
print("=" * 65)

def show_add_result(result):
    """Print what Mem0 actually stored (not what we hoped it would store)."""
    results = result.get("results", result) if isinstance(result, dict) else result
    if not results:
        print("    (nothing extracted!)")
        return
    for r in results:
        event = r.get("event", "?") if isinstance(r, dict) else "?"
        memory = r.get("memory", r) if isinstance(r, dict) else r
        print(f"    [{event.upper()}] {memory}")


print("\n  Simulating a chatbot that calls m.add() after each turn...\n")

# This mirrors real usage: after each user+assistant exchange, the chatbot
# feeds that turn to Mem0. Mem0 extracts facts incrementally.
TURNS = [
    (
        {"role": "user", "content": "Hi! My name is Vivek. I live in Delhi and I'm a software engineer."},
        {"role": "assistant", "content": "Nice to meet you, Vivek! Delhi is a great city. What kind of engineering do you do?"},
    ),
    (
        {"role": "user", "content": "I mostly write Python. I use VS Code as my editor. Oh and very important — I'm allergic to peanuts. I'm also vegetarian."},
        {"role": "assistant", "content": "Good to know about the peanut allergy, I'll keep that in mind! Python + VS Code is a solid combo."},
    ),
    (
        {"role": "user", "content": "I'm planning a trip to Japan in December. Can't wait!"},
        {"role": "assistant", "content": "Japan in December sounds amazing! Would you like help with planning?"},
    ),
]

for i, (user_msg, ai_msg) in enumerate(TURNS, 1):
    print(f"  Turn {i}:")
    print(f"    You: {user_msg['content']}")
    print(f"    AI:  {ai_msg['content']}")
    result = m.add([user_msg, ai_msg], user_id="demo")
    print(f"    Mem0 extracted:")
    show_add_result(result)
    print()

# Show everything that's actually in the store
print("\n  ── ALL STORED MEMORIES ──")
all_mems = m.get_all(filters={"user_id": "demo"})
mem_list = all_mems.get("results", all_mems) if isinstance(all_mems, dict) else all_mems
for mem in mem_list:
    text = mem.get("memory", mem) if isinstance(mem, dict) else mem
    print(f"    • {text}")
if not mem_list:
    print("    (empty — extraction failed!)")

# Search — Mem0 finds relevant memories
print("\n\n  Searching for relevant memories...")

queries = [
    "What should I cook for dinner?",
    "Which IDE does the user prefer?",
    "Any health concerns I should know about?",
]
for q in queries:
    results = m.search(q, filters={"user_id": "demo"})
    result_list = results.get("results", results) if isinstance(results, dict) else results
    print(f"\n  Query: '{q}'")
    print("  Retrieved:")
    for r in result_list:
        text = r.get("memory", r) if isinstance(r, dict) else r
        print(f"    → {text}")
    if not result_list:
        print("    → (nothing retrieved)")

print("""
  Mem0 EXTRACTED atomic facts from the conversation and retrieves
  only the RELEVANT ones for each query. "What should I cook?" retrieves
  dietary info, not IDE preferences. This is the power of extraction +
  semantic search vs. naive RAG.
""")


# ═══════════════════════════════════════════════════════════════
# PART B: Contradiction Handling — The Killer Feature
# ═══════════════════════════════════════════════════════════════

print("=" * 65)
print("PART B: Contradiction Handling")
print("=" * 65)

# Show current state
print("\n  Current memories (before contradiction):")
all_mems = m.get_all(filters={"user_id": "demo"})
mem_list = all_mems.get("results", all_mems) if isinstance(all_mems, dict) else all_mems
for mem in mem_list:
    text = mem.get("memory", mem) if isinstance(mem, dict) else mem
    print(f"    • {text}")

# Introduce a contradiction
print("\n  Now adding: 'I started eating chicken last month. Not vegetarian anymore.'")
result = m.add(
    [
        {"role": "user", "content": "By the way, I started eating chicken last month. I'm no longer vegetarian."},
        {"role": "assistant", "content": "Got it! That's a big change. I'll update my notes."},
    ],
    user_id="demo"
)
show_add_result(result)

# Show what changed
print("\n  Memories AFTER contradiction:")
all_mems = m.get_all(filters={"user_id": "demo"})
mem_list = all_mems.get("results", all_mems) if isinstance(all_mems, dict) else all_mems
for mem in mem_list:
    text = mem.get("memory", mem) if isinstance(mem, dict) else mem
    print(f"    • {text}")

print("""
  ┌─────────────────────────────────────────────────────────────┐
  │  Look at the memories above. Mem0 should have either:       │
  │    - UPDATED the vegetarian fact to reflect the change       │
  │    - Or DELETED the old fact and ADDED the new one           │
  │                                                             │
  │  This is the key difference from naive RAG:                 │
  │    RAG: stores both "vegetarian" AND "not vegetarian" →     │
  │         confusing, contradictory retrieval                   │
  │    Mem0: resolves the conflict using an LLM to classify     │
  │          the operation (ADD/UPDATE/DELETE/NOOP)              │
  │                                                             │
  │  Note: contradiction resolution isn't perfect. Sometimes    │
  │  Mem0 keeps both facts. Production systems need periodic    │
  │  memory auditing to catch missed conflicts.                 │
  └─────────────────────────────────────────────────────────────┘
""")


# ═══════════════════════════════════════════════════════════════
# PART C: Full Chatbot with Mem0
# ═══════════════════════════════════════════════════════════════

# Reset Mem0 completely so Part C starts with a blank slate.
# This clears both the vector store and the session history DB
# so no Part A/B data leaks into extraction context.
m.reset()

print("=" * 65)
print("PART C: Chatbot with Mem0 Memory")
print("=" * 65)

print("""
  A complete chatbot that remembers everything about you.
  Mem0 handles all memory operations automatically.

  Try:
    1. Tell it personal facts (name, job, hobbies, allergies)
    2. Chat about random topics
    3. Ask it to recommend something — it uses your memories!
    4. Contradict an earlier fact — watch it update

  Type 'memories' to see all stored memories.
  Type 'quit' to exit.
""")

# Use a different user_id so Part C starts fresh
USER_ID = "student"
conversation = []

while True:
    user_input = input("\n  You: ").strip()
    if not user_input:
        continue
    if user_input.lower() == "quit":
        break

    # Show all memories
    if user_input.lower() == "memories":
        all_memories = m.get_all(filters={"user_id": USER_ID})
        mem_list = all_memories.get("results", all_memories) if isinstance(all_memories, dict) else all_memories
        print(f"\n  All memories ({len(mem_list)}):")
        for mem in mem_list:
            text = mem.get("memory", mem) if isinstance(mem, dict) else mem
            print(f"    • {text}")
        if not mem_list:
            print("    (none yet)")
        continue

    # Step 1: Retrieve relevant memories
    relevant = m.search(user_input, filters={"user_id": USER_ID})
    relevant_list = relevant.get("results", relevant) if isinstance(relevant, dict) else relevant

    # Step 2: Build prompt with memories
    system_prompt = "You are a helpful, friendly assistant. Answer concisely."
    if relevant_list:
        memory_texts = []
        for r in relevant_list:
            text = r.get("memory", r) if isinstance(r, dict) else r
            memory_texts.append(str(text))
        memories_str = "\n".join(f"- {mt}" for mt in memory_texts)
        system_prompt += f"""

You have the following knowledge about this user from past conversations:
{memories_str}

IMPORTANT instructions for using this knowledge:
1. Before answering, check if any of these facts conflict with or complicate what the user is asking.
   For example : -
   If the user asks for food suggestions but you know they have allergies, RESPECT those constraints.
2. When you spot a conflict between what the user wants and what you know about them, say so directly.
   Do NOT gloss over it. Do NOT give a generic "yes" when the facts suggest otherwise.
3. Treat these facts as ground truth — they override assumptions.
Weave this knowledge in naturally — never mention having a "memory system"."""

    # Step 3: Get response (with sliding window for recent context)
    recent = conversation[-6:]  # last 3 turns
    prompt = [{"role": "system", "content": system_prompt}]
    prompt.extend(recent)
    prompt.append({"role": "user", "content": user_input})
    response = client.chat.completions.create(
        model=MODEL,
        messages=prompt,
        max_tokens=300,
    )
    reply = response.choices[0].message.content

    # Step 4: Store in short-term and long-term memory
    conversation.append({"role": "user", "content": user_input})
    conversation.append({"role": "assistant", "content": reply})

    # Only feed the USER's message to Mem0, not the assistant's reply.
    # Mem0 v3 extracts from both roles — assistant advice ("try sushi",
    # "stay hydrated") creates noise that dilutes real user facts during
    # retrieval. We only want to remember what the USER told us.
    add_result = m.add(
        [{"role": "user", "content": user_input}],
        user_id=USER_ID,
    )

    # Display
    print(f"  AI:  {reply}")

    if relevant_list:
        print(f"\n  [Retrieved {len(relevant_list)} memories for this response]")
        print(relevant_list)

    add_results = add_result.get("results", add_result) if isinstance(add_result, dict) else add_result
    if add_results:
        print(f"  [Stored {len(add_results)} new facts]")
        for r in add_results:
            event = r.get("event", "?") if isinstance(r, dict) else "?"
            memory = r.get("memory", r) if isinstance(r, dict) else r
            print(f"    [{event.upper()}] {memory}")


# ═══════════════════════════════════════════════════════════════
# PART D: What Mem0 Does vs What We Built
# ═══════════════════════════════════════════════════════════════

print(f"""
{'='*65}
WHAT MEM0 DOES INTERNALLY (vs our script 03)
{'='*65}

  ┌────────────────────────┬──────────────┬──────────────────┐
  │ Step                   │ Script 03    │ Mem0             │
  ├────────────────────────┼──────────────┼──────────────────┤
  │ Fact extraction        │ Our LLM call │ Built-in LLM call│
  │ Embedding              │ Our code     │ Built-in         │
  │ Deduplication          │ Cosine sim   │ Hash + cosine    │
  │ Contradiction detect   │ Our LLM call │ Built-in LLM call│
  │ Storage                │ Python list  │ Qdrant vector DB │
  │ Retrieval              │ Cosine sim   │ Hybrid (vector + │
  │                        │              │ BM25 + entity)   │
  │ Multi-user isolation   │ Not built    │ user_id filter   │
  │ Persistence            │ In-memory    │ Configurable     │
  │ Lines of code          │ ~200         │ ~5               │
  └────────────────────────┴──────────────┴──────────────────┘

  When to use Mem0 vs build your own:
    - Prototype / production: USE MEM0 (or similar library)
    - Learning / customization: BUILD YOUR OWN (script 03)
    - Custom extraction logic: BUILD YOUR OWN
    - Need graph memory: Mem0 Platform (paid) or DIY with NetworkX

  Next: memory as a TOOL CALL — the agent decides what to remember.
""")
