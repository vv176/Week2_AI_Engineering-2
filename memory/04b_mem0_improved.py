"""
Script 4b: Mem0 Chatbot — Improved with Recency-Aware Memory

Script 04 showed Mem0's basic add/search/chatbot. This script addresses
two real-world problems we discovered while testing:

  Problem 1: MEMORY BLOAT
    Mem0 v3 extracts facts from BOTH user and assistant messages.
    After 10 turns, you get 15+ memories — most are useless noise like
    "User was advised to stay hydrated." This dilutes retrieval.

    Fix: Only feed user messages to m.add(), not assistant replies.

  Problem 2: CONTRADICTIONS NOT RESOLVED
    Mem0 v3 uses an additive-only pipeline (ADD, never UPDATE/DELETE).
    "User lives in Delhi" and "User moved to Mumbai" both stay in the store.
    The LLM sees both and doesn't know which is current.

    Fix: Include created_at timestamps in the system prompt so the LLM
    can resolve contradictions by recency. Zero extra LLM calls.

  Problem 3: MEMORY RETRIEVED BUT NOT USED
    Even when the right memory is retrieved, the LLM may ignore it.
    "Your week is packed" + "Should I schedule for next week?" → "Yes, go ahead!"

    Fix: System prompt explicitly instructs the LLM to flag conflicts
    between what it knows and what the user is asking.

Dependencies:
    pip install mem0ai python-dotenv

Run:
    python 04b_mem0_improved.py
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

config = {
    "llm": {
        "provider": "openai",
        "config": {
            "model": "gpt-4o-mini",
            "temperature": 0.1,
        }
    }
}

m = Memory.from_config(config)

# Full reset: vector store + history table + session messages table
m.reset()
if hasattr(m.db, "connection") and m.db.connection:
    m.db.connection.execute("DELETE FROM messages")
    m.db.connection.commit()

# Suppress Qdrant shutdown traceback
def _quiet_shutdown():
    try:
        m.vector_store.client.close()
    except Exception:
        pass
    from qdrant_client import QdrantClient
    QdrantClient.__del__ = lambda self: None
atexit.register(_quiet_shutdown)


# ═══════════════════════════════════════════════════════════════
# THE IMPROVED CHATBOT
# ═══════════════════════════════════════════════════════════════

print("=" * 65)
print("Mem0 Chatbot — Improved (Recency + Conflict Detection)")
print("=" * 65)

print("""
  This is the improved version of the Mem0 chatbot (script 04).

  Three fixes applied:
    1. Only USER messages go to m.add() (no assistant bloat)
    2. Timestamps included in memory injection (recency resolution)
    3. System prompt flags conflicts between memories and questions

  Try this conversation to test all three:
    1. "I live in Delhi, I'm a software engineer"
    2. "I'm allergic to peanuts and I'm vegetarian"
    3. "My next week is packed with meetings"
    4. "Should I schedule a dentist appointment next week?"
       → Should WARN you about the busy week
    5. "Actually I moved to Mumbai last month"
    6. "Suggest some local attractions for this weekend"
       → Should suggest MUMBAI, not Delhi

  Type 'memories' to see all stored memories.
  Type 'quit' to exit.
""")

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
            created = mem.get("created_at", "")[:10] if isinstance(mem, dict) else ""
            print(f"    [{created}] {text}")
        if not mem_list:
            print("    (none yet)")
        continue

    # Step 1: Retrieve relevant memories
    relevant = m.search(user_input, filters={"user_id": USER_ID})
    relevant_list = relevant.get("results", relevant) if isinstance(relevant, dict) else relevant

    # Step 2: Build prompt with TIMESTAMPED memories
    system_prompt = "You are a helpful, friendly assistant. Answer concisely."
    if relevant_list:
        memory_texts = []
        for r in relevant_list:
            if isinstance(r, dict):
                text = r.get("memory", r)
                # ── FIX #2: Include date so LLM can resolve contradictions ──
                created = r.get("created_at", "")[:10]  # "2026-05-07"
                memory_texts.append(f"[{created}] {text}")
            else:
                memory_texts.append(str(r))
        memories_str = "\n".join(f"- {mt}" for mt in memory_texts)

        # ── FIX #3: System prompt that flags conflicts ──
        system_prompt += f"""

You have the following knowledge about this user from past conversations:
{memories_str}

IMPORTANT instructions for using this knowledge:
1. Knowledge from past conversations must be strictly looked at, before answering a user's question or advising him anything. They can act as guardrails to prevent taking wrong decisions for user.
2. When you spot a conflict between what the user wants and what you know about them, say so directly.
   Do NOT gloss over it. Do NOT give a generic "yes" when the facts suggest otherwise.
3. If two facts contradict each other (e.g. different cities, changed preferences), trust the MORE RECENT one (later date).
4. Treat these facts as ground truth — they override assumptions.
Weave this knowledge in naturally — never mention having a "memory system" or dates."""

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

    # ── FIX #1: Only store USER messages, not assistant replies ──
    # Mem0 v3 extracts from both roles. Assistant advice ("try sushi",
    # "stay hydrated") creates noise that dilutes real user facts.
    add_result = m.add(
        [{"role": "user", "content": user_input}],
        user_id=USER_ID,
    )

    # Display
    print(f"  AI:  {reply}")

    if relevant_list:
        print(f"\n  [Retrieved {len(relevant_list)} memories]")
        for r in relevant_list:
            if isinstance(r, dict):
                text = r.get("memory", "")
                score = r.get("score", 0)
                created = r.get("created_at", "")
                print(f"    {score:.2f} [{created}] {text}")

    add_results = add_result.get("results", add_result) if isinstance(add_result, dict) else add_result
    if add_results:
        print(f"  [Stored {len(add_results)} new facts]")
        for r in add_results:
            event = r.get("event", "?") if isinstance(r, dict) else "?"
            memory = r.get("memory", r) if isinstance(r, dict) else r
            print(f"    [{event.upper()}] {memory}")


# ═══════════════════════════════════════════════════════════════
# WHAT WE IMPROVED
# ═══════════════════════════════════════════════════════════════

print(f"""
{'='*65}
WHAT WE FIXED (04 → 04b)
{'='*65}

  ┌─────────────────────────┬──────────────────┬──────────────────┐
  │ Problem                 │ Script 04        │ Script 04b       │
  ├─────────────────────────┼──────────────────┼──────────────────┤
  │ Memory bloat            │ Store user + AI  │ Store user only  │
  │ (15+ memories/10 turns) │ → noisy recall   │ → clean recall   │
  ├─────────────────────────┼──────────────────┼──────────────────┤
  │ Contradictions          │ Both facts kept, │ Timestamps let   │
  │ (Delhi → Mumbai)        │ LLM confused     │ LLM pick latest  │
  ├─────────────────────────┼──────────────────┼──────────────────┤
  │ Memory ignored          │ "Use naturally"  │ "Flag conflicts, │
  │ (busy week + schedule?) │ → LLM glosses    │  warn the user"  │
  └─────────────────────────┴──────────────────┴──────────────────┘

  Key insight: Mem0 v3 removed contradiction resolution (ADD-only pipeline).
  The library handles storage and retrieval well, but YOU must handle:
    - What goes IN (filter out assistant noise)
    - What the LLM SEES (add timestamps for recency)
    - How the LLM USES it (prompt engineering for conflict detection)

  The memory layer is only as good as the prompt that consumes it.
""")
