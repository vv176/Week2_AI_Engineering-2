"""
Script 6: Query Rewriting — Fixing the Search Query, Not the Search

Scripts 03-05 all search memory using the user's RAW message as the query.
This works when the user says something concrete like "I'm allergic to peanuts."
But what happens when they say:

    "yes, go ahead"
    "do that for me"
    "ok sounds good"
    "yeah the second one"

The embedding of "yes, go ahead" has ZERO semantic overlap with any useful
memory. It's not a retrieval problem — the search is working perfectly.
There's genuinely nothing in the store similar to "yes, go ahead."

THE QUERY IS THE PROBLEM, NOT THE SEARCH.

The fix: before searching memory, rewrite the user's message using the
recent conversation window to make it SELF-CONTAINED.

    Raw:      "yes, go ahead"
    Rewritten: "Plan vegetarian restaurants in Tokyo for my Japan trip"

Now the embedding actually matches relevant memories.

This script is the same hybrid chatbot as script 05, with one addition:
  - Before memory search, an LLM rewrites the user's message
  - Both raw and rewritten queries are displayed so you can see the difference
  - The rewritten query is used for memory search (not the raw one)

The key test: share some facts early, chat about unrelated stuff until
those facts fall out of the 3-turn sliding window, then use vague
references like "ok do it" or "yes, that one." Watch the rewriter
recover the actual intent.

Dependencies:
    pip install openai python-dotenv numpy

Run:
    python 06_query_rewriting.py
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
            return []
        query_emb = get_embedding(query)
        scored = []
        for m in self.memories:
            sim = cosine_sim(query_emb, m["embedding"])
            if sim > 0.25:
                scored.append((m["fact"], sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def search_formatted(self, query, top_k=5):
        results = self.search(query, top_k)
        if not results:
            return "No relevant memories found."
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
# QUERY REWRITER — The key addition over script 05
# ═══════════════════════════════════════════════════════════════

REWRITE_PROMPT = """Your job is to rewrite the user's latest message into a SELF-CONTAINED query.

The user's message may be vague, use pronouns, or refer to things discussed earlier
(e.g., "yes do that", "sounds good", "the second one", "go ahead").

Using the recent conversation context below, rewrite the message so that someone
with NO context could understand exactly what the user means.

Rules:
- Output ONLY the rewritten message, nothing else
- If the message is already self-contained, return it as-is
- Preserve the user's intent — don't add or remove meaning
- Include relevant details from context (names, places, topics) that the raw message refers to

Recent conversation:
{context}

User's latest message: {message}

Rewritten message:"""


def rewrite_query(user_message, recent_messages):
    """Rewrite a vague user message into a self-contained query using conversation context."""
    # Format recent messages as context
    context_lines = []
    for msg in recent_messages:
        role = msg.get("role", "?")
        content = msg.get("content", "")
        if role in ("user", "assistant") and content:
            label = "User" if role == "user" else "Assistant"
            context_lines.append(f"{label}: {content}")

    context = "\n".join(context_lines) if context_lines else "(no prior context)"

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{
            "role": "user",
            "content": REWRITE_PROMPT.format(context=context, message=user_message),
        }],
        max_tokens=150,
        temperature=0,
    )
    return response.choices[0].message.content.strip()


# ═══════════════════════════════════════════════════════════════
# TOOL DEFINITIONS (same as script 05 — save, update, forget)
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
    if name == "save_memory":
        return store.save(args["fact"])
    elif name == "update_memory":
        return store.update(args["old_fact"], args["new_fact"])
    elif name == "forget_memory":
        return store.forget(args["fact"])
    else:
        return f"Unknown tool: {name}"


# ═══════════════════════════════════════════════════════════════
# THE AGENT LOOP — with query rewriting before memory search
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
print("QUERY REWRITING — Fix the Query, Not the Search")
print("=" * 65)

print("""
  Same hybrid chatbot as script 05, but with QUERY REWRITING.

  Before searching memory, the user's message is rewritten into a
  self-contained query using the recent conversation window.

  This fixes the problem where vague messages like "yes, do that"
  or "go ahead" produce useless embeddings for memory search.

  How to test:
    1. Share some personal facts (diet, location, plans, constraints)
    2. Chat about unrelated stuff for 4-5 turns (so facts leave the window)
    3. Circle back with a vague reference: "ok do that", "yes please",
       "the thing we discussed earlier"
    4. Watch the rewriter recover the actual intent

  The logs show BOTH the raw query and rewritten query so you can
  compare what memory search would have used without rewriting.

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

    # ── Step 1: REWRITE the query using conversation context ──
    # Extract user/assistant messages from the sliding window for context
    context_messages = [m for m in messages[1:] if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
    rewritten = rewrite_query(user_input, context_messages)

    # Show both queries so audience can compare
    if rewritten.lower().strip() != user_input.lower().strip():
        print(f"  [REWRITE] \"{user_input}\" → \"{rewritten}\"")
    else:
        print(f"  [REWRITE] (no change needed)")

    # ── Step 2: Search memory with REWRITTEN query (not raw) ──
    # Also search with raw query for comparison logging
    raw_results = store.search(user_input, top_k=3)
    rewritten_results = store.search(rewritten, top_k=3)

    # Log the difference
    raw_facts = [f for f, _ in raw_results]
    rewritten_facts = [f for f, _ in rewritten_results]
    new_facts = [f for f in rewritten_facts if f not in raw_facts]

    if raw_results or rewritten_results:
        print(f"  [SEARCH]  Raw query retrieved: {len(raw_results)} memories")
        print(f"  [SEARCH]  Rewritten retrieved: {len(rewritten_results)} memories")
        if new_facts:
            print(f"  [BONUS]   Rewriting found {len(new_facts)} extra memories:")
            for f in new_facts:
                print(f"            + {f}")

    # Build system prompt with rewritten search results
    relevant = store.search_formatted(rewritten, top_k=5)
    system_prompt = SYSTEM_PROMPT_BASE
    if relevant != "No relevant memories found.":
        system_prompt += f"\nRelevant memories about this user:\n{relevant}\n"

    messages[0] = {"role": "system", "content": system_prompt}
    messages.append({"role": "user", "content": user_input})

    # ── Step 3: Agent loop (same as script 05) ──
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
                print(f"         → {result}")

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

    # ── Step 4: Sliding window — keep last 3 user turns ──
    user_count = 0
    cut = None
    for i in range(len(messages) - 1, 0, -1):
        msg = messages[i]
        role = msg.get("role") if isinstance(msg, dict) else msg.role
        if role == "user":
            user_count += 1
            if user_count == 3:
                cut = i
                break
    if cut and cut > 1:
        messages = [messages[0]] + messages[cut:]


# ═══════════════════════════════════════════════════════════════
# WHAT WE FIXED
# ═══════════════════════════════════════════════════════════════

print(f"""
{'='*65}
QUERY REWRITING — Why It Matters
{'='*65}

  The problem:
    User says "yes, go ahead" or "do that for me."
    The embedding of these phrases has ZERO semantic overlap with any
    useful memory. Memory search returns nothing — not because the
    facts aren't there, but because the QUERY is meaningless.

  The fix:
    Before searching memory, rewrite the user's message using the
    recent conversation window to make it self-contained.

    "yes, go ahead"
         ↓ (LLM rewrites using conversation context)
    "Plan vegetarian restaurants for Japan trip avoiding peanuts"
         ↓ (now the embedding matches useful memories)
    Retrieved: "User is vegetarian", "User allergic to peanuts", "Japan trip"

  The pipeline (script 05 → 06):

    Script 05:  user_msg → search(user_msg) → inject → LLM responds
    Script 06:  user_msg → REWRITE(user_msg) → search(rewritten) → inject → LLM responds
                              ↑
                    uses sliding window as context

  Cost: one extra LLM call per turn (cheap, fast with gpt-4o-mini).
  Benefit: memory retrieval works even with vague, contextual messages.

  WHO DOES THIS:
    - ChatGPT: rewrites queries before memory search
    - Perplexity: rewrites user queries before web search
    - Google Gemini: "query understanding" step before retrieval
    - Any production RAG system worth its salt
""")
