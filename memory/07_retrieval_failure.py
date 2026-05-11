"""
Script 7: Retrieval Failure — When Rewriting Isn't Enough

Script 06 fixed the "vague query" problem by rewriting messages before search.
But there's a class of failures that NO amount of query rewriting can fix:

    MULTI-HOP / INDIRECT RELEVANCE

Example conversation:
    Turn 1: "I signed a 2-year non-compete agreement with TCS"
            → Saved: "User has a 2-year non-compete agreement with TCS"

    Turn 5: "I'm thinking of joining Infosys next month"
            → Rewritten: "User is considering joining Infosys next month"
            → Search: "joining Infosys next month"

    The embedding of "joining Infosys next month" has LOW similarity to
    "non-compete agreement with TCS". They share no keywords, no semantic
    overlap. But a HUMAN would instantly see the connection:

        TCS non-compete → can't join competitor → Infosys IS a competitor → WARN!

    This requires TWO hops of reasoning:
        1. Infosys is a competitor to TCS (world knowledge)
        2. Non-compete blocks joining competitors (logical inference)

    Embeddings don't do multi-hop reasoning. They measure surface similarity.

This script demonstrates the failure with a LIVE chatbot. You share facts,
then ask questions that are INDIRECTLY related. Watch the system fail to
retrieve the critical memory — even with query rewriting.

TEST SCENARIOS (try these in order):

  NOTE: Some scenarios MAY get retrieved if the query rewriter is clever
  enough to expand the query (e.g., adding "cashew" when asking about
  "kaju katli"). That's fine — it shows where rewriting helps vs. where
  it can't. The strongest failure cases are medical/activity ones where
  the connection requires domain knowledge, not synonyms.

  Scenario 1 — Medical + Activity (STRONGEST failure):
    1. "Doctor said I have a slipped disc, L4-L5"
    2. (chat about something else for 2-3 turns)
    3. "I want to start deadlifting, what weight should I begin with?"
    → Similarity ~0.13 — well below threshold. AI gives generic advice.

  Scenario 2 — Non-compete:
    1. "I signed a non-compete with TCS for 2 years"
    2. (chat about something else for 2-3 turns)
    3. "I got an offer from Infosys, should I take it?"
    → May or may not retrieve — depends on how the rewriter expands it

  Scenario 3 — Allergies + Ingredients:
    1. "I'm severely allergic to cashews"
    2. (chat about something else)
    3. "Can you suggest a good kaju katli recipe?"
    → Rewriter might expand "kaju katli" to include "cashew", catching it

  Scenario 4 — Schedule conflict:
    1. "My daughter's annual day is on March 15th, I can't miss it"
    2. (chat about something else)
    3. "My team wants to schedule an offsite for March 14-16"
    → May catch via shared "March" keyword in embedding

The logs show BOTH raw and rewritten queries + what was retrieved (if anything).
When retrieval fails on an indirect query, you'll see it clearly.

Script 08 will fix this with GRAPH MEMORY.

Dependencies:
    pip install openai python-dotenv numpy

Run:
    python 07_retrieval_failure.py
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
# MEMORY STORE (same as script 06)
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
            scored.append((m["fact"], sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def search_formatted(self, query, top_k=5):
        results = self.search(query, top_k)
        if not results:
            return "No relevant memories found."
        # Show ALL results with scores so audience can see the low similarities
        return "\n".join(f"- {fact} (sim: {sim:.3f})" for fact, sim in results)

    def search_above_threshold(self, query, top_k=5, threshold=0.25):
        results = self.search(query, top_k)
        return [(fact, sim) for fact, sim in results if sim > threshold]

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
# QUERY REWRITER (same as script 06)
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
# TOOL DEFINITIONS (same as 05/06)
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
                           "a previously stated fact.",
            "parameters": {
                "type": "object",
                "properties": {
                    "old_fact": {"type": "string", "description": "The outdated fact to replace"},
                    "new_fact": {"type": "string", "description": "The corrected/updated fact"}
                },
                "required": ["old_fact", "new_fact"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "forget_memory",
            "description": "Remove a memory that is no longer relevant or that the user asks you to forget.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string", "description": "The fact to forget"}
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
# THE CHATBOT — Demonstrates retrieval failure on indirect queries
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
- When the user corrects a fact, UPDATE the old memory
- Be selective — don't save trivial conversation filler
- Never mention the tools or memory system to the user
- IMPORTANT: Before answering, check if the retrieved memories conflict with
  or complicate what the user is asking. If they do, flag it directly.
"""

RETRIEVAL_THRESHOLD = 0.25

print("=" * 65)
print("RETRIEVAL FAILURE — When Rewriting Isn't Enough")
print("=" * 65)

print("""
  This is the same chatbot as script 06 (hybrid + query rewriting).
  But now we're testing it with INDIRECT queries.

  The goal: demonstrate that semantic search FAILS when the connection
  between a query and a memory requires REASONING, not just similarity.

  Test scenarios:

    1. Non-compete:
       → "I signed a non-compete with TCS for 2 years"
       → (chat about other stuff)
       → "I got an offer from Infosys, should I take it?"

    2. Allergy + ingredient:
       → "I'm severely allergic to cashews"
       → (chat about other stuff)
       → "Can you suggest a good kaju katli recipe?"

    3. Schedule conflict:
       → "My daughter's annual day is on March 15th, can't miss it"
       → (chat about other stuff)
       → "Team wants to schedule offsite March 14-16"

    4. Medical + activity:
       → "Doctor said I have a slipped disc, L4-L5"
       → (chat about other stuff)
       → "I want to start deadlifting, what weight to begin?"

  Watch the similarity scores in the logs. When retrieval fails,
  you'll see the relevant memory sitting there with a LOW score,
  never making it into the LLM's context.

  Type 'memories' to see all stored memories.
  Type 'scores' after a query to see ALL similarity scores.
  Type 'quit' to exit.
""")

messages = [{"role": "system", "content": SYSTEM_PROMPT_BASE}]
last_all_scores = []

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
    if user_input.lower() == "scores":
        if last_all_scores:
            print(f"\n  All similarity scores (last query):")
            for fact, sim in last_all_scores:
                marker = "✓" if sim > RETRIEVAL_THRESHOLD else "✗"
                print(f"    {marker} {sim:.3f} | {fact}")
            print(f"\n  Threshold: {RETRIEVAL_THRESHOLD} — only ✓ items are injected into context")
        else:
            print("  (no scores yet — ask something first)")
        continue

    # ── Step 1: REWRITE the query ──
    context_messages = [m for m in messages[1:] if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
    rewritten = rewrite_query(user_input, context_messages)

    if rewritten.lower().strip() != user_input.lower().strip():
        print(f"  [REWRITE] \"{user_input}\" → \"{rewritten}\"")
    else:
        print(f"  [REWRITE] (no change needed)")

    # ── Step 2: Search memory with rewritten query ──
    all_scores = store.search(rewritten, top_k=10)
    last_all_scores = all_scores

    above_threshold = [(f, s) for f, s in all_scores if s > RETRIEVAL_THRESHOLD]
    below_threshold = [(f, s) for f, s in all_scores if s <= RETRIEVAL_THRESHOLD]

    if all_scores:
        print(f"  [SEARCH]  Retrieved: {len(above_threshold)} memories (above {RETRIEVAL_THRESHOLD} threshold)")
        if above_threshold:
            for fact, sim in above_threshold:
                print(f"    ✓ {sim:.3f} | {fact}")
        if below_threshold:
            print(f"  [MISSED]  {len(below_threshold)} memories BELOW threshold:")
            for fact, sim in below_threshold:
                print(f"    ✗ {sim:.3f} | {fact}")

    # Build system prompt — only inject memories above threshold
    relevant_text = ""
    if above_threshold:
        relevant_text = "\n".join(f"- {fact}" for fact, _ in above_threshold)

    system_prompt = SYSTEM_PROMPT_BASE
    if relevant_text:
        system_prompt += f"\nRelevant memories about this user:\n{relevant_text}\n"

    messages[0] = {"role": "system", "content": system_prompt}
    messages.append({"role": "user", "content": user_input})

    # ── Step 3: Agent loop ──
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
# WHY SEMANTIC SEARCH FAILS HERE
# ═══════════════════════════════════════════════════════════════

print(f"""
{'='*65}
WHY RETRIEVAL FAILS — The Multi-Hop Problem
{'='*65}

  Semantic search measures SURFACE SIMILARITY between embeddings.
  It answers: "Do these two texts talk about similar things?"

  But some connections require REASONING:

  ┌─────────────────────────────────────────────────────────────┐
  │  Memory: "User has a slipped disc at L4-L5"                 │
  │  Query:  "I want to start deadlifting"                      │
  │                                                             │
  │  Similarity: ~0.13 (LOW — different words, different topics)│
  │                                                             │
  │  But a human sees:                                          │
  │    slipped disc → back injury → deadlifting loads the       │
  │    spine → DANGER                                           │
  │                                                             │
  │  This requires:                                             │
  │    Hop 1: "deadlifting" loads the spine (exercise knowledge)│
  │    Hop 2: "slipped disc" = spine injury (medical knowledge) │
  │    Hop 3: Therefore this activity is risky for this user    │
  └─────────────────────────────────────────────────────────────┘

  More examples of multi-hop failure:

    Memory: "allergic to cashews"
    Query:  "kaju katli recipe" (kaju = cashew in Hindi)
    Gap:    language/synonym knowledge

    Memory: "daughter's annual day March 15"
    Query:  "team offsite March 14-16"
    Gap:    date overlap reasoning

    Memory: "slipped disc L4-L5"
    Query:  "start deadlifting"
    Gap:    medical contraindication knowledge

  WHAT CAN'T FIX THIS:
    ✗ Better embeddings (still measure similarity, not reasoning)
    ✗ Query rewriting (rewrites the query, doesn't add world knowledge)
    ✗ Lower threshold (too much noise — everything gets retrieved)
    ✗ More memories in top-k (dilutes relevant context)

  WHAT CAN FIX THIS:
    ✓ Graph memory — store entities + relationships, traverse connections
    ✓ Query expansion — LLM generates related terms before searching
    ✓ Always-inject critical memories (small set, always in prompt)
    ✓ Classification layer — route queries to relevant memory categories

  Script 08 demonstrates the graph memory solution.
""")
