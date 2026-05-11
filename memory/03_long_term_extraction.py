"""
Script 3: Long-Term Memory via Fact Extraction

Short-term strategies (sliding window, summarization) lose specific facts.
The fix: EXTRACT discrete facts from conversation and store them separately.

This script builds a complete long-term memory system from scratch:

  1. EXTRACTION   — LLM pulls atomic facts from each conversation turn
  2. DEDUP        — skip facts we already know (embedding similarity)
  3. CONTRADICTION — detect when new facts conflict with old ones
  4. RETRIEVAL    — when the user asks something, find relevant memories
  5. INJECTION    — inject retrieved memories into the system prompt

This is essentially what Mem0 does internally — but we build it by hand
so you understand every piece before using the library.

Dependencies:
    pip install openai python-dotenv numpy

Run:
    python 03_long_term_extraction.py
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
# THE MEMORY STORE — Our DIY long-term memory
# ═══════════════════════════════════════════════════════════════

class MemoryStore:
    """
    A simple in-memory fact store with embedding-based retrieval.

    Each memory is:
      - A text string (the fact)
      - An embedding vector (for similarity search)
      - A timestamp (turn number when it was stored)

    In production, this would be a vector database (Qdrant, Pinecone, etc).
    Here we use a plain list + numpy for cosine similarity.
    """

    def __init__(self):
        self.memories = []  # list of {"fact": str, "embedding": list, "turn": int}

    def add(self, fact, embedding, turn):
        self.memories.append({"fact": fact, "embedding": embedding, "turn": turn})

    def get_all_facts(self):
        return [m["fact"] for m in self.memories]

    def search(self, query_embedding, top_k=5, threshold=0.3):
        """Find the most relevant memories for a query using cosine similarity."""
        if not self.memories:
            return []

        query_vec = np.array(query_embedding)
        scored = []
        for m in self.memories:
            mem_vec = np.array(m["embedding"])
            # Cosine similarity
            similarity = np.dot(query_vec, mem_vec) / (
                np.linalg.norm(query_vec) * np.linalg.norm(mem_vec) + 1e-8
            )
            if similarity >= threshold:
                scored.append((m["fact"], float(similarity)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def find_similar(self, embedding, threshold=0.85):
        """Find memories very similar to a given fact (for dedup/contradiction)."""
        results = self.search(embedding, top_k=3, threshold=threshold)
        return results

    def remove(self, fact_text):
        """Remove a memory by its text (used when resolving contradictions)."""
        self.memories = [m for m in self.memories if m["fact"] != fact_text]

    def __len__(self):
        return len(self.memories)


# ═══════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def get_embedding(text):
    """Get embedding vector for a text string."""
    response = client.embeddings.create(model=EMBED_MODEL, input=text)
    return response.data[0].embedding


def extract_facts(user_message, assistant_response):
    """
    Use an LLM to extract discrete, atomic facts from a conversation turn.

    This is THE key step. Instead of storing raw messages, we distill them
    into structured facts that can be individually stored and retrieved.
    """
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": """You are a fact extraction system.
Given a conversation turn (user message + assistant response), extract ALL
discrete, memorable facts about the USER.

Rules:
- Extract ONLY facts about the user (preferences, personal info, plans, constraints)
- Each fact should be ONE atomic statement
- Be specific — include names, numbers, dates, places
- Do NOT extract general knowledge or facts about the world
- Do NOT fabricate or infer beyond what's stated
- If there are no user-specific facts, return an empty list

Return a JSON array of strings. Examples:
["User's name is Vivek", "User is allergic to peanuts", "User lives in Delhi"]

If no personal facts: []"""},
            {"role": "user", "content": f"User said: {user_message}\nAssistant replied: {assistant_response}"}
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    try:
        result = json.loads(response.choices[0].message.content)
        # Handle both {"facts": [...]} and direct [...]
        if isinstance(result, dict):
            return result.get("facts", result.get("memories", []))
        return result
    except (json.JSONDecodeError, TypeError):
        return []


def classify_memory_operation(new_fact, similar_existing):
    """
    Given a new fact and similar existing memories, decide what to do:
    - ADD: new information, store it
    - UPDATE: existing memory should be modified
    - DUPLICATE: already known, skip
    - CONTRADICTION: conflicts with existing memory
    """
    if not similar_existing:
        return "ADD", None

    existing_text = "\n".join(f"- {fact} (similarity: {sim:.2f})"
                              for fact, sim in similar_existing)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": """You classify how a new fact relates to existing memories.

Given a NEW fact and EXISTING similar memories, respond with exactly one JSON object:
{
  "operation": "ADD" | "DUPLICATE" | "CONTRADICTION",
  "target": "the existing memory text that's duplicated or contradicted (if applicable, else null)",
  "reason": "brief explanation"
}

- ADD: The new fact contains genuinely new information not in existing memories.
- DUPLICATE: The new fact is essentially the same as an existing memory. Skip it.
- CONTRADICTION: The new fact CONFLICTS with an existing memory. The old one should be replaced."""},
            {"role": "user", "content": f"NEW FACT: {new_fact}\n\nEXISTING MEMORIES:\n{existing_text}"}
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    try:
        result = json.loads(response.choices[0].message.content)
        return result.get("operation", "ADD"), result.get("target")
    except (json.JSONDecodeError, TypeError):
        return "ADD", None


# ═══════════════════════════════════════════════════════════════
# THE MAIN LOOP — Interactive conversation with long-term memory
# ═══════════════════════════════════════════════════════════════

print("=" * 65)
print("LONG-TERM MEMORY: Fact Extraction + Retrieval")
print("=" * 65)

print("""
  This chatbot extracts facts from your messages and stores them.
  When you ask a question, it retrieves relevant memories and
  injects them into the prompt.

  Try this conversation:
    1. "My name is Vivek. I'm allergic to peanuts."
    2. "I work at Google as a senior engineer."
    3. "I'm planning a trip to Japan next month."
    4. Talk about something unrelated for a few turns...
    5. "Suggest me a restaurant for dinner."
       → Watch it remember your allergy!
    6. "Actually I left Google, I work at Microsoft now."
       → Watch it handle the contradiction!

  Type 'memories' to see all stored facts.
  Type 'quit' to exit.
""")

store = MemoryStore()
messages = [{"role": "system", "content": "You are a helpful assistant."}]
turn = 0

while True:
    user_input = input("\n  You: ").strip()
    if not user_input:
        continue
    if user_input.lower() == "quit":
        break

    # Special command: show all memories
    if user_input.lower() == "memories":
        print(f"\n  📋 Stored memories ({len(store)}):")
        for m in store.memories:
            print(f"     [Turn {m['turn']}] {m['fact']}")
        if not store.memories:
            print("     (none yet)")
        continue

    turn += 1

    # ── STEP 1: Retrieve relevant memories for this query ──
    query_embedding = get_embedding(user_input)
    relevant = store.search(query_embedding, top_k=5, threshold=0.3)

    # ── STEP 2: Build prompt with injected memories ──
    system_prompt = "You are a helpful assistant."
    if relevant:
        memory_text = "\n".join(f"- {fact}" for fact, _ in relevant)
        system_prompt += f"""

You have the following memories about this user:
{memory_text}

Use these memories to personalize your response when relevant.
Do not mention that you have a "memory system" — just use the knowledge naturally."""

    # Keep last 6 messages for recent context (hybrid approach)
    recent_messages = messages[-6:] if len(messages) > 6 else messages[1:]

    prompt = [{"role": "system", "content": system_prompt}]
    prompt.extend(recent_messages)
    prompt.append({"role": "user", "content": user_input})

    # ── STEP 3: Get response ──
    response = client.chat.completions.create(
        model=MODEL,
        messages=prompt,
        max_tokens=300,
    )
    reply = response.choices[0].message.content

    # Store in short-term history
    messages.append({"role": "user", "content": user_input})
    messages.append({"role": "assistant", "content": reply})

    # Show response
    print(f"  AI:  {reply}")

    # Show which memories were retrieved (for learning)
    if relevant:
        print(f"\n  [RETRIEVED {len(relevant)} memories]")
        for fact, sim in relevant:
            print(f"    {sim:.2f} — {fact}")

    # ── STEP 4: Extract facts from this turn ──
    new_facts = extract_facts(user_input, reply)

    if new_facts:
        print(f"\n  [EXTRACTED {len(new_facts)} facts from this turn]")

    for fact in new_facts:
        fact_embedding = get_embedding(fact)

        # Check for duplicates/contradictions
        similar = store.find_similar(fact_embedding, threshold=0.75)

        if similar:
            operation, target = classify_memory_operation(fact, similar)

            if operation == "DUPLICATE":
                print(f"    SKIP (duplicate): {fact}")
                continue
            elif operation == "CONTRADICTION":
                print(f"    CONTRADICTION detected!")
                print(f"      Old: {target}")
                print(f"      New: {fact}")
                if target:
                    store.remove(target)
                    print(f"      → Removed old, storing new")
                store.add(fact, fact_embedding, turn)
            else:
                print(f"    ADD: {fact}")
                store.add(fact, fact_embedding, turn)
        else:
            print(f"    ADD: {fact}")
            store.add(fact, fact_embedding, turn)


# ═══════════════════════════════════════════════════════════════
# WHAT WE BUILT
# ═══════════════════════════════════════════════════════════════

print(f"""
{'='*65}
WHAT WE JUST BUILT
{'='*65}

  This is a complete long-term memory system:

  1. EXTRACTION: LLM pulls atomic facts from each turn
     "I'm Vivek, allergic to peanuts" → ["Name is Vivek", "Allergic to peanuts"]

  2. EMBEDDING: Each fact is embedded for similarity search
     Stored as vectors in our MemoryStore (in production: Qdrant/Pinecone)

  3. DEDUPLICATION: If a new fact is too similar to an existing one → skip
     "My name is Vivek" again → DUPLICATE, don't store twice

  4. CONTRADICTION RESOLUTION: LLM detects conflicts
     "I work at Google" then "I left Google, now at Microsoft"
     → DELETE old fact, ADD new one

  5. RETRIEVAL: When user asks something, embed the query, find similar facts
     "Suggest dinner" → retrieves "allergic to peanuts" (similarity match)

  6. INJECTION: Retrieved facts added to system prompt
     The model sees "User is allergic to peanuts" and avoids peanut dishes

  This is essentially what Mem0 does internally:
    - 2 LLM calls per add() (extract + classify)
    - Vector similarity for dedup and retrieval
    - Contradiction resolution via LLM
    - Hybrid search (vector + BM25 + entity boost) for better recall

  Next: we'll use Mem0 to get all of this in 5 lines of code.
""")
