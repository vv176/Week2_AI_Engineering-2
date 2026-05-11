"""
Script 8: Graph Memory — Solving Multi-Hop with Entity Relationships

Script 07 showed that semantic search FAILS for indirect connections:
    "non-compete with TCS" + "should I join Infosys?" → no retrieval

The problem: embeddings measure surface similarity, not reasoning.
The fix: store memories as ENTITIES and RELATIONSHIPS in a graph,
then traverse connections to find indirectly related facts.

HOW IT WORKS:

  1. When the user shares a fact, an LLM extracts ENTITIES and RELATIONSHIPS:
     "I signed a non-compete with TCS for 2 years"
     → Entities: [User, TCS, non-compete agreement]
     → Relations: [(User, signed, non-compete agreement),
                   (non-compete agreement, is_with, TCS),
                   (non-compete agreement, duration, 2 years)]

  2. These are stored in a NetworkX graph (nodes = entities, edges = relations)

  3. When querying, we:
     a. Rewrite the query (same as script 06)
     b. Extract entities from the rewritten query
     c. Find those entities in the graph
     d. Traverse 1-2 hops to find CONNECTED facts
     e. ALSO do regular embedding search (belt and suspenders)
     f. Combine both result sets

  "Should I join Infosys?"
  → Extract entity: "Infosys"
  → Graph lookup: Infosys → (is_competitor_of) → TCS → (has_agreement) → non-compete
  → Retrieved: "User has non-compete with TCS" (via graph traversal!)
  → Also: embedding search results (if any match)

  The graph catches what embeddings miss — INDIRECT connections.

TEST SCENARIOS (same as script 07 — but now they WORK):

  1. "I signed a non-compete with TCS for 2 years"
     → (chat about other stuff)
     → "I got an offer from Infosys, should I take it?"
     → NOW retrieves non-compete via graph!

  2. "I'm severely allergic to cashews"
     → (chat about other stuff)
     → "Can you suggest a good kaju katli recipe?"
     → NOW connects kaju → cashew via graph!

  3. "My daughter's annual day is on March 15th"
     → (chat about other stuff)
     → "Team wants to schedule offsite March 14-16"
     → NOW finds date overlap via graph!

Dependencies:
    pip install openai python-dotenv numpy networkx

Run:
    python 08_graph_memory.py
"""

import os
import json
import numpy as np
import networkx as nx
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ═══════════════════════════════════════════════════════════════
# EMBEDDING HELPERS
# ═══════════════════════════════════════════════════════════════

def get_embedding(text):
    response = client.embeddings.create(model=EMBED_MODEL, input=text)
    return response.data[0].embedding


def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ═══════════════════════════════════════════════════════════════
# GRAPH MEMORY STORE
# ═══════════════════════════════════════════════════════════════

EXTRACT_ENTITIES_PROMPT = """Extract entities and relationships from this user statement.

Return a JSON object with:
- "entities": list of key entities (people, companies, places, conditions, events, dates, foods, etc.)
- "relations": list of [subject, predicate, object] triplets
- "fact": a clean one-line summary of the fact

Be thorough — extract ALL entities including implicit ones.
For example, "I'm allergic to cashews" should include:
  entities: ["User", "cashews", "allergy"]
  relations: [["User", "is_allergic_to", "cashews"]]

For "I signed a non-compete with TCS":
  entities: ["User", "TCS", "non-compete agreement", "IT industry"]
  relations: [["User", "signed", "non-compete agreement"], ["non-compete agreement", "is_with", "TCS"], ["TCS", "is_in", "IT industry"]]

IMPORTANT: Include industry/category entities that help connect related concepts.
For companies, include the industry. For foods, include common alternate names.
For medical conditions, include affected body parts.

Return ONLY valid JSON, nothing else.

Statement: {text}"""


EXTRACT_QUERY_ENTITIES_PROMPT = """Extract the key entities from this user query.

Return a JSON object with:
- "entities": list of entities mentioned or implied in the query
- "related_entities": list of entities that are RELATED but not directly mentioned
  (e.g., if query mentions "Infosys", related entities include "IT industry", "TCS", "Wipro")
  (e.g., if query mentions "kaju katli", related entities include "cashew", "nuts")

Return ONLY valid JSON, nothing else.

Query: {text}"""


class GraphMemoryStore:
    # Hub nodes that connect to too many facts — skip during traversal
    # to avoid retrieving everything. "user" appears in every fact.
    STOP_NODES = {"user", "person", "me", "i", "my"}

    def __init__(self):
        self.graph = nx.DiGraph()
        self.facts = []           # [{"fact": str, "embedding": list, "entities": list}]
        self.entity_to_facts = {} # entity_name -> [fact_indices]

    def save(self, text):
        """Extract entities/relations from text, store in graph + embedding store."""
        # Extract entities and relations via LLM
        extraction = self._extract_entities(text)
        if not extraction:
            return f"Could not extract entities from: '{text}'"

        fact_text = extraction.get("fact", text)
        entities = extraction.get("entities", [])
        relations = extraction.get("relations", [])

        # Dedup check against existing facts
        embedding = get_embedding(fact_text)
        for f in self.facts:
            sim = cosine_sim(embedding, f["embedding"])
            if sim > 0.92:
                return f"Already know this: '{f['fact']}'"

        # Store fact with embedding
        fact_idx = len(self.facts)
        self.facts.append({
            "fact": fact_text,
            "embedding": embedding,
            "entities": [e.lower() for e in entities],
        })

        # Add entities as nodes and map to facts
        for entity in entities:
            entity_lower = entity.lower()
            self.graph.add_node(entity_lower, label=entity)
            if entity_lower not in self.entity_to_facts:
                self.entity_to_facts[entity_lower] = []
            self.entity_to_facts[entity_lower].append(fact_idx)

        # Add relations as edges
        for rel in relations:
            if len(rel) == 3:
                subj, pred, obj = rel[0].lower(), rel[1], rel[2].lower()
                self.graph.add_node(subj, label=rel[0])
                self.graph.add_node(obj, label=rel[2])
                self.graph.add_edge(subj, obj, relation=pred)
                self.graph.add_edge(obj, subj, relation=f"inv_{pred}")

        return f"Saved: '{fact_text}' ({len(entities)} entities, {len(relations)} relations)"

    def _fuzzy_match(self, query_entity, graph_node):
        """Check if a query entity matches a graph node (substring or word overlap)."""
        qe = query_entity.lower()
        node = graph_node.lower()
        # Substring containment
        if qe in node or node in qe:
            return True
        # Word overlap — if they share a significant word (3+ chars)
        qe_words = set(qe.split())
        node_words = set(node.split())
        shared = qe_words & node_words
        if any(len(w) >= 3 for w in shared):
            return True
        return False

    def search_graph(self, query, max_hops=2):
        """Search using graph traversal — extract entities, find connected facts."""
        query_entities = self._extract_query_entities(query)
        if not query_entities:
            return [], []

        entities = query_entities.get("entities", [])
        related = query_entities.get("related_entities", [])
        all_query_entities = entities + related

        # Find matching nodes in graph (fuzzy match)
        matched_nodes = set()
        for qe in all_query_entities:
            for node in self.graph.nodes():
                if node in self.STOP_NODES:
                    continue
                if self._fuzzy_match(qe, node):
                    matched_nodes.add(node)

        if not matched_nodes:
            return [], all_query_entities

        # Traverse graph from matched nodes up to max_hops
        # Skip STOP_NODES during traversal to avoid hub explosion
        reached_nodes = set()
        for start_node in matched_nodes:
            reached_nodes.add(start_node)
            # BFS up to max_hops
            frontier = {start_node}
            for hop in range(max_hops):
                next_frontier = set()
                for node in frontier:
                    for neighbor in self.graph.neighbors(node):
                        if neighbor not in reached_nodes and neighbor not in self.STOP_NODES:
                            next_frontier.add(neighbor)
                            reached_nodes.add(neighbor)
                frontier = next_frontier

        # Collect facts connected to reached nodes
        fact_indices = set()
        for node in reached_nodes:
            if node in self.entity_to_facts:
                for idx in self.entity_to_facts[node]:
                    fact_indices.add(idx)

        graph_results = []
        for idx in fact_indices:
            fact = self.facts[idx]["fact"]
            # Find the path that connected this fact
            connected_via = [n for n in self.facts[idx]["entities"] if n in reached_nodes]
            graph_results.append((fact, connected_via))

        return graph_results, all_query_entities

    def search_embedding(self, query, top_k=5, threshold=0.25):
        """Standard embedding search (same as previous scripts)."""
        if not self.facts:
            return []
        query_emb = get_embedding(query)
        scored = []
        for f in self.facts:
            sim = cosine_sim(query_emb, f["embedding"])
            if sim > threshold:
                scored.append((f["fact"], sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def search_combined(self, query, top_k=5):
        """Combined search: graph traversal + embedding search."""
        # Graph search
        graph_results, query_entities = self.search_graph(query)
        graph_facts = set(fact for fact, _ in graph_results)

        # Embedding search
        emb_results = self.search_embedding(query, top_k)
        emb_facts = set(fact for fact, _ in emb_results)

        # Combine, removing duplicates
        combined = []
        seen = set()

        # Graph results first (these are the ones embeddings miss)
        for fact, connected_via in graph_results:
            if fact not in seen:
                combined.append((fact, "graph", connected_via))
                seen.add(fact)

        # Then embedding results
        for fact, sim in emb_results:
            if fact not in seen:
                combined.append((fact, "embedding", sim))
                seen.add(fact)

        # Facts found by BOTH methods
        both = graph_facts & emb_facts

        return combined, graph_facts, emb_facts, both, query_entities

    def update(self, old_fact, new_fact):
        old_emb = get_embedding(old_fact)
        best_idx, best_sim = -1, 0
        for i, f in enumerate(self.facts):
            sim = cosine_sim(old_emb, f["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        if best_idx == -1 or best_sim < 0.5:
            return f"Could not find a memory matching: '{old_fact}'"

        old_text = self.facts[best_idx]["fact"]
        old_entities = self.facts[best_idx]["entities"]

        # Remove old entity mappings
        for entity in old_entities:
            if entity in self.entity_to_facts:
                self.entity_to_facts[entity] = [
                    idx for idx in self.entity_to_facts[entity] if idx != best_idx
                ]

        # Re-extract and store new fact
        extraction = self._extract_entities(new_fact)
        if extraction:
            new_fact_text = extraction.get("fact", new_fact)
            new_entities = [e.lower() for e in extraction.get("entities", [])]
            new_relations = extraction.get("relations", [])
        else:
            new_fact_text = new_fact
            new_entities = []
            new_relations = []

        self.facts[best_idx] = {
            "fact": new_fact_text,
            "embedding": get_embedding(new_fact_text),
            "entities": new_entities,
        }

        for entity in new_entities:
            self.graph.add_node(entity, label=entity)
            if entity not in self.entity_to_facts:
                self.entity_to_facts[entity] = []
            self.entity_to_facts[entity].append(best_idx)

        for rel in new_relations:
            if len(rel) == 3:
                subj, pred, obj = rel[0].lower(), rel[1], rel[2].lower()
                self.graph.add_edge(subj, obj, relation=pred)
                self.graph.add_edge(obj, subj, relation=f"inv_{pred}")

        return f"Updated: '{old_text}' → '{new_fact_text}'"

    def forget(self, fact):
        fact_emb = get_embedding(fact)
        best_idx, best_sim = -1, 0
        for i, f in enumerate(self.facts):
            sim = cosine_sim(fact_emb, f["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        if best_idx == -1 or best_sim < 0.5:
            return f"No memory found matching: '{fact}'"
        removed = self.facts[best_idx]
        for entity in removed["entities"]:
            if entity in self.entity_to_facts:
                self.entity_to_facts[entity] = [
                    idx for idx in self.entity_to_facts[entity] if idx != best_idx
                ]
        self.facts[best_idx] = None  # Mark as deleted (don't shift indices)
        return f"Forgot: '{removed['fact']}'"

    def list_all(self):
        active = [f for f in self.facts if f is not None]
        if not active:
            return "No memories stored."
        lines = []
        for f in active:
            entities_str = ", ".join(f["entities"][:5])
            lines.append(f"- {f['fact']}  [entities: {entities_str}]")
        return "\n".join(lines)

    def show_graph(self):
        if not self.graph.nodes():
            return "Graph is empty."
        lines = ["  Nodes: " + ", ".join(sorted(self.graph.nodes()))]
        lines.append("  Edges:")
        for u, v, data in self.graph.edges(data=True):
            rel = data.get("relation", "?")
            if not rel.startswith("inv_"):
                lines.append(f"    {u} --[{rel}]--> {v}")
        return "\n".join(lines)

    def _extract_entities(self, text):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{
                    "role": "user",
                    "content": EXTRACT_ENTITIES_PROMPT.format(text=text),
                }],
                max_tokens=300,
                temperature=0,
                response_format={"type": "json_object"},
            )
            return json.loads(response.choices[0].message.content)
        except (json.JSONDecodeError, Exception) as e:
            print(f"  [WARN] Entity extraction failed: {e}")
            return None

    def _extract_query_entities(self, query):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{
                    "role": "user",
                    "content": EXTRACT_QUERY_ENTITIES_PROMPT.format(text=query),
                }],
                max_tokens=200,
                temperature=0,
                response_format={"type": "json_object"},
            )
            return json.loads(response.choices[0].message.content)
        except (json.JSONDecodeError, Exception) as e:
            print(f"  [WARN] Query entity extraction failed: {e}")
            return None


# ═══════════════════════════════════════════════════════════════
# QUERY REWRITER (same as script 06/07)
# ═══════════════════════════════════════════════════════════════

REWRITE_PROMPT = """Your job is to rewrite the user's latest message into a SELF-CONTAINED query.

The user's message may be vague, use pronouns, or refer to things discussed earlier.

Using the recent conversation context below, rewrite the message so that someone
with NO context could understand exactly what the user means.

Rules:
- Output ONLY the rewritten message, nothing else
- If the message is already self-contained, return it as-is
- Preserve the user's intent — don't add or remove meaning
- Include relevant details from context that the raw message refers to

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
# TOOL DEFINITIONS
# ═══════════════════════════════════════════════════════════════

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": "Save an important fact about the user for future reference. "
                           "Use this when the user shares personal information, preferences, "
                           "plans, or constraints that might be useful later.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": "The atomic fact to remember"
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
                    "old_fact": {"type": "string", "description": "The outdated fact"},
                    "new_fact": {"type": "string", "description": "The corrected fact"}
                },
                "required": ["old_fact", "new_fact"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "forget_memory",
            "description": "Remove a memory that is no longer relevant.",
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

store = GraphMemoryStore()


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
# THE CHATBOT — Graph Memory + Rewriting + Hybrid Retrieval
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
  or complicate what the user is asking. If they do, FLAG IT DIRECTLY.
  Do NOT give a generic "yes" when your knowledge about the user suggests otherwise.
"""

print("=" * 65)
print("GRAPH MEMORY — Solving Multi-Hop with Entity Relationships")
print("=" * 65)

print("""
  This is the GRAPH MEMORY chatbot. Same hybrid approach as scripts 05-07,
  but memory is stored as entities + relationships in a graph (NetworkX).

  When you share facts, the system extracts entities and relationships.
  When you ask questions, it traverses the graph to find INDIRECTLY
  related facts — exactly what embedding search missed in script 07.

  Test the SAME scenarios that FAILED in script 07:

    1. "I signed a non-compete with TCS for 2 years"
       → (chat about other stuff)
       → "I got an offer from Infosys, should I take it?"

    2. "I'm severely allergic to cashews"
       → (chat about other stuff)
       → "Can you suggest a good kaju katli recipe?"

    3. "My daughter's annual day is on March 15th"
       → (chat about other stuff)
       → "Team wants to schedule offsite March 14-16"

  Watch the logs — you'll see:
    [GRAPH] Found via graph traversal (the ones embedding missed!)
    [EMBED] Found via embedding search
    [BOTH]  Found by both methods

  Type 'memories' to see stored facts with entities.
  Type 'graph' to see the full entity graph.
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
        print(f"\n  Memory store:")
        print(f"  {store.list_all()}")
        continue
    if user_input.lower() == "graph":
        print(f"\n  Entity graph:")
        print(store.show_graph())
        continue

    # ── Step 1: REWRITE the query ──
    context_messages = [m for m in messages[1:] if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
    rewritten = rewrite_query(user_input, context_messages)

    if rewritten.lower().strip() != user_input.lower().strip():
        print(f"  [REWRITE] \"{user_input}\" → \"{rewritten}\"")
    else:
        print(f"  [REWRITE] (no change needed)")

    # ── Step 2: Combined search (graph + embedding) ──
    combined, graph_facts, emb_facts, both_facts, query_entities = store.search_combined(rewritten)
    graph_only = graph_facts - emb_facts
    emb_only = emb_facts - graph_facts

    if query_entities:
        print(f"  [ENTITIES] Extracted from query: {query_entities}")

    if combined:
        if graph_only:
            print(f"  [GRAPH]  Found {len(graph_only)} memories via graph (embedding MISSED these!):")
            for fact, source, detail in combined:
                if source == "graph" and fact in graph_only:
                    via = ", ".join(detail) if isinstance(detail, list) else str(detail)
                    print(f"    ★ {fact}  (via: {via})")
        if both_facts:
            print(f"  [BOTH]   Found {len(both_facts)} memories by both methods:")
            for fact, source, detail in combined:
                if fact in both_facts and source == "graph":
                    print(f"    ● {fact}")
        if emb_only:
            print(f"  [EMBED]  Found {len(emb_only)} memories via embedding only:")
            for fact, source, detail in combined:
                if source == "embedding" and fact in emb_only:
                    print(f"    ○ {fact}  (sim: {detail:.3f})")
    elif store.facts:
        print(f"  [SEARCH] No relevant memories found.")

    # Build system prompt with ALL retrieved memories
    all_retrieved_facts = [fact for fact, _, _ in combined]
    system_prompt = SYSTEM_PROMPT_BASE
    if all_retrieved_facts:
        memories_text = "\n".join(f"- {fact}" for fact in all_retrieved_facts)
        system_prompt += f"\nRelevant memories about this user:\n{memories_text}\n"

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
# GRAPH MEMORY — How It Compares
# ═══════════════════════════════════════════════════════════════

print(f"""
{'='*65}
GRAPH MEMORY — Why It Catches What Embeddings Miss
{'='*65}

  The evolution across scripts:

  Script 05: Hybrid (auto-retrieve + agent storage)
             → Fixed "agent forgot to search"
  Script 06: + Query rewriting
             → Fixed "vague query" problem
  Script 07: Showed retrieval FAILURE on indirect queries
             → Embeddings can't do multi-hop reasoning
  Script 08: + Graph memory
             → Entities + relationships + traversal = multi-hop!

  How graph memory works:

    STORAGE:
      "I signed a non-compete with TCS for 2 years"
                    ↓ (LLM entity extraction)
      Entities: [User, TCS, non-compete, IT industry]
      Relations: [User]--signed-->[non-compete]
                 [non-compete]--is_with-->[TCS]
                 [TCS]--is_in-->[IT industry]

    RETRIEVAL:
      "Should I join Infosys?"
                    ↓ (LLM entity extraction)
      Entities: [Infosys]
      Related:  [IT industry, TCS, Wipro]  ← LLM adds these!
                    ↓ (graph traversal, 2 hops)
      Infosys → IT industry → TCS → non-compete
                    ↓
      Retrieved: "User has non-compete with TCS" ★

  ┌───────────────────┬──────────────┬──────────────┬──────────────┐
  │                   │ Embedding    │ Query        │ Graph        │
  │                   │ Only (05)    │ Rewrite (06) │ Memory (08)  │
  ├───────────────────┼──────────────┼──────────────┼──────────────┤
  │ "I'm allergic     │ ✓            │ ✓            │ ✓            │
  │  to peanuts" →    │              │              │              │
  │ "peanut recipes?" │              │              │              │
  ├───────────────────┼──────────────┼──────────────┼──────────────┤
  │ "yes, go ahead"   │ ✗            │ ✓            │ ✓            │
  │  (vague query)    │              │              │              │
  ├───────────────────┼──────────────┼──────────────┼──────────────┤
  │ "non-compete TCS" │ ✗            │ ✗            │ ✓            │
  │  → "join Infosys?"│              │              │              │
  ├───────────────────┼──────────────┼──────────────┼──────────────┤
  │ "allergic cashew" │ ✗            │ ✗            │ ✓            │
  │  → "kaju katli?"  │              │              │              │
  └───────────────────┴──────────────┴──────────────┴──────────────┘

  TRADEOFFS:
    + Catches indirect connections that embeddings miss entirely
    + Explainable — you can see WHY a memory was retrieved (path)
    + Works across languages/synonyms (LLM extracts related entities)

    - More LLM calls per turn (entity extraction on save AND query)
    - Graph quality depends on extraction quality
    - Doesn't scale to millions of facts (traversal gets expensive)
    - Graph can become noisy with too many generic entities

  WHO USES GRAPH MEMORY:
    - Microsoft GraphRAG — knowledge graph + community summaries
    - Mem0 v2 (deprecated) had graph mode
    - Zep — temporal knowledge graphs for conversation memory
    - Neo4j + LangChain — graph-based retrieval pipelines
    - Any system that needs multi-hop reasoning over stored facts
""")
