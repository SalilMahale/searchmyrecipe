"""
SearchMyRecipe Agent — CLAUDE version
=====================================
Same idea as agent.py (Gemini), ported to the Claude API. Lines marked  [vs Gemini]
show where the two providers differ — the agent LOOP itself is identical.

    YOU  ->  agent_claude.py (harness)  ->  Claude API (brain)
                   |  <- "tool_use: search_recipes({...})"
                   +->  SearchMyRecipe FastAPI  ->  results  ->  back to Claude  ->  answer

Run (two terminals, both in the repo root with .venv activated):
    1)  python -m uvicorn app.main:app --port 8000
    2)  pip install -r agent/requirements.txt
        set ANTHROPIC_API_KEY=your-key        (cmd)
        python agent\\agent_claude.py
"""

import json
import os
import sys

import anthropic
import requests

# ----------------------------------------------------------------------------
# 0. SETTINGS
# ----------------------------------------------------------------------------
SEARCH_API = "http://127.0.0.1:8000"
LLM_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")   # cheap + fast; try claude-sonnet-5-5 to compare
MAX_STEPS = 6                                                      # step cap: no infinite loops

# Prices in US$ per MILLION tokens (Claude Haiku 5.5, prompts under 100K tokens) — used to show cost.
PRICE_IN, PRICE_OUT = 0.10, 0.50

if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("Set your key first (cmd):  set ANTHROPIC_API_KEY=your-key")

# [vs Gemini] The Anthropic SDK has retry-with-backoff (429/5xx) and timeouts BUILT IN —
# we just configure them, instead of writing call_llm() ourselves.
client = anthropic.Anthropic(max_retries=4, timeout=60.0)


# ----------------------------------------------------------------------------
# 1. TOOLS — same plain Python functions as the Gemini version
# ----------------------------------------------------------------------------
RANKING_MODEL = None


def _best_ranking_model() -> str:
    models = [m["id"] for m in requests.get(f"{SEARCH_API}/meta", timeout=10).json()["models"]]
    return "hybrid" if "hybrid" in models else "bm25"


def _compact(card: dict) -> dict:
    """Context engineering: send the model only the fields it needs."""
    return {"doc_id": card["doc_id"], "name": card["name"], "cuisine": card["cuisine"],
            "diet": card["diet"], "total_time_mins": card["total_time"],
            "ingredients": card["ingredients"][:12], "url": card["url"]}


def search_recipes(query: str, diet: str = "", cuisine: str = "",
                   exclude: str = "", max_time_mins: int = 0) -> list[dict]:
    """TOOL 1: free-text search -> GET /search on your engine."""
    global RANKING_MODEL
    RANKING_MODEL = RANKING_MODEL or _best_ranking_model()
    params = {"q": query, "model": RANKING_MODEL, "top_k": 20,
              "diet": diet, "cuisine": cuisine, "exclude": exclude}
    r = requests.get(f"{SEARCH_API}/search", params=params, timeout=60)
    r.raise_for_status()
    results = r.json()["results"]
    if max_time_mins:
        results = [x for x in results if 0 < x["total_time"] <= max_time_mins]
    return [_compact(x) for x in results[:5]]


def what_can_i_cook(ingredients: list[str], diet: str = "", cuisine: str = "") -> list[dict]:
    """TOOL 2: 'I have these ingredients' -> POST /pantry on your engine."""
    body = {"ingredients": ingredients, "top_k": 5, "diet": diet, "cuisine": cuisine}
    r = requests.post(f"{SEARCH_API}/pantry", json=body, timeout=60)
    r.raise_for_status()
    out = []
    for x in r.json()["results"]:
        item = _compact(x)
        item["coverage"] = x["coverage"]
        item["missing_ingredients"] = x["missing"]
        out.append(item)
    return out


TOOLS = {"search_recipes": search_recipes, "what_can_i_cook": what_can_i_cook}   # dispatch table


# ----------------------------------------------------------------------------
# 2. TOOL DECLARATIONS — [vs Gemini] the schema key is "input_schema" (Gemini: "parameters")
# ----------------------------------------------------------------------------
DIET = {"type": "string", "enum": ["Vegetarian", "Non-Vegetarian"], "description": "Optional diet filter."}
CUISINE = {"type": "string",
           "description": "Optional cuisine filter, e.g. 'North Indian', 'South Indian', "
                          "'Maharashtrian', 'Bengali', 'Italian', 'Chinese', 'Continental'."}

TOOL_DECLARATIONS = [
    {
        "name": "search_recipes",
        "description": "Search the SearchMyRecipe database of 5,938 Indian recipes with a free-text "
                       "query (dish names, ingredients, styles like 'spicy', 'breakfast', "
                       "'high protein'). Returns the top 5 matches.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Short keyword-style search query."},
                "diet": DIET,
                "cuisine": CUISINE,
                "exclude": {"type": "string",
                            "description": "Optional comma-separated ingredients to avoid, e.g. 'onion, garlic'."},
                "max_time_mins": {"type": "integer",
                                  "description": "Optional maximum total cooking time in minutes."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "what_can_i_cook",
        "description": "Use when the user lists ingredients they ALREADY HAVE. Finds recipes they can "
                       "make, with coverage and the missing ingredients to buy.",
        "input_schema": {
            "type": "object",
            "properties": {
                "ingredients": {"type": "array", "items": {"type": "string"},
                                "description": "Ingredients the user has, e.g. ['potato', 'onion', 'paneer']."},
                "diet": DIET,
                "cuisine": CUISINE,
            },
            "required": ["ingredients"],
        },
    },
]

SYSTEM_PROMPT = """You are a friendly Indian cooking assistant built on the SearchMyRecipe search engine.
Rules:
- Recommend ONLY recipes returned by your tools. Never invent recipes, times or ingredients.
- Pick the right tool: search_recipes for descriptions/cravings, what_can_i_cook when the user
  lists ingredients they have. You may call tools several times (e.g. retry with a different
  query if results look poor).
- Search queries should be short keywords (e.g. 'paneer curry'), not full sentences.
- Reply with your top 2-3 picks: name, cooking time, and one line on why it fits.
  If you used what_can_i_cook, mention the missing ingredients. Keep it short, plain text."""

# Running totals so you can SEE billing happen
usage_total = {"in": 0, "out": 0}


# ----------------------------------------------------------------------------
# 3. THE AGENT LOOP — think -> act -> observe -> repeat (identical idea to the Gemini version)
# ----------------------------------------------------------------------------
def run_agent(history: list[dict]) -> str:
    for step in range(1, MAX_STEPS + 1):
        # THINK
        response = client.messages.create(
            model=LLM_MODEL,
            max_tokens=1024,                # [vs Gemini] Claude REQUIRES an output-length cap
            system=SYSTEM_PROMPT,           # [vs Gemini] system prompt is a top-level argument
            tools=TOOL_DECLARATIONS,
            messages=history,               # [vs Gemini] plain dicts: {"role": ..., "content": ...}
        )
        usage_total["in"] += response.usage.input_tokens       # tokens = what you pay for
        usage_total["out"] += response.usage.output_tokens
        history.append({"role": "assistant", "content": response.content})

        # [vs Gemini] Claude tells you WHY it stopped. "tool_use" = it wants a tool run.
        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        # ACT — every tool_use block in the reply is one tool request
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"   🔧 step {step}: {block.name}({json.dumps(block.input, ensure_ascii=False)})")
            try:
                if block.name not in TOOLS:
                    raise ValueError(f"unknown tool '{block.name}'")
                out = TOOLS[block.name](**block.input)
                print(f"      ↳ {len(out)} results")
                results.append({"type": "tool_result", "tool_use_id": block.id,   # [vs Gemini] tool_use_id
                                "content": json.dumps(out, ensure_ascii=False)})
            except Exception as e:                                               # errors go back to the model
                print(f"      ↳ error: {e}")
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": f"Error: {e}", "is_error": True})

        # OBSERVE — [vs Gemini] tool results are sent as a "user" message of tool_result blocks
        history.append({"role": "user", "content": results})

    return "Sorry, I couldn't finish that within the step limit."


# ----------------------------------------------------------------------------
# 4. CHAT — history persists across turns = short-term memory
# ----------------------------------------------------------------------------
def cost(tin: int, tout: int) -> float:
    return tin / 1_000_000 * PRICE_IN + tout / 1_000_000 * PRICE_OUT


def main() -> None:
    try:
        requests.get(f"{SEARCH_API}/meta", timeout=5)
    except requests.ConnectionError:
        sys.exit(f"Can't reach SearchMyRecipe at {SEARCH_API}. Start it first: python -m uvicorn app.main:app --port 8000")

    print(f"🍛 SearchMyRecipe Agent (Claude · {LLM_MODEL}) — type 'exit' to quit.\n")
    history: list[dict] = []
    while True:
        user = input("You: ").strip()
        if user.lower() in {"exit", "quit"}:
            break
        if not user:
            continue
        turn_start = len(history)
        before = dict(usage_total)
        history.append({"role": "user", "content": user})
        try:
            answer = run_agent(history)
            tin, tout = usage_total["in"] - before["in"], usage_total["out"] - before["out"]
            print(f"\nAgent: {answer}\n")
            print(f"   💰 this turn: {tin} in + {tout} out tokens ≈ ${cost(tin, tout):.5f}   "
                  f"| session: ${cost(usage_total['in'], usage_total['out']):.5f}\n")
        except anthropic.APIError as e:
            del history[turn_start:]
            print(f"\n⚠️  API error: {e}\n")

    print(f"Session total: {usage_total['in']} in + {usage_total['out']} out tokens "
          f"≈ ${cost(usage_total['in'], usage_total['out']):.5f}")


if __name__ == "__main__":
    main()
