"""
SearchMyRecipe Agent — a tiny AI agent that uses YOUR search engine as its tool
===============================================================================

What this file shows, in ~150 lines:

    YOU  ──>  agent.py (this program, the "harness")  ──>  Gemini API (the LLM brain)
                    │                                          │
                    │  <── "please call search_recipes(...)" ──┘   (a tool call: just JSON)
                    │
                    └──>  SearchMyRecipe FastAPI (your project)  ──>  BM25 / hybrid results
                          (THIS program runs the tool, then sends the results back to Gemini)

The model never touches your search engine itself. It only *asks*; this program *does*.

Run (two terminals, both in the repo root with .venv activated):
    1)  uvicorn app.main:app --port 8000
    2)  pip install -r agent/requirements.txt
        $env:GEMINI_API_KEY="your-key"      (PowerShell)
        python agent/agent.py
"""

import json
import os
import sys
import time

import requests
from google import genai
from google.genai import types

# ----------------------------------------------------------------------------
# 0. SETTINGS
# ----------------------------------------------------------------------------
SEARCH_API = "http://127.0.0.1:8000"   # where your SearchMyRecipe server is running
LLM_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
                                        # to switch model without editing code (cmd):
                                        #   set GEMINI_MODEL=<another model name from Google AI Studio>
MAX_STEPS = 6                           # safety cap: max tool rounds per question (no infinite loops)

# The API key is read from the GEMINI_API_KEY environment variable (never hard-code it!)
if not os.environ.get("GEMINI_API_KEY"):
    sys.exit("Set your key first:  PowerShell ->  $env:GEMINI_API_KEY=\"your-key\"")

# this object talks to the Gemini API over HTTPS.
# TIMEOUT: give up on any single request after 60 s instead of hanging forever.
client = genai.Client(http_options=types.HttpOptions(timeout=60_000))   # milliseconds


# ----------------------------------------------------------------------------
# 1. TOOLS — ordinary Python functions. They call YOUR FastAPI endpoints.
#    The LLM can't run these. It can only ask us to run them.
# ----------------------------------------------------------------------------
def _best_ranking_model() -> str:
    """Use the hybrid (BM25 + MiniLM) model if your server has it, else plain BM25."""
    models = [m["id"] for m in requests.get(f"{SEARCH_API}/meta", timeout=10).json()["models"]]
    return "hybrid" if "hybrid" in models else "bm25"


RANKING_MODEL = None                    # decided on first use


def _compact(card: dict) -> dict:
    """Your API returns big result cards. Send the LLM only what it needs:
    fewer tokens = cheaper, faster, and less to get confused by (context engineering!)."""
    return {
        "doc_id": card["doc_id"],
        "name": card["name"],
        "cuisine": card["cuisine"],
        "diet": card["diet"],
        "total_time_mins": card["total_time"],
        "ingredients": card["ingredients"][:12],
        "url": card["url"],
    }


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
    if max_time_mins:                   # your API has no time filter, so we add one here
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
        item["coverage"] = x["coverage"]            # fraction of the recipe you can already make
        item["missing_ingredients"] = x["missing"]  # what you'd still need to buy
        out.append(item)
    return out


# Registry: the name the LLM uses  ->  the real Python function we run
TOOLS = {"search_recipes": search_recipes, "what_can_i_cook": what_can_i_cook}


# ----------------------------------------------------------------------------
# 2. TOOL DECLARATIONS — what the LLM is TOLD about each tool (name, description,
#    JSON Schema of the arguments). The model reads the descriptions to decide
#    WHEN to call a tool and WHAT arguments to fill in. Good descriptions = good agent.
# ----------------------------------------------------------------------------
DIET = {"type": "string", "enum": ["Vegetarian", "Non-Vegetarian"],
        "description": "Optional diet filter."}
CUISINE = {"type": "string",
           "description": "Optional cuisine filter, e.g. 'North Indian', 'South Indian', "
                          "'Maharashtrian', 'Bengali', 'Italian', 'Chinese', 'Continental'."}

TOOL_DECLARATIONS = [
    {
        "name": "search_recipes",
        "description": "Search the SearchMyRecipe database of 5,938 Indian recipes with a free-text "
                       "query (dish names, ingredients, styles like 'spicy', 'breakfast', "
                       "'high protein'). Returns the top 5 matches.",
        "parameters": {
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
        "parameters": {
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

# ----------------------------------------------------------------------------
# 3. SYSTEM PROMPT — standing instructions for the whole conversation
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a friendly Indian cooking assistant built on the SearchMyRecipe search engine.
Rules:
- Recommend ONLY recipes returned by your tools. Never invent recipes, times or ingredients.
- Pick the right tool: search_recipes for descriptions/cravings, what_can_i_cook when the user
  lists ingredients they have. You may call tools several times (e.g. retry with a different
  query if results look poor).
- Search queries should be short keywords (e.g. 'paneer curry'), not full sentences.
- Reply with your top 2-3 picks: name, cooking time, and one line on why it fits.
  If you used what_can_i_cook, mention the missing ingredients."""

CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
    # The SDK can run tools automatically, but we turn that OFF so you can SEE the loop.
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    temperature=0.3,                    # low randomness: we want reliable tool use
)


# ----------------------------------------------------------------------------
# 4. THE AGENT LOOP — the heart of every agent:  think -> act -> observe -> repeat
# ----------------------------------------------------------------------------
def call_llm(history: list[types.Content], retries: int = 4):
    """Call Gemini, retrying with EXPONENTIAL BACKOFF on temporary errors:
    503 (model overloaded) and 429 (rate limit). Waits 2s, 4s, 8s, 16s."""
    for attempt in range(retries + 1):
        try:
            return client.models.generate_content(model=LLM_MODEL, contents=history, config=CONFIG)
        except Exception as e:
            temporary = any(code in str(e) for code in ("500", "503", "504", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED", "INTERNAL", "timed out"))
            if not temporary or attempt == retries:
                raise
            wait = 2 ** (attempt + 1)
            print(f"   ⏳ Gemini busy ({str(e)[:3]}), retrying in {wait}s...")
            time.sleep(wait)


def run_agent(history: list[types.Content]) -> str:
    for step in range(1, MAX_STEPS + 1):
        # THINK: send the whole conversation + tool list to the LLM
        response = call_llm(history)
        history.append(response.candidates[0].content)     # remember what the model said

        calls = response.function_calls or []
        if not calls:                                       # no tool requested -> final answer
            return response.text

        # ACT: the model asked for tool(s). WE run them.
        result_parts = []
        for call in calls:
            args = dict(call.args or {})
            print(f"   🔧 step {step}: {call.name}({json.dumps(args, ensure_ascii=False)})")
            try:
                if call.name not in TOOLS:
                    raise ValueError(f"unknown tool '{call.name}'")
                result = TOOLS[call.name](**args)
                payload = {"results": result}
                print(f"      ↳ {len(result)} results")
            except Exception as e:                          # tool errors go BACK to the model
                payload = {"error": str(e)}                 # so it can retry or explain
                print(f"      ↳ error: {e}")
            result_parts.append(types.Part(function_response=types.FunctionResponse(
                name=call.name, response=payload, id=call.id)))

        # OBSERVE: send the tool results back as the next message, then loop
        history.append(types.Content(role="user", parts=result_parts))

    return "Sorry, I couldn't finish that within the step limit."


# ----------------------------------------------------------------------------
# 5. CHAT — `history` lives across turns: that's the agent's short-term memory
# ----------------------------------------------------------------------------
def main() -> None:
    try:
        requests.get(f"{SEARCH_API}/meta", timeout=5)
    except requests.ConnectionError:
        sys.exit(f"Can't reach SearchMyRecipe at {SEARCH_API}. Start it first: uvicorn app.main:app --port 8000")

    print("🍛 SearchMyRecipe Agent — ask me anything about what to cook. Type 'exit' to quit.\n")
    history: list[types.Content] = []
    while True:
        user = input("You: ").strip()
        if user.lower() in {"exit", "quit"}:
            break
        if not user:
            continue
        turn_start = len(history)
        history.append(types.Content(role="user", parts=[types.Part(text=user)]))
        try:
            print(f"\nAgent: {run_agent(history)}\n")
        except Exception as e:                              # e.g. 429 quota, bad key, network
            del history[turn_start:]                        # forget the failed turn
            print(f"\n⚠️  API error: {e}\n")


if __name__ == "__main__":
    main()
