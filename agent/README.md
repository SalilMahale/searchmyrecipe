# SearchMyRecipe Agent

A small tool-calling AI agent that uses the SearchMyRecipe engine as its tools, so you can ask for recipes in plain language:

> "I have potatoes, onion and paneer. What can I make in under 30 minutes, no garlic?"

```
YOU  ->  agent (harness)  ->  LLM (Claude or Gemini)
              |  <- tool call: search_recipes({...}) / what_can_i_cook({...})
              +->  SearchMyRecipe FastAPI (BM25 / hybrid)  ->  results  ->  back to the LLM  ->  answer
```

The LLM never touches the search engine directly. It only *asks* for a tool call (JSON), and the harness runs it against the local API and sends the results back.

## Two implementations, same loop

| File | Provider | Notes |
|---|---|---|
| `agent_claude.py` | Claude API (`anthropic` SDK) | Default model `claude-haiku-5-5` (override with `CLAUDE_MODEL`). Prints token usage and cost per turn. Lines marked `[vs Gemini]` show the API differences. |
| `agent.py` | Gemini API (`google-genai` SDK) | Default model `gemini-3.8-flash` (override with `GEMINI_MODEL`). Automatic function calling is turned off so the loop is visible. Includes hand-written exponential backoff. |

## Tools exposed to the model

| Tool | Calls | Purpose |
|---|---|---|
| `search_recipes(query, diet, cuisine, exclude, max_time_mins)` | `GET /search` | Free-text search, using the hybrid model when available and BM25 otherwise. Adds a client-side time filter. |
| `what_can_i_cook(ingredients, diet, cuisine)` | `POST /pantry` | Ingredient-based retrieval, returning coverage and missing ingredients. |

## Agent design notes

- **Think → act → observe loop**, capped at `MAX_STEPS = 6` tool rounds per question.
- **Context engineering:** result cards are cut down to the fields the model needs (`_compact`), which saves tokens.
- **Grounding:** the system prompt only allows recipes returned by the tools.
- **Tool errors go back to the model** so it can retry or explain, instead of the program crashing.
- **Multi-turn memory:** conversation history persists across turns. A failed turn is rolled back.

## Run

From the repo root, with the project's `.venv` activated:

```bash
# terminal 1: start the search engine
python -m uvicorn app.main:app --port 8000

# terminal 2: start the agent
pip install -r agent/requirements.txt
set ANTHROPIC_API_KEY=your-key          # Windows cmd  (PowerShell: $env:ANTHROPIC_API_KEY="your-key")
python agent/agent_claude.py
# or, for Gemini:
set GEMINI_API_KEY=your-key
python agent/agent.py
```

Type `exit` to quit. API keys are read from environment variables only. Never commit them.
