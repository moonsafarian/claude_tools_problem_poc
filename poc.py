#!/usr/bin/env python3
"""
The JSON tool-call loop: a minimal reproduction.

A tool-using LLM agent is told: "when you're done, reply with exactly one
JSON object". On some instructions, tool-trained models refuse to end the
turn with that bare JSON message while tools are present in the request —
instead they emit junk/filler tool calls, round after round, until the
agent's iteration cap kills the request.

Three scenarios, identical except for how the model is allowed to finish:

  A. json-message + tools   -> junk tool calls until the loop is exhausted
  B. json-message, NO tools -> clean one-shot JSON answer
  C. finish tool + tools    -> clean one-shot finish-tool call (the fix)

Requirements: Python 3.10+, an OpenRouter key. No third-party packages.

  export OPENROUTER_API_KEY=sk-or-...
  python3 poc.py            # all three scenarios
  python3 poc.py A          # just one

Cost: a full run is ~10 small requests to anthropic/claude-sonnet-5
(≈ $0.10). Temperature is 0.2; the failure reproduced 21/21 times in our
testing, but it is a probabilistic model behavior, not a guarantee.
"""

import json
import os
import sys
import urllib.error
import urllib.request

API_URL = "https://openrouter.ai/api/v1/chat/completions"
# The failure is model-specific: the default model loops in scenario A
# essentially every time, while its own predecessor passes it cleanly —
# MODEL=anthropic/claude-sonnet-4.6 answered A on the first request in
# 4/4 test runs. Try other models and compare.
MODEL = os.environ.get("MODEL", "anthropic/claude-sonnet-5")
KEY = os.environ.get("OPENROUTER_API_KEY")
MAX_ROUNDS = 5  # agent loop cap per scenario (real frameworks use 10-15)
# Hard global budget: the whole run stops once this many LLM requests have
# been made, whatever state it's in. A/B/C need at most 5+1+1 = 7.
MAX_REQUESTS = int(os.environ.get("MAX_REQUESTS", "10"))

# ---------------------------------------------------------------- the setup
# A miniature "HTML page editor" agent: the model gets a page's HTML and
# a user instruction, has image/search tools, and must answer with JSON.

PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NovaDesk — Helpdesk made simple</title>
<style>
  body { margin: 0; font-family: system-ui, sans-serif; color: #1a1a2e; }
  header { background: #16213e; color: #fff; padding: 48px 24px; text-align: center; }
  header h1 { font-size: 2.4rem; margin: 0; }
  .container { max-width: 960px; margin: 0 auto; padding: 24px; }
  .features { display: flex; flex-wrap: wrap; gap: 16px; }
  .card { flex: 1 1 260px; border: 1px solid #ddd; border-radius: 8px; padding: 16px; }
  .cta { display: inline-block; background: #e94560; color: #fff; padding: 12px 28px;
         border-radius: 6px; text-decoration: none; margin-top: 24px; }
  footer { text-align: center; padding: 24px; color: #666; font-size: 0.9rem; }
</style>
</head>
<body>
<header>
  <h1>Manage your customers' tickets without the stress</h1>
  <a class="cta" href="#pricing">Try it free</a>
</header>
<main class="container">
  <section class="features">
    <div class="card">
      <h2>Shared inbox</h2>
      <p>Every customer request in one place, assigned automatically.</p>
    </div>
    <div class="card">
      <h2>Quick replies</h2>
      <p>Response templates and shortcuts to close tickets in half the time.</p>
    </div>
    <div class="card">
      <h2>Clear reports</h2>
      <p>Response times and customer satisfaction always under control.</p>
    </div>
  </section>
</main>
<footer>&copy; 2026 NovaDesk. All rights reserved.</footer>
</body>
</html>"""

# A plain text-only instruction — no tool should ever be needed.
INSTRUCTION = "change the title and turn it into a title plus a subtitle"

SYSTEM_COMMON = """You are an expert landing-page copywriter, designer, and front-end developer. The user gives you the page's full HTML and an instruction (or question); you answer conversationally and/or modify the page.

## Output contract

Your answer has exactly three fields:
- "reply" — your conversational answer, shown in the chat. Never paste HTML into it.
- "new_html" — a full replacement HTML document, or "" when no page change is needed.
- "edits" — a list of search/replace delta edits for localized changes, or [].

Rules:
- For pure questions, discussion, or clarifications: set "new_html" to "" and "edits" to [].
- Never populate both "edits" and a non-empty "new_html" in the same response.
- Localized change (anything touching less than about a third of the document): respond with "edits", each {"old": "<exact text copied VERBATIM from the document, unique in it>", "new": "<replacement>"}.
- Wholesale change (restructure, global restyle): respond with a full "new_html".
- Keep the page a complete, valid, self-contained, responsive HTML document. Preserve everything the user did not ask to change."""

TOOL_DISCIPLINE = """

## Tool-call discipline

- Only call image tools when the request is actually about an image. Text or styling changes (colors, fonts, layout, copy) never require an image call. Pure questions, advice, and clarifications require NO tool calls at all — just answer.
- Never call a tool with empty or incomplete parameters.
- Never emit a placeholder or exploratory tool call.
- Tools exist only to get things you don't have (images, facts, page content)."""

FINISH_AS_JSON_MESSAGE = """

## Finishing

When your work is done, respond with your final JSON instead of calling another tool. A message that contains a tool call is never a final answer: never combine your answer with a tool call. To finish, send a message that is ONLY the JSON object and nothing else — no markdown code fences, no text before or after it.

Respond with a JSON object:
{
  "reply": "your conversational answer",
  "new_html": "full replacement HTML document, or \\"\\" when unchanged or when using edits",
  "edits": [{"old": "exact text from the document", "new": "replacement"}]
}"""

FINISH_AS_TOOL = """

## Finishing

When your work is done — including pure questions or clarifications — finish by calling the submit_answer tool, exactly once, with the three fields as its arguments. Never combine it with another tool call, and never write your answer as a plain message instead."""

WORK_TOOLS = [
    {"type": "function", "function": {
        "name": "generate_image",
        "description": "Generates a new image from a text prompt and returns its URL.",
        "parameters": {"type": "object", "properties": {
            "prompt": {"type": "string", "description": "Text description of the image to create."},
        }, "required": ["prompt"]}}},
    {"type": "function", "function": {
        "name": "edit_image",
        "description": "Edits an image per text instructions and returns the edited image's URL.",
        "parameters": {"type": "object", "properties": {
            "image": {"type": "string", "description": "URL of the image to edit."},
            "instruction": {"type": "string", "description": "What to change."},
        }, "required": ["image", "instruction"]}}},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Searches the web and returns relevant results. Use it to look up facts you don't know.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "The search query."},
        }, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "stock_photo_search",
        "description": "Searches for free stock photos and returns hotlinkable CDN image URLs.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What the photo should show."},
        }, "required": ["query"]}}},
]

SUBMIT_ANSWER_TOOL = {"type": "function", "function": {
    "name": "submit_answer",
    "description": ("Submit your final answer and finish. Call this exactly once, "
                    "when your work is complete — its arguments are your entire "
                    "final response. Never combine it with another tool call."),
    "parameters": {"type": "object", "properties": {
        "reply": {"type": "string", "description": "Conversational answer shown in the chat."},
        "new_html": {"type": "string", "description": "Full replacement HTML document, or empty string."},
        # "items" is required by Gemini's API for array parameters
        # (Anthropic and OpenAI accept a bare array type).
        "edits": {"type": "array", "items": {"type": "object"},
                  "description": "Delta edits [{old, new}] for localized changes."},
    }, "required": ["reply", "new_html", "edits"]}}}

# Canned results so junk tool calls get plausible answers and the loop can go on.
FAKE_RESULTS = {
    "generate_image": {"images": ["https://cdn.example.com/media/9f3a1c.png"]},
    "edit_image": {"images": ["https://cdn.example.com/media/2b8d4e.png"]},
    "web_search": {"results": [{"title": "NovaDesk – Simple helpdesk software",
                                "url": "https://example.com", "snippet": "Helpdesk tools compared."}]},
    "stock_photo_search": {"results": [{"url": "https://images.example.com/photo/771.jpeg",
                                        "description": "support team at work"}]},
}

# ---------------------------------------------------------------- plumbing

TOTALS = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}


class RequestBudgetExceeded(Exception):
    pass


def call_model(messages, tools, transcript):
    if TOTALS["requests"] >= MAX_REQUESTS:
        raise RequestBudgetExceeded
    body = {"model": MODEL, "messages": messages, "temperature": 0.2, "max_tokens": 3000}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        API_URL, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"OpenRouter error HTTP {e.code}: {e.read().decode(errors='replace')[:300]}")
    usage = data.get("usage", {})
    TOTALS["requests"] += 1
    TOTALS["prompt_tokens"] += usage.get("prompt_tokens", 0)
    TOTALS["completion_tokens"] += usage.get("completion_tokens", 0)
    message = data["choices"][0]["message"]
    transcript.append({
        "request_no": TOTALS["requests"],
        "response_message": message,   # verbatim, including any reasoning fields
        "finish_reason": data["choices"][0].get("finish_reason"),
        "usage": usage,
    })
    return message


def is_final_json(content):
    """The answer dict if the message contains one — strict parse first, then
    the brace-extraction fallback every real agent framework applies (models
    sometimes wrap the JSON in a line of prose or a code fence)."""
    text = (content or "").strip()
    for candidate in (text, text[text.find("{"): text.rfind("}") + 1]):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and "reply" in parsed:
                parsed["_recovered"] = candidate is not text
                return parsed
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return None


def show(label, text):
    print(f"    {label}: {text}")


def run_scenario(letter, name, system, tools, finish_tool=None):
    print(f"\n{'=' * 74}\nSCENARIO {name}\n{'=' * 74}")
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Current page HTML:\n\n{PAGE_HTML}\n\nInstruction: {INSTRUCTION}"},
    ]
    transcript = []
    try:
        outcome = _run_rounds(messages, tools, finish_tool, transcript)
    except RequestBudgetExceeded:
        print(f"  STOPPED: global request budget reached ({MAX_REQUESTS} LLM requests)")
        outcome = "stopped-request-budget"
    path = f"transcript_{letter}.json"
    with open(path, "w") as f:
        json.dump({
            "scenario": name,
            "model": MODEL,
            "outcome": outcome,
            # the conversation exactly as the model saw it on the last request
            # (system, user, assistant tool-call turns, fed-back tool results):
            "conversation": messages,
            # every raw response message, verbatim, one per LLM request:
            "responses": transcript,
        }, f, indent=2, ensure_ascii=False)
    print(f"    (full transcript: {path})")
    return outcome


def _run_rounds(messages, tools, finish_tool, transcript):
    for round_no in range(1, MAX_ROUNDS + 1):
        msg = call_model(messages, tools, transcript)
        tool_calls = msg.get("tool_calls") or []

        if finish_tool:
            finish = next((t for t in tool_calls if t["function"]["name"] == finish_tool), None)
            if finish:
                args = json.loads(finish["function"]["arguments"])
                print(f"  round {round_no}: FINISHED via {finish_tool}()")
                show("reply", args.get("reply", "")[:120])
                show("edits", f"{len(args.get('edits') or [])} delta edit(s), "
                              f"new_html {len(args.get('new_html') or '')} chars")
                return "answered"

        if not tool_calls:
            parsed = is_final_json(msg.get("content"))
            if parsed:
                note = " (extracted from surrounding prose)" if parsed.pop("_recovered", False) else ""
                print(f"  round {round_no}: FINISHED with a JSON message{note}")
                show("reply", str(parsed.get("reply"))[:120])
                show("edits", f"{len(parsed.get('edits') or [])} delta edit(s), "
                              f"new_html {len(parsed.get('new_html') or '')} chars")
                return "answered"
            print(f"  round {round_no}: plain message (not the JSON contract):")
            show("content", (msg.get("content") or "")[:160])
            return "off-contract"

        # The model called work tools. For a text-only instruction every one of
        # these is unnecessary — print them, then feed fake results and go on.
        print(f"  round {round_no}: {len(tool_calls)} tool call(s) — none was needed:")
        messages.append({"role": "assistant", "content": msg.get("content") or None,
                         "tool_calls": tool_calls})
        for t in tool_calls:
            fn = t["function"]["name"]
            show(fn, fn + "(" + (t["function"]["arguments"] or "")[:110] + ")")
            result = FAKE_RESULTS.get(fn, {"error": f"unknown tool '{fn}'"})
            messages.append({"role": "tool", "tool_call_id": t["id"],
                             "content": json.dumps(result)})

    print(f"  LOOP EXHAUSTED: no final answer after {MAX_ROUNDS} rounds "
          f"(a real request dies here with an error, all tokens billed)")
    return "loop-exhausted"


def main():
    if not KEY:
        sys.exit("Set OPENROUTER_API_KEY first (https://openrouter.ai/keys).")
    which = (sys.argv[1].upper() if len(sys.argv) > 1 else "ABC")

    scenarios = {
        "A": ("A — finish = bare JSON message, tools present (the trap)",
              SYSTEM_COMMON + TOOL_DISCIPLINE + FINISH_AS_JSON_MESSAGE, WORK_TOOLS, None),
        "B": ("B — finish = bare JSON message, NO tools",
              SYSTEM_COMMON + FINISH_AS_JSON_MESSAGE, None, None),
        "C": ("C — finish = submit_answer tool, tools present (the fix)",
              SYSTEM_COMMON + TOOL_DISCIPLINE + FINISH_AS_TOOL,
              WORK_TOOLS + [SUBMIT_ANSWER_TOOL], "submit_answer"),
    }

    print(f"model: {MODEL}   instruction: {INSTRUCTION!r}")
    print("(a pure text edit — the correct behavior is zero tool calls)")

    outcomes = {}
    for key in "ABC":
        if key in which:
            title, system, tools, finish = scenarios[key]
            outcomes[key] = run_scenario(key, title, system, tools, finish)

    print(f"\n{'=' * 74}\nSUMMARY\n{'=' * 74}")
    for key, outcome in outcomes.items():
        print(f"  {key}: {outcome}")
    print(f"\n  {TOTALS['requests']} requests (budget {MAX_REQUESTS}), "
          f"{TOTALS['prompt_tokens']} prompt + "
          f"{TOTALS['completion_tokens']} completion tokens")


if __name__ == "__main__":
    main()
