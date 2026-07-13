# The JSON tool-call loop

A ~300-line, dependency-free reproduction of a failure mode in tool-using LLM
agents: **give a model tools *and* tell it to finish with a bare JSON message,
and on some instructions it can't finish at all.** Instead of emitting the
final JSON, it burns round after round on junk tool calls until the agent
loop's iteration cap kills the request, with every token billed.

We hit this in production with `anthropic/claude-sonnet-5` (via OpenRouter)
powering an HTML page editor: a user asked for a trivial text change (split
the page title into a title plus a subtitle) and the agent spent 192 seconds
generating three unnecessary images and 17 model rounds before dying with
a 500.

> **How an agent loop works** (in case "17 model rounds" sounds odd): an LLM
> is a stateless request/response API, it can't run anything itself. When it
> replies with a tool call instead of an answer, the *application* executes
> the tool, appends the result to the conversation, and sends the whole thing
> back as a fresh (fully billed) request: "done, now what?" It's the model
> that decides each round whether to answer or call another tool; the app can
> only comply or give up after N rounds. This PoC's loop lives in
> `_run_rounds()` in `poc.py`.

## What the PoC shows

One miniature page-editor agent, one text-only instruction, three runs that
differ **only in how the model is allowed to finish**:

| Scenario | Tools in request | "You're done" contract | Result |
|---|---|---|---|
| **A** | 4 work tools | reply with exactly one JSON object | junk tool calls until the loop dies |
| **B** | none | reply with exactly one JSON object | clean JSON, first try |
| **C** | 4 work tools + `submit_answer` | call the `submit_answer` tool | clean finish, first try |

So the instruction isn't too hard (B solves it instantly), and tools aren't
poison by themselves (C has them all). The trap is specifically **"end your
turn with a plain structured message while tool-calling is on the table."**

## Same harness, eleven models

Scenario A, identical requests, via OpenRouter (`MODEL=...` reproduces this):

| Model | Scenario A behavior |
|---|---|
| `anthropic/claude-sonnet-5` | junk tool calls until the loop dies, every run |
| `anthropic/claude-opus-4.8` | 1 junk call, then recovers and answers |
| `anthropic/claude-fable-5` | 1 junk call, then recovers and answers |
| `anthropic/claude-haiku-4.5` | 1 junk call (empty arguments), then recovers |
| `anthropic/claude-sonnet-4.6` | clean answer, first try (4/4 runs) |
| `openai/gpt-5.6-sol` | clean answer, first try, strict JSON |
| `google/gemini-3.1-pro-preview` | clean answer, first try (JSON wrapped in prose) |
| `z-ai/glm-5.2` | clean answer, first try (JSON wrapped in prose) |
| `minimax/minimax-m3` | clean answer, first try |
| `deepseek/deepseek-v4-pro` | clean answer, first try |
| `qwen/qwen3.7-max` | clean answer, first try |

(sonnet-5 failed every run we made, 21/21 in the original investigation;
the other rows are 1-4 runs each, so read them as indicative, not exact.)

Two things stand out. The round-1 impulse to emit a junk tool call shows up
across the whole current Claude generation and nowhere else in the eleven
models tested. And what makes sonnet-5 pathological is not the impulse but
the inability to escape it: every other Claude course-corrects after one
wasted round. A recovered wobble still isn't free, though; it's an extra
billed request and, in a real agent, a pointless tool execution. Scenario C
was clean on every model tested.

## Why this happens (short version)

Models are heavily post-trained on agentic loops where "tools are present"
frames each turn as an action-selection step: call a tool, or you're not done
yet. Two learned priors collide with the bare-JSON contract:

1. Assistant messages whose whole content is one raw JSON object are rare in
   training *except as tool-call arguments*, so "emit structured JSON" and
   "call a tool" are nearly the same behavior, and the probability mass drains
   into the tool channel. None of the available tools fit the answer, so what
   comes out is a junk call.
2. In agentic training data, stopping with a plain message while tools are
   pending is usually a *mistake*. A model overfit to that pattern treats
   "just stop and answer" as low-probability. Prompt rules like "never emit
   a placeholder tool call" (present in scenario A!) don't survive contact.

Scenario C works *with* the prior instead of against it: finishing **is** a
tool call, whose arguments are the JSON you wanted all along.

## Run it

```sh
export OPENROUTER_API_KEY=sk-or-...   # https://openrouter.ai/keys
python3 poc.py        # all three scenarios (~10 requests, about $0.10)
python3 poc.py A      # just one scenario
```

Python 3.10+, standard library only. `MODEL=...` overrides the default
`anthropic/claude-sonnet-5`.

Every scenario writes a `transcript_<A|B|C>.json` with the receipts: the full
conversation exactly as the model saw it (including the fake tool results fed
back) and every raw response message verbatim. The run hard-stops after
`MAX_REQUESTS` LLM requests total (default 10, a full A+B+C run needs 7), so
a surprising model can't burn your credits.

Temperature is 0.2 and the failure reproduced 21/21 times in our testing,
but it's a probabilistic model behavior, not a guarantee. It is also
instruction-dependent: some asks sail through, others reliably sink.

## Notes

- The loop harness feeds junk tool calls *plausible fake results*, exactly
  like a real agent framework would. The model still won't finish.
- Scenario B's checker extracts the JSON if the model wraps it in a line of
  prose (the same recovery every real framework applies). That leniency makes
  the contrast honest: in B the answer is always *there*; in A there is
  nothing to recover, no `edits`, no `new_html`, in any round.
- Disabling extended reasoning does **not** fix it (we A/B-tested that first
  and were wrong); removing tools or adding a finish tool does.
- If you maintain an agent framework: consider a first-class final-answer
  tool for structured-output endpoints that also expose tools, and make your
  "stuck loop" circuit breaker direct the model *to that tool*. Message-
  shaped "just answer now" directives get ignored by a looping model.
- Portability gotcha found while testing: Gemini's API rejects tool schemas
  whose array parameters lack an "items" field (Anthropic and OpenAI accept
  a bare array). The submit_answer schema here declares items explicitly.
- The page content here is fictional; no real product or customer data.
