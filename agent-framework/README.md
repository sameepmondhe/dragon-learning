# 🐉 agent-framework

A small AI agent framework, built from a blank file: a ReAct loop with a run record, tools behind one interface (local
or MCP), an LLM layer on LiteLLM, typed answers, callbacks at fixed points, tracing as OpenTelemetry-shaped spans, vector
search over web results, a context budget, sessions, and tools to explore files. Each piece was designed by Po (spec and
design), written by Claude, and judged by a fresh reviewer against a problem statement.

Inspired by *Build an AI Agent (From Scratch)*, Hur and Song (Manning, 2026).

```text
main.py          one entry point (below)
agent/           the framework
  record.py        RunRecord: every message, tool call and result of a run; state = a scratch pad
  tools.py         Tool, @tool (signature → schema), load_mcp_tools
  llm.py           LlmRequest (what to send), LlmClient (LiteLLM; a failed call returned, not raised;
                   a chat span per call, so the summariser's calls are traced too)
  agent.py         run → step → think → act; errors as results; final_answer for typed output;
                   callbacks before/after each LLM call and tool call, first value wins (to CHANGE a step)
                   an invoke_agent span per run, an execute_tool span per tool call
  tracing.py       Span, Tracer, ListTracer, get/set_tracer, current_span: the run as a tree of spans (to
                   WATCH it), OTel's GenAI names, content only when asked; off until a tracer is set
  session.py       Session (uuid, items and state of every run, created/updated) · BaseSessionManager:
                   abstract + async CRUD (create · get · update · delete) + get_or_create ·
                   InMemorySessionManager: a dict handing out copies, like a database
                   run(question, session_id=…): load before, update after (RunRecord.in_session shares the
                   session's items and state); no session_id → a one-off run
toolbox/         what the agent can call
  calc.py          add · subtract · multiply · divide
  search.py        search_web on Tavily: retries a 429, every failure as text
  relevant_search.py  search_web with full pages, cut to the passages relevant to the question; its token
                   report on its execute_tool span
  files.py         unzip · list · grep · read text / CSV / Excel · read_media_file (vision) · write_file;
                   a workspace per problem and user, found in context.state; output caps
rag/vector_search.py  VectorSearch: chunk (1,000 tokens, 20% overlap) · embed per source · cosine top-k ·
                   TokenReport
config.py        the context budget's settings: window, share (0.6), N, KEEP_RECENT; read at every call
budget/          a token budget per LLM call: the record stays whole, only the request is cut
  tokens.py        count_tokens: instructions + contents + tool definitions (tiktoken: an estimate on NIM)
  strategies.py    apply_sliding_window: the latest question + the last N, a tool call kept with its result
  optimizer.py     create_optimizer_callback(strategy, threshold): count, cut only when over; a budget span
  units.py         the raw tail: the last KEEP_RECENT items, a call never split from its result
  compaction.py    rung 1, no LLM: reads/searches → a reference naming file or query; a write's content → a
                   reference; on copies, recomputed every call; errors never relabelled
  summarisation.py rung 2: the agent's model summarises raw items since the bookmark, folded into the summary so far;
                   summary + bookmark in state["summary"]; a failure keeps the bookmark
  ladder.py        CompactThenSummarise: compact → count → still over? summarise; returns its note
                   (the agent's default budget)
servers/         calc and search over MCP (stdio): python -m servers.<name>
web/             Starlette page on 127.0.0.1:8765: chat + each question's span tree (steps: ⚑ budget,
                   ◆ LLM call, ⚙ tools; durations; the summariser inside its budget span);
                   a session per tab (sessionStorage), a one-off toggle, New / Delete session;
                   /api/sessions CRUD, a lock per session, unknown ids → 404
data/            make_sample.py → attachments/hiring.zip, budget.zip · workspaces/ (git-ignored)
checks/          done-when checks per feature, run live
```

## Run it (from this folder, with the root .venv)
```bash
python main.py "What is 1234 * 5678?"           # one question → a typed answer, its span tree, search token reports
python main.py                                   # browser chat: every LLM call and tool call as spans (--web also works)
python main.py --explore hiring.zip "question"   # explore an attachment from data/attachments/: record, spans, answer
python main.py --mcp "…"                         # web search from the MCP server instead of the local tool

python -m data.make_sample                       # rebuild the sample attachments
python -m checks.check_vector_search             # vector search
python -m checks.check_explore                   # file exploration
python -m checks.check_callbacks                 # callbacks
python -m checks.check_budget                    # context budget: the sliding window
python -m checks.check_compaction                # context budget: compact, then summarise
python -m checks.check_tracing                   # tracing: offline with a scripted model, then one live run
python -m checks.check_sessions                  # sessions: offline (CRUD, copies, revision), then live via the API
```
Models (the root .env): the LLM is `NVIDIA_MODEL` on NIM; embeddings `nvidia/nemotron-3.5-embed-1b` (asymmetric: passage /
query); vision `nvidia/nemotron-3.5-super-vl-120b-a12b`; search Tavily (`TAVILY_API_KEY`).

## What I found
**Models on NIM (Nemotron via LiteLLM)**
- Tool calls print as `ChatCompletionMessageToolCall` (OpenAI's SDK shows `ChatCompletionMessageFunctionToolCall`); ids
  look like `call-<uuid>`; a second call with no `tools=` but a history holding tool calls is accepted.
- With no tools, the same question came back in a different shape each run; with the tool, the final answer was stable.
- Forced tool use doesn't force a finish. With `output_type` set (`tool_choice="required"`), Nemotron often re-called
  tools it had already run (search · divide · search · divide…) and hit the step cap: 1 of 3 runs, then 0 of 2 in a
  reviewer's runs. An instruction fragment the agent adds itself ("finish by calling final_answer; don't repeat a call")
  took it to 6 of 7, most still repeating work first. The messages were checked and well formed (the answer was in the
  history after step 2). The cap is what ends those runs; naming `final_answer` in `tool_choice` on a repeat would force
  it (not tried).
- On "What is 12 * 34?" in typed mode, the model's reasoning says "I used the multiply tool and got 408. I should provide
  the final answer", and the same reply calls `multiply(12, 34)` again, four to six times in a row. Its reasoning and its
  action disagree, with a well-formed request each time (the 408 in the history, `final_answer` offered,
  `tool_choice: "required"`). Next to try: name `final_answer` in `tool_choice`, or keep "auto" with the finish
  instruction, and compare.
- NIM accepted one assistant message per tool call (two calls from one reply sent as two messages). OpenAI requires them
  merged into one; NIM accepting it is luck, not a contract.
- The model read `divide`'s docstring ("must not be zero") and refused to call it with 0, so the raise path was only seen
  with a scripted model. It also called `divide(363300, 42)` in parallel with the search meant to supply 363300: the
  number came from memory, not from the result.
- A scripted chat of five questions (12 steps): "(1234 + 4321) * 7" came back as `add` and `multiply(5555, 7)` **in the
  same reply**: the model did the addition itself and used the tool only to confirm it. "10 divided by 0" went straight
  to `final_answer`, with no `divide` call. Memory across turns held ("subtract 885 from that" →
  `subtract(38885, 885)`).
- The schema view caught a bug in `tool()`: called as `tool(f, name=…, description=…)` it dropped both options, so
  `final_answer` went to the model with an **empty description**. Fixed. The loop stayed: "12 * 34" then hit the cap
  twice running (39 and 50 `multiply` calls), while "(1234 + 4321) * 7" and a search-and-divide finished in 3 and 2.
- NIM (nemotron-3-ultra) on 1 Dec 2026: 70–110 s per call, and a 503 on about 1 call in 3. LiteLLM's `num_retries=3`
  still returned the first 503 within 3 s, so the retry lives in LlmClient instead (3 times at 2, 4, 8 s, each retry on
  the chat span).
- The first live trace showed the typed-run loop plainly: 10 steps, 13 minutes, `multiply` and `add` re-called on every
  step after the answer was in hand, two 503s among them, output None.

**Tools and MCP**
- MCP: an error raised in a server tool comes back as `is_error` with only "Error executing tool divide" (the reason is
  lost); a client that ignores `is_error` reads it as a normal result. A tool returning a list comes back as one JSON
  text per item, joined by newlines; a local tool returns the list itself.
- Local and MCP copies of a tool share a name (`search_web`, `add`); a name lookup silently keeps one. Checked at setup.
- A stdio server started by a relative script path *and* a `cwd` resolves the path from the `cwd` (doubled path,
  "Connection closed"). Servers here start as modules: `python -m servers.<name>` with `cwd` set.
- Reusing one record for a chat: `run(user_input, context)` continues a conversation, but `current_step` then counts the
  whole conversation, so `max_steps` has to be measured per call.

**Search (Tavily)**
- The same article came back twice (URL with and without `?op=1`), so 3 results gave 2 sources; another run returned one
  page twice in 3 results, and the model raised `max_results` to 5 on its own. `topic="news"` on a 2025 Nobel query
  returned two Wikipedia pages and a Facebook post.
- tavily-python maps HTTP 429 to `UsageLimitExceededError` (401 to `InvalidAPIKeyError`). If 429 means the monthly
  quota, a backoff retry won't help.

**RAG**
- Chunk size, measured (same search, "quantum computing", top 3):
  500 chars, one batch → 169 chunks, top score 0.324, 363 tokens sent (97.7% saved), 2 of 3 from one page.
  1,000 tokens, per source → 24 chunks, top score 0.133, 2,220 tokens sent (86.1% saved), 3 different pages.
  A sentence scoring 0.61 on its own scores 0.41–0.45 inside a 1,000-token chunk: the blur, in numbers.
- NVIDIA's embedding endpoint screens content: sources were rejected (422) in 2 of 3 live searches, so each source is
  embedded on its own and a rejected one is dropped, not the whole search.
- Cosine scores are model-specific: nemotron's sit lower than OpenAI's; compare rankings, not values.

**Exploring files**
- Given a missing zip in a shared workspace, the agent listed the folder, found another problem's archive and answered
  about it, confidently. Errors as text let it carry on; isolation (a workspace per problem and user) is what stops it
  carrying on to the wrong thing.
- unzip_file's reply lists the names, so the agent skips list_files on a flat archive; on nested ones it lists folders.
- A reviewer's 27-file archive: unzip → list → finance/ → one CSV of 27, the right answer, the 2023 decoy skipped.

## Known gaps
- Tracing: no OTel exporter yet (an `OTelTracer` sink handing spans to the SDK's batch processor, then a collector).
  Messages are stored in the provider's format, not OTel's parts format. Embedding and vision calls (labkit's client)
  and Tavily aren't spans yet. A before_llm callback that answers in the LLM's place leaves no chat span. The web
  server's tracer is process-wide, fine for one conversation per server.
- Streaming: the page draws a question's spans after its answer; a sink that pushes each span as it ends would draw
  the run as it happens.
- Nested output schemas: `$defs` end up under `properties.output`, so refs dangle.
- A failed LLM call without a schema still comes back as a text answer.
- search_web's own "Error: …" strings come back with status success.
- Typed runs (`output_type`) still often re-call a tool until the cap: 1 of 2 runs of "17 * 23" returned None, with or
  without callbacks.
- Context budget: the raw tail is never cut and nothing recounts after the summary, so a request can still go out over
  budget; a write's full arguments reach the summariser; the token count runs ~45% under NIM's.
- Callbacks: approval (a dangerous list, a person says y/n; async for the web) and an after_tool compressor matched by
  tool_call_id, both later. The loop doesn't check a callback's value: a str from after_tool goes into the record
  (tool calls left unanswered; _final crashes with output_type), a ToolResult from before_tool is nested as content, a
  str from before_llm crashes. A callback that raises ends the run; approval should fail closed.
- Sessions: a store that survives a restart (Postgres favoured for pgvector; Mongo to evaluate); the lost update (load
  whole → run → write whole: the per-session lock holds in one process only, so two workers on one session can
  overwrite a run); ownership (user_id never set, any id-holder can read a session). "Duplicate tab" copies
  sessionStorage, so the copy shares the session; a failed question's spans stay in the tracer; the lock lives in the
  server, not the manager; typed results reload as dicts; get_or_create is check-then-create; a reload doesn't redraw
  the earlier messages.
- Files: PDFs past page 5 are unreachable (no page parameter; only the vision model hears "first 5 of 8"); a dead end
  (nothing readable answers) ends in None, not "I couldn't read X".
