# Part D: LLM Dispatcher

## Architecture

The natural-language path uses Gemini through LangChain. `GOOGLE_API_KEY` is
loaded from the process environment or the ignored local `.env` file. The
configured model is controlled by `GEMINI_MODEL` and `config.py`. The
dispatcher reports the model used for each answer. If Gemini is unavailable,
the request fails clearly. A deterministic parser is not presented as a real
LLM.

`part_d/interface.py` is the dispatcher and validation boundary. The dispatcher
turns a request into one tool name and JSON argument object. The tools call the
existing world and Part B code:

| Tool | What it does | Checks before execution |
| --- | --- | --- |
| `plan_route` | Calls BFS, UCS, Greedy, or A* over the generated grid, with optional ordered stop visits | Start and stops must be free cells; algorithm, stop order, cost limit, fog radius, mud rule, and one-way option are checked |
| `simulate` | Plans and executes legal moves, applies the requested slip rate, and replans after unexpected movement, with optional ordered stops | Cells, algorithm, stop order, seed, slip probability, and movement legality are checked |
| `observe_fog` | Returns the actual sensor observation for the requested position and radius | Position and radius must be inside the generated grid bounds |

Flood arguments are not part of this assigned-twist interface. Fog is the
custom tool because it is an assigned environmental twist. One-way planning
uses the same deterministic directed edge generator as the world model.

## Validation and failure measures

The experiment compares 20 instance-derived requests with validation enabled
and disabled. The dispatcher records the requested tool, selected tool,
arguments, model, result, cache status, and runtime. The `wrong_tool`,
`invented_arguments`, `ignored_constraints`, and `validation_rejected` columns
make failures inspectable. Even with the explicit validation prompt disabled,
tool execution still validates safety-critical values. The comparison tests
the value of the preflight validation step, not unsafe execution.

The direct comparison calls the same planner or simulator with the model's
parsed arguments. This checks that the answer is based on executable project
results rather than a language-model claim. Tool call count includes only the
selected tool, not log events.

## Traces and agent cycle

`results/trace_1.txt` and `trace_2.txt` are written only when two
actual Gemini requests produce tool calls and observations. A trace contains
the request, selected tool, arguments, and observed result. It stores a brief
decision summary, not private model reasoning. If Gemini cannot answer, no
LLM trace is manufactured.

| Cycle step | Dispatcher event |
| --- | --- |
| Sense | Receives and logs the user's request and generated instance ID |
| Reason | Gemini selects a tool and arguments; the validation layer checks them |
| Act | The tool calls the real planner, fog sensor, or movement simulator |

## Experiments and files

Run `python run_all.py`. It writes `results/part_d_llm_raw.csv`,
`part_d_events.jsonl`, traces only for completed real model runs, and a
dispatcher figure that marks unavailable data explicitly. Successful
responses are cached by model, request text, and validation setting. Cached
provider errors are discarded and retried, not presented as model responses.
If all configured models are unavailable, the first attempted setting is
recorded, remaining settings are marked `not_attempted_provider_unavailable`,
and the pipeline continues without mock results.

### Latest live evaluation

The final run confirmed the API key was configured without printing it, DNS
resolved, and Google's model-list endpoint reported generation support for
the configured primary and fallback models. The primary model reached its
quota during the run, so cached real responses and the configured
`gemini-3.5-flash-lite` fallback were used. The final CSV contains 40 attempted
settings for 20 distinct requests, with a recorded real answering model on
every row.

In the historical saved run (before the independent-baseline correction),
with validation enabled, 16 of 20 tool executions succeeded (80 percent),
mean successful route or simulation cost was 86.0, and there were 20 selected
tool calls. With validation disabled, 16 of 20 succeeded, mean successful
cost was also 86.0, and there were 20 selected tool calls. Direct execution
of the same parsed arguments matched the LLM tool outcome on all 20 requests
in each setting, including the four genuinely infeasible ordered routes.
There were no wrong tool selections, invented arguments, ignored constraints,
or preflight validation rejections in this sample. The two traces are from
different real requests and contain the tool call and observed result, not
private model reasoning. No validation benefit was observed in that sample.
The old direct comparison replayed the model's own arguments, so it does not
establish independent task accuracy. The updated experiment executes the
manually specified expected arguments, explicitly preserves required delivery
order in simulations, and distinguishes task success from tool execution.
Regenerate the results with valid Gemini access before reporting the updated
comparison. Existing CSVs and traces are historical evidence, not results of
the corrected protocol.

Run the tool tests with:

```powershell
python -m unittest tests.test_part_d tests.test_run_all -v
```

## Limitations

Live success depends on Google's current model availability, project quota,
and network access. The 20-request evaluation uses one generated request set,
so it is a demonstration and not a broad language benchmark. The independent
direct comparison measures task outcomes; it does not evaluate private model
reasoning. A separate challenging request set is needed to establish whether
validation improves accuracy or prevents hallucinated arguments.
