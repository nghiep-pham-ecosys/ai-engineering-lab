# core

Code that two or more projects share. A project starts with its own code; a part moves here at its retro (gate G4),
with its tests. The client, the cassettes and the limiter came first, because every project needs them.

| File | What |
|---|---|
| `client.py` | `ChatClient`: chat completions against an OpenAI-compatible server. Always a live call. |
| `cassette.py` | `CassetteClient`: the same `chat`, answered from recorded JSON files. Replay is the default. |
| `limiter.py` | `TokenLimiter`: a tokens-per-minute and requests-per-minute budget for live calls. |

- Stdlib only. Run your code from the repo root, so that `import core` works.
- No project-specific prompt, data or threshold lives here.
- CI only replays recorded responses. A replay miss is an error, never a live call.
- No paid API and no key in the repo or in CI.

## Replay

This runs offline, from the recording in `cassettes/example/`:

```python
from core import CassetteClient, ChatRequest

request = ChatRequest(
    model="qwen2.5-coder:0.5b",
    messages=[{"role": "user", "content": "In one sentence: what is the band gap of a semiconductor?"}],
    max_tokens=120,
)
result = CassetteClient("core/cassettes/example").chat(request)
print(result.text, f"({result.usage.total_tokens} tokens)")
```

The recording shows that the plumbing works. It says nothing about the quality of the answer: the model is very small
and nobody checked the sentence.

## Record

Run the same code once in mode `record`, with a live client, on a machine that has the model:

```python
from core import ChatClient, TokenLimiter

live = ChatClient("http://localhost:11434/v1", limiter=TokenLimiter(tokens_per_minute=8000, requests_per_minute=30))
CassetteClient("core/cassettes/example", mode="record", live=live).chat(request)
```

- It calls the model only for requests that have no file yet. To record one again, delete its file first.
- Read the new files before you commit them. Prompts and answers are stored as they are, and this repo is public.
- The file holds the request, the answer, the usage, the date (UTC), the server URL and, from Ollama, the model digest.
  Headers are never stored. The format is in [ADR 0001](../docs/adr/0001-cassette-format.md).
- For a server that needs a key, pass the name of an environment variable: `ChatClient(url, api_key_env="NAME")`.

## Errors

All are a `ChatError`, except `RequestTooLarge` (a `ValueError`). Nothing is retried.

| Error | When |
|---|---|
| `CassetteMiss` | no recording; names the model, the short hash and the first words of the last message |
| `CassetteCorrupt` | a damaged or hand-edited cassette |
| `ServerUnreachable` | connection refused or lost, or timeout |
| `HTTPStatusError` | any status other than 2xx, redirects included; `.status` has the number |
| `BadResponse` | the body is cut short, is not JSON, or has no text, finish reason or usage |
| `TruncatedAnswer` | the model stopped at `max_tokens`; `.result` has the partial answer |
| `RequestTooLarge` | the estimate is larger than the whole budget per minute |

## Token budget

- **Window rule: sliding.** The calls that started in the last 60 s never add up to more than the budget. A call that
  does not fit waits. A bucket would allow a full burst plus the refill, which is more than the budget in one minute.
- **Estimate rule.** Digits and symbols count one token per byte and other text one token per 3 bytes. Add 8 per
  message, 24 per request for the chat template, and all of `max_tokens`.
- **Correction.** After the call, the reported usage replaces the estimate. A failed call keeps its estimate, because the
  server may have counted it.
- Replayed calls take nothing from the budget.

## Limits

- The estimate is a rule of thumb, checked against one model. It can be too low for other languages or tokenizers. The
  correction then takes the missing tokens from later calls, but that one call can still go over the budget.
- A large `max_tokens` reserves budget that the answer may not use. Set it close to what you need.
- The budget is per `TokenLimiter` object. Two processes do not see each other, and daily limits are not counted.
- The provider measures its minute on its own clock, when a request arrives. Leave a margin below its limit.
- `timeout` is for each wait on the connection, not for the whole call.
- The cassette key does not include the server. Use one folder per suite, and another folder to compare two servers.
- `temperature=0` and a fixed `seed` do not promise the same answer twice: the example gave 22 answer tokens when it was
  recorded and 24 in a later live call. Recording again can change results.
- A cassette that no code asks for any more is not reported.
- Text chat only: no streaming, tools or embeddings.
