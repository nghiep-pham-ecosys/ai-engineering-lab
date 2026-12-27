# core

Code that two or more projects share. A project starts with its own code; a part moves here at its retro (gate G4),
with its tests.

Planned first: an OpenAI-compatible client with cassette record and replay, and a token limiter (issue 2).

- No project-specific prompt, data or threshold lives here.
- CI only replays recorded responses. A replay miss is an error, never a live call.
- No paid API and no key in the repo or in CI.
