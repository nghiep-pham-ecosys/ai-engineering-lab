# ADR 0001: one JSON file per recorded call

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

CI may only replay recorded model answers (ecosys ADR 0004). An eval has 20 to 50 tasks, prompts change often, and
reviewers read the recordings in a pull request.

## Decision

- One file per call, in one folder per suite: `<folder>/<first 16 hex digits of the hash>.json`.
- The hash is SHA-256 over the request body that is sent (model, messages, `max_tokens`, `temperature`, `seed`), as JSON
  with sorted keys. The body holds everything the client sends that can change the answer.
- The file is indented JSON with a fixed field order: `request_sha256`, `recorded` (date, server, model digest),
  `request`, `response` (text, finish reason, model, usage). It holds no headers.
- Replay checks the hash and compares the stored request with the asked one. A mismatch is an error.
- The server is stored but is not in the hash: `localhost` and a container host name give the same model.

## Consequences

- A changed prompt adds one file and leaves the others alone, so diffs are small and branches rarely conflict.
- Threads can record at the same time without a shared file.
- File names do not say what is inside; the request in the file does.
- Old files stay until someone deletes them.
- A new request field changes the hash only of the requests that send it.

## Options rejected

- **One file per suite:** fewer files, but each recording rewrites it, and two branches conflict.
- **Record raw HTTP** (as general HTTP cassette libraries do): it adds a dependency, and headers with keys must be
  filtered out instead of never being there.
