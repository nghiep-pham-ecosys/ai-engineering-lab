# infra

Local services for the projects that need them, as Docker Compose files. Planned: Neo4j Community.

| Service | File | Used by | Measured |
|---|---|---|---|
| Postgres 18.7 with pgvector 0.8.7 | [`pgvector/compose.yaml`](pgvector/compose.yaml) | project 2, hybrid search; its README has the commands | peak 136 MB with file cache, for 5,240 vectors (2026-12-28) |

Postgres listens on `127.0.0.1:55442` only, so it does not touch a Postgres on the usual port. It has no password, because it
holds nothing that cannot be made again. Do not put anything else in it.

- Everything runs on one laptop. Heavy stacks never run at the same time.
- A Compose file is added by the first project that uses it, with its measured peak memory.
- No cloud resource and no credential.
