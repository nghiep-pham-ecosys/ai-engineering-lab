# infra

Local services for the projects that need them, as Docker Compose files. Planned: Postgres with pgvector, and Neo4j
Community.

- Everything runs on one laptop. Heavy stacks never run at the same time.
- A Compose file is added by the first project that uses it, with its measured peak memory.
- No cloud resource and no credential.
