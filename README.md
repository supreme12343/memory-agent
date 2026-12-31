# 07-memory-agent — persistent agent memory (offline)

Long-term memory for an agent as a plain local file: add facts, recall the
relevant ones later. Relevance scoring with recency decay, dedupe on add.
Std-only Rust, no crates, no network.

## Run

```sh
cargo run                                  # in-memory demo
cargo run -- add "Venkat prefers Rust for systems tools"
cargo run -- add "The lockscreen default is the orbit ring design"
cargo run -- recall "rust tools"
cargo run -- list
cargo run -- forget 2                      # by id, or: forget orbit
cargo run -- --file ~/agent-memory.tsv stats   # or set $MEMORY_FILE
cargo test
```

Example:

```
$ cargo run -- recall "rust tools"
Recall for "rust tools":
  [1.000] #1 (just now) Venkat prefers Rust for systems tools
```

## Design

- **Storage**: one memory per line in `memory.tsv` (`id<TAB>unix_secs<TAB>text`,
  escaped). Human-readable, diffable, corrupt lines are skipped not fatal.
  IDs are never reused after reload.
- **Dedupe**: normalised-text duplicates refresh the timestamp instead of
  piling up copies — re-remembering makes a memory "fresher".
- **Recall score**: query-term coverage (+0.5 exact-phrase bonus) × recency
  decay `1 / (1 + age_days/7)`. A week-old memory scores half, a month-old
  one ~a fifth — old facts fade unless refreshed, like real memory.
- **Forget**: by numeric id or substring.

## Plug in a real LLM / embeddings later

- Embed memories + query for semantic recall ("what language does he like?"
  matching "prefers Rust") instead of keyword overlap.
- Periodically ask an LLM to summarise/merge related memories and prune
  contradictions; keep the TSV as the auditable source of truth.
- Extract memories automatically from chat turns with an LLM, then `add`.

## License

AGPL-3.0-only. See [../LICENSE](../LICENSE).

## UI

Agent Console (Raylight design, same for all 20 tools): `cargo run --bin ui -- 7878`, then open http://127.0.0.1:7878 — see [UI.md](UI.md).
