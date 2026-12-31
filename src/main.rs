//! 07-memory-agent: persistent local memory for an agent.
//! Plain TSV file, relevance + recency-decay recall, dedupe on add.
//! No crates, no network. Embeddings/LLM summarisation slot in later.
use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, PartialEq)]
struct Memory {
    id: u64,
    created_secs: u64,
    text: String,
}

#[derive(Debug)]
struct Store {
    items: Vec<Memory>,
    next_id: u64,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn normalise(text: &str) -> String {
    text.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 1)
        .map(|w| w.to_string())
        .collect()
}

impl Store {
    fn new() -> Self {
        Self { items: Vec::new(), next_id: 1 }
    }

    /// Add a memory. Exact-normalised duplicates refresh the existing
    /// entry's timestamp instead of creating a second copy.
    /// Returns (id, was_duplicate).
    fn add(&mut self, text: &str, at_secs: u64) -> (u64, bool) {
        let norm = normalise(text);
        if let Some(existing) = self.items.iter_mut().find(|m| normalise(&m.text) == norm) {
            existing.created_secs = at_secs;
            return (existing.id, true);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.items.push(Memory {
            id,
            created_secs: at_secs,
            text: text.trim().to_string(),
        });
        (id, false)
    }

    /// Relevance = query-term coverage of the memory + phrase bonus,
    /// multiplied by recency decay 1 / (1 + age_days / 7).
    fn score(memory: &Memory, query: &str, now: u64) -> f64 {
        let q: HashSet<String> = tokenize(query).into_iter().collect();
        if q.is_empty() {
            return 0.0;
        }
        let m: HashSet<String> = tokenize(&memory.text).into_iter().collect();
        let overlap = q.intersection(&m).count() as f64;
        if overlap == 0.0 {
            return 0.0;
        }
        let mut relevance = overlap / q.len() as f64;
        if normalise(&memory.text).contains(&normalise(query)) {
            relevance += 0.5;
        }
        let age_days = now.saturating_sub(memory.created_secs) as f64 / 86_400.0;
        let decay = 1.0 / (1.0 + age_days / 7.0);
        relevance * decay
    }

    fn recall(&self, query: &str, k: usize, now: u64) -> Vec<(f64, &Memory)> {
        let mut scored: Vec<(f64, &Memory)> = self
            .items
            .iter()
            .map(|m| (Self::score(m, query, now), m))
            .filter(|(s, _)| *s > 0.0)
            .collect();
        scored.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap()
                .then(b.1.created_secs.cmp(&a.1.created_secs))
        });
        scored.truncate(k);
        scored
    }

    /// Forget by numeric id, or by substring match. Returns count removed.
    fn forget(&mut self, needle: &str) -> usize {
        let before = self.items.len();
        if let Ok(id) = needle.parse::<u64>() {
            self.items.retain(|m| m.id != id);
        } else {
            let n = normalise(needle);
            self.items.retain(|m| !normalise(&m.text).contains(&n));
        }
        before - self.items.len()
    }

    // --- persistence: one memory per line, `id<TAB>secs<TAB>escaped text`
    fn serialise(&self) -> String {
        self.items
            .iter()
            .map(|m| {
                format!(
                    "{}\t{}\t{}",
                    m.id,
                    m.created_secs,
                    m.text.replace('\\', "\\\\").replace('\t', "\\t").replace('\n', "\\n")
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn parse(data: &str) -> Self {
        let mut store = Store::new();
        for line in data.lines().filter(|l| !l.trim().is_empty()) {
            let mut parts = line.splitn(3, '\t');
            let (Some(id), Some(secs), Some(text)) = (parts.next(), parts.next(), parts.next())
            else {
                continue; // skip corrupt lines, keep the rest
            };
            if let (Ok(id), Ok(secs)) = (id.parse::<u64>(), secs.parse::<u64>()) {
                store.next_id = store.next_id.max(id + 1);
                store.items.push(Memory {
                    id,
                    created_secs: secs,
                    text: text.replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\"),
                });
            }
        }
        store
    }

    fn load(path: &PathBuf) -> Self {
        // Missing file = fresh store (ids start at 1, never 0).
        fs::read_to_string(path)
            .map(|d| Self::parse(&d))
            .unwrap_or_else(|_| Self::new())
    }

    fn save(&self, path: &PathBuf) -> std::io::Result<()> {
        let mut data = self.serialise();
        if !data.is_empty() {
            data.push('\n');
        }
        fs::write(path, data)
    }
}

fn age_label(secs: u64, now: u64) -> String {
    let d = now.saturating_sub(secs);
    match d {
        0..=59 => "just now".into(),
        60..=3599 => format!("{}m ago", d / 60),
        3600..=86_399 => format!("{}h ago", d / 3600),
        _ => format!("{}d ago", d / 86_400),
    }
}

fn print_hits(hits: &[(f64, &Memory)], now: u64) {
    if hits.is_empty() {
        println!("  (nothing relevant remembered)");
    }
    for (score, m) in hits {
        println!("  [{:.3}] #{} ({}) {}", score, m.id, age_label(m.created_secs, now), m.text);
    }
}

fn demo() {
    println!("Demo (in-memory; use add/recall for the persistent file):");
    let now = 1_700_000_000u64;
    let mut s = Store::new();
    s.add("Venkat prefers Rust for systems tools and fast CLIs", now - 86_400);
    s.add("The Devagentic OS lockscreen default is the orbit ring design", now - 3_600);
    s.add("Venkat is studying hydrocarbons in chemistry module 5", now - 30 * 86_400);
    let (id, dup) = s.add("venkat  prefers rust for systems tools and fast clis", now);
    println!("Re-adding a duplicate -> id #{id}, deduped={dup}, total={}", s.items.len());
    println!("recall \"rust tools\":");
    print_hits(&s.recall("rust tools", 3, now), now);
    println!("recall \"chemistry hydrocarbons\" (old memory decays):");
    print_hits(&s.recall("chemistry hydrocarbons", 3, now), now);
}

fn usage() {
    println!(
        "Usage: memory-agent [--file PATH] <command> [args...]\n\
         Commands:\n  add <text...>      remember something (deduped)\n  \
         recall <query...>  most relevant memories (alias: search)\n  \
         list               all memories, newest first\n  \
         forget <id|text>   delete by id or substring\n  \
         stats              count + file path\n  demo               in-memory demo (default with no args)\n\
         File defaults to $MEMORY_FILE or ./memory.tsv"
    );
}

fn main() {
    let mut args: Vec<String> = env::args().skip(1).collect();
    let mut path = env::var("MEMORY_FILE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("memory.tsv"));
    if args.len() >= 2 && args[0] == "--file" {
        path = PathBuf::from(args[1].clone());
        args.drain(..2);
    }
    if args.is_empty() || args[0] == "demo" {
        demo();
        return;
    }
    let now = now_secs();
    let mut store = Store::load(&path);
    match args[0].as_str() {
        "add" => {
            if args.len() < 2 {
                usage();
                return;
            }
            let (id, dup) = store.add(&args[1..].join(" "), now);
            store.save(&path).expect("write memory file");
            println!(
                "{} #{} in {} ({} total)",
                if dup { "Already remembered, refreshed" } else { "Remembered" },
                id,
                path.display(),
                store.items.len()
            );
        }
        "recall" | "search" => {
            let q = args[1..].join(" ");
            println!("Recall for \"{q}\":");
            print_hits(&store.recall(&q, 5, now), now);
        }
        "list" => {
            let mut items: Vec<&Memory> = store.items.iter().collect();
            items.sort_by_key(|m| std::cmp::Reverse(m.created_secs));
            println!("{} memor{} in {}:", items.len(), if items.len() == 1 { "y" } else { "ies" }, path.display());
            for m in items {
                println!("  #{} ({}) {}", m.id, age_label(m.created_secs, now), m.text);
            }
        }
        "forget" => {
            if args.len() < 2 {
                usage();
                return;
            }
            let n = store.forget(&args[1..].join(" "));
            store.save(&path).expect("write memory file");
            println!("Forgot {n} memor{}.", if n == 1 { "y" } else { "ies" });
        }
        "stats" => println!("{} memories stored in {}", store.items.len(), path.display()),
        "--help" | "-h" | "help" => usage(),
        other => {
            eprintln!("Unknown command: {other}");
            usage();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedupe_refreshes_instead_of_duplicating() {
        let mut s = Store::new();
        let (id1, d1) = s.add("Likes Rust", 100);
        let (id2, d2) = s.add("likes   rust", 200);
        assert!(!d1 && d2 && id1 == id2 && s.items.len() == 1);
        assert_eq!(s.items[0].created_secs, 200);
    }

    #[test]
    fn recall_ranks_relevance_and_recency() {
        let now = 1_700_000_000;
        let mut s = Store::new();
        s.add("rust cli tools are fast", now - 90 * 86_400); // old, relevant
        s.add("rust cli tools are fast and fun", now); // new, relevant
        s.add("cooking tomato sauce", now);
        let hits = s.recall("rust cli", 5, now);
        assert_eq!(hits.len(), 2);
        assert!(hits[0].1.text.contains("fun"), "newer memory should win on decay");
        assert!(s.recall("quantum bananas", 5, now).is_empty());
    }

    #[test]
    fn persistence_roundtrip_and_forget() {
        let mut s = Store::new();
        s.add("tab\tand newline\ninside", 42);
        s.add("second memory", 43);
        let mut back = Store::parse(&s.serialise());
        assert_eq!(back.items, s.items);
        assert_eq!(back.forget("second"), 1);
        assert_eq!(back.forget("1"), 1);
        assert!(back.items.is_empty());
        // ids are never reused after a reload
        let (id, _) = back.add("third", 44);
        assert_eq!(id, 3);
    }
}
