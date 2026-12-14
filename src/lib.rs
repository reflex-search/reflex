//! Reflex: Local-first, structure-aware code search engine
//!
//! Reflex is a fast, deterministic code search tool designed specifically
//! for AI coding agents. It provides structured results (symbols, spans,
//! scopes) with sub-100ms latency by maintaining a lightweight, incremental
//! cache in `.reflex/`.
//!
//! # Architecture
//!
//! - **Indexer**: Scans code and builds trigram index; writes to cache
//! - **Query Engine**: Loads cache on demand; executes deterministic searches; parses symbols at runtime
//! - **Cache**: Memory-mapped storage for trigrams, content, and metadata
//!
//! # Example Usage
//!
//! ```no_run
//! use reflex::{cache::CacheManager, indexer::Indexer, models::IndexConfig};
//!
//! // Create and initialize index
//! let cache = CacheManager::new(".");
//! let config = IndexConfig::default();
//! let indexer = Indexer::new(cache, config);
//! let stats = indexer.index(".", false).unwrap();
//!
//! println!("Indexed {} files", stats.total_files);
//! ```

pub mod ast_query;
pub mod atomic_write;
pub mod auto_update;
pub mod background_indexer;
pub mod bind;
mod build_checkout;
pub mod cache;
#[expect(clippy::print_stdout, reason = "the CLI front end prints its answers")]
pub mod cli;
pub mod content_store;
pub mod context;
pub mod dependency;
pub mod dependency_resolve;
pub mod env_vars;
pub mod errors;
#[expect(clippy::print_stdout, reason = "the CLI's output formatter")]
pub mod formatter;
pub mod front_ends;
pub mod git;
pub mod index_path;
pub mod indexer;
pub mod interactive;
pub mod line_filter;
pub mod mcp;
pub mod meta_update;
pub mod models;
pub mod output;
pub mod parity;
pub mod parsers;
pub mod project_config;
pub mod pulse;
pub mod query;
pub mod regex_trigrams;
pub mod routing;
pub mod semantic;
pub mod snapshot;
pub mod suggest;
pub mod symbol_cache;
pub mod trigram;
pub mod trigram_build;
pub mod vendor;
pub mod walk_order;
#[expect(
    clippy::print_stdout,
    reason = "`rfx watch` reports each update on the terminal"
)]
pub mod watcher;

// Re-export commonly used types
pub use cache::CacheManager;
pub use index_path::IndexPath;
pub use indexer::Indexer;
pub use models::{
    Dependency, DependencyInfo, FileGroupedResult, ImportType, IndexConfig, IndexStats,
    IndexStatus, IndexWarning, IndexWarningDetails, IndexedFile, Language, MatchResult,
    QueryResponse, SearchResult, Span, SymbolKind, SymbolRef,
};
pub use query::{QueryEngine, QueryFilter};
pub use watcher::{WatchConfig, watch};
