use crate::cache::CacheManager;
use crate::errors::ReflexError;
use crate::models::{IndexStats, Language, SymbolKind};
use crate::query::{QueryEngine, QueryFilter};
use anyhow::Result;
use axum::{
    Router,
    extract::{Query as AxumQuery, State, rejection::QueryRejection},
    http::StatusCode,
    response::{IntoResponse, Json, Response},
    routing::{get, post},
};
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;

/// Handle the `serve` subcommand
pub(super) fn handle_serve(port: u16, host: String, no_update: bool) -> Result<()> {
    log::info!("Starting HTTP server on {}:{}", host, port);

    println!("Starting Reflex HTTP server...");
    println!("  Address: http://{}:{}", host, port);
    println!("\nEndpoints:");
    println!("  GET  /query?q=<pattern>&<parameter>=<value>...");
    println!("       parameters: {}", QUERY_PARAMS.join(", "));
    println!("  GET  /stats");
    println!("  GET  /health");
    println!("  POST /index");
    println!("\nPress Ctrl+C to stop.");

    // Start the server using tokio runtime
    let runtime = tokio::runtime::Runtime::new()?;
    let update = (!no_update).then(crate::auto_update::UpdateOptions::server);
    eprintln!(
        "{}",
        crate::auto_update::startup_index_line("reflex-serve", &CacheManager::new("."), update)
    );
    runtime.block_on(async { run_server(port, host, update).await })
}

/// Run the HTTP server. `update`: bring a stale index up to date before each
/// request that reads it (`None`: `--no-update`).
async fn run_server(
    port: u16,
    host: String,
    update: Option<crate::auto_update::UpdateOptions>,
) -> Result<()> {
    let app = router(PathBuf::from("."), update);

    // Bind to the specified address
    let addr = format!("{}:{}", host, port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to bind to {}: {}", addr, e))?;

    // REF-64: warn conspicuously when bound to a non-loopback address (no auth)
    let is_loopback = host == "127.0.0.1" || host == "::1" || host.to_lowercase() == "localhost";
    if !is_loopback {
        eprintln!();
        eprintln!(
            "WARNING: Reflex server exposed on {} — NO authentication.",
            addr
        );
        eprintln!("WARNING: Any client on this network can read your codebase index.");
        eprintln!("WARNING: Do not expose this on shared or internet-facing machines.");
        eprintln!();
    }

    log::info!("Server listening on {}", addr);

    // Run the server
    axum::serve(listener, app)
        .await
        .map_err(|e| anyhow::anyhow!("Server error: {}", e))?;

    Ok(())
}

/// Server state shared across requests
struct AppState {
    cache_path: PathBuf,
    update: Option<crate::auto_update::UpdateOptions>,
}

/// The routes, over the workspace at `cache_path`.
fn router(cache_path: PathBuf, update: Option<crate::auto_update::UpdateOptions>) -> Router {
    use tower_http::cors::{Any, CorsLayer};

    let state = Arc::new(AppState { cache_path, update });

    // Configure CORS
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    Router::new()
        .route(
            "/query",
            get(handle_query_endpoint).fallback(handle_method_not_allowed),
        )
        .route(
            "/stats",
            get(handle_stats_endpoint).fallback(handle_method_not_allowed),
        )
        .route(
            "/index",
            post(handle_index_endpoint).fallback(handle_method_not_allowed),
        )
        .route(
            "/health",
            get(handle_health).fallback(handle_method_not_allowed),
        )
        .fallback(handle_not_found) // REF-71: JSON 404 for unknown routes
        .layer(cors)
        .with_state(state)
}

/// The routes of [`router`] as `(method, path)`, read from its source: the front-end
/// table (`src/front_ends.rs`) must name each one.
#[cfg(test)]
pub(crate) fn routes() -> Vec<(&'static str, String)> {
    let source = include_str!("serve.rs");
    let start = source.find("\nfn router(").expect("fn router");
    // Its body is indented, so the first `}` at a line start ends it. No `\n` after
    // the `}`: a Windows checkout has `\r\n` line ends.
    let end = start + source[start..].find("\n}").expect("end of fn router");
    let re = regex::Regex::new(r#"\.route\(\s*"([^"]+)",\s*(get|post)\("#).unwrap();
    re.captures_iter(&source[start..end])
        .map(|c| {
            let method = if &c[2] == "get" { "GET" } else { "POST" };
            (method, c[1].to_string())
        })
        .collect()
}

/// Whether `/query` accepts `query` (`a=1&b=2`, no escapes): the front-end table's
/// requests must.
#[cfg(test)]
pub(crate) fn check_query(query: &str) -> Result<(), String> {
    let pairs = query
        .split('&')
        .map(|kv| {
            let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
            (k.to_string(), v.to_string())
        })
        .collect();
    QueryParams::parse(pairs).map(|_| ()).map_err(|e| e.message)
}

/// Every error the server sends: a status and `{"error": {"kind", "message"}}`.
#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
}

impl ApiError {
    fn bad_request(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind,
            message: message.into(),
        }
    }

    /// A query parameter or body field the server cannot accept.
    fn invalid_params(message: impl Into<String>) -> Self {
        Self::bad_request("InvalidParams", message)
    }

    /// Classify an engine or index error.
    fn from_anyhow(e: &anyhow::Error) -> Self {
        if let Some(re) = e.downcast_ref::<ReflexError>() {
            let status = match re {
                ReflexError::IndexNotFound => StatusCode::NOT_FOUND,
                ReflexError::QuerySyntaxError(_) | ReflexError::InvalidParams(_) => {
                    StatusCode::BAD_REQUEST
                }
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            };
            return Self {
                status,
                kind: re.kind(),
                message: re.to_string(),
            };
        }
        let message = e.to_string();
        // The engine reports these as plain errors; both are the caller's query.
        if message.starts_with("Invalid regex pattern")
            || e.chain()
                .any(|c| c.downcast_ref::<regex::Error>().is_some())
        {
            // The engine nests its own "Invalid regex pattern" text in a context.
            let root = e.root_cause().to_string();
            let message = if root.starts_with("Invalid regex pattern") {
                root
            } else {
                format!("{e:#}")
            };
            return Self::bad_request("QuerySyntaxError", message);
        }
        if message.starts_with("Query too broad") {
            // The engine's text names the CLI flag.
            return Self::bad_request(
                "QueryTooBroad",
                format!("{message}\n\nOver HTTP, pass force=true to run it anyway."),
            );
        }
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: "IoError",
            message,
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({ "error": { "kind": self.kind, "message": self.message } })),
        )
            .into_response()
    }
}

/// Run blocking index work off the async threads.
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> anyhow::Result<T> + Send + 'static,
) -> anyhow::Result<T> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| anyhow::anyhow!("request task failed: {e}"))?
}

/// Every parameter `GET /query` accepts. Any other key is refused: an ignored
/// parameter (a typo, or `include_locks` before the server knew it) answered a
/// different question without a word.
pub const QUERY_PARAMS: &[&str] = &[
    "q",
    "lang",
    "kind",
    "symbols",
    "regex",
    "contains",
    "ignore_case",
    "exact",
    "expand",
    "file",
    "glob",
    "exclude",
    "include_locks",
    "include_generated",
    "exclude_text",
    "limit",
    "offset",
    "paths",
    "dependencies",
    "force",
    "timeout",
];

/// Parameters that may be given more than once (each adds a pattern).
const LIST_PARAMS: &[&str] = &["glob", "exclude"];

/// Names other Reflex front ends use for an HTTP parameter: the did-you-mean
/// for a key no edit distance reaches.
const OTHER_NAMES: &[(&str, &str)] = &[
    ("pattern", "q"),
    ("query", "q"),
    ("max_results", "limit"),
    ("path", "file"),
    ("language", "lang"),
];

/// The parameters of `GET /query`, read from the query string.
#[derive(Debug, Default)]
struct QueryParams {
    q: String,
    lang: Option<String>,
    kind: Option<String>,
    limit: Option<usize>,
    offset: Option<usize>,
    symbols: bool,
    regex: bool,
    exact: bool,
    contains: bool,
    ignore_case: bool,
    expand: bool,
    file: Option<String>,
    timeout: u64,
    glob: Vec<String>,
    exclude: Vec<String>,
    paths: bool,
    force: bool,
    dependencies: bool,
    include_locks: bool,
    include_generated: bool,
    exclude_text: bool,
}

impl QueryParams {
    /// Read the `(key, value)` pairs of a query string. An unknown key, a scalar
    /// given twice, a missing `q` and a value of the wrong type are refused.
    fn parse(pairs: Vec<(String, String)>) -> Result<Self, ApiError> {
        let mut params = QueryParams {
            timeout: 30,
            ..Default::default()
        };
        let mut seen: Vec<&'static str> = Vec::new();
        for (key, value) in pairs {
            let Some(&name) = QUERY_PARAMS.iter().find(|k| **k == key) else {
                return Err(unknown_param(&key));
            };
            if !LIST_PARAMS.contains(&name) {
                if seen.contains(&name) {
                    return Err(ApiError::invalid_params(format!(
                        "Parameter \"{name}\" was given more than once. Only glob and exclude \
                         can be repeated."
                    )));
                }
                seen.push(name);
            }
            let flag = || parse_bool(name, &value);
            match name {
                "q" => params.q = value,
                "lang" => params.lang = Some(value),
                "kind" => params.kind = Some(value),
                "file" => params.file = Some(value),
                "glob" => params.glob.push(value),
                "exclude" => params.exclude.push(value),
                "limit" => params.limit = Some(parse_number(name, &value)?),
                "offset" => params.offset = Some(parse_number(name, &value)?),
                "timeout" => params.timeout = parse_number(name, &value)?,
                "symbols" => params.symbols = flag()?,
                "regex" => params.regex = flag()?,
                "exact" => params.exact = flag()?,
                "contains" => params.contains = flag()?,
                "ignore_case" => params.ignore_case = flag()?,
                "expand" => params.expand = flag()?,
                "paths" => params.paths = flag()?,
                "force" => params.force = flag()?,
                "dependencies" => params.dependencies = flag()?,
                "include_locks" => params.include_locks = flag()?,
                "include_generated" => params.include_generated = flag()?,
                "exclude_text" => params.exclude_text = flag()?,
                other => unreachable!("{other} is in QUERY_PARAMS but has no field"),
            }
        }
        if !seen.contains(&"q") {
            return Err(ApiError::invalid_params(
                "Missing required parameter \"q\" (the pattern), e.g. /query?q=QueryEngine",
            ));
        }
        Ok(params)
    }
}

fn unknown_param(key: &str) -> ApiError {
    let suggestion = OTHER_NAMES
        .iter()
        .find(|(other, _)| other.eq_ignore_ascii_case(key))
        .map(|(_, name)| format!(" (did you mean \"{name}\"?)"))
        .unwrap_or_else(|| {
            crate::suggest::did_you_mean(&key.to_ascii_lowercase(), QUERY_PARAMS.iter().copied())
        });
    ApiError::invalid_params(format!(
        "Unknown parameter \"{key}\" for GET /query{suggestion}. Valid: {}",
        QUERY_PARAMS.join(", ")
    ))
}

fn parse_bool(name: &str, value: &str) -> Result<bool, ApiError> {
    if value.eq_ignore_ascii_case("true") {
        Ok(true)
    } else if value.eq_ignore_ascii_case("false") {
        Ok(false)
    } else {
        Err(ApiError::invalid_params(format!(
            "Parameter \"{name}\" must be true or false, got {value:?}"
        )))
    }
}

fn parse_number<T: std::str::FromStr>(name: &str, value: &str) -> Result<T, ApiError> {
    value.parse().map_err(|_| {
        ApiError::invalid_params(format!(
            "Parameter \"{name}\" must be a non-negative integer, got {value:?}"
        ))
    })
}

/// Hints and warnings name options the MCP way (`contains:true`,
/// `lang:"lock"`); say them as query parameters.
fn http_words(text: &str) -> String {
    let mut out = text.to_string();
    for name in QUERY_PARAMS {
        out = out.replace(&format!("{name}:true"), &format!("{name}=true"));
    }
    for lang in ["lock", "generated"] {
        out = out.replace(&format!("lang:\"{lang}\""), &format!("lang={lang}"));
    }
    out
}

// GET /query endpoint
async fn handle_query_endpoint(
    State(state): State<Arc<AppState>>,
    query: Result<AxumQuery<Vec<(String, String)>>, QueryRejection>,
) -> Result<Response, ApiError> {
    let AxumQuery(pairs) = query.map_err(|e| ApiError::invalid_params(e.body_text()))?;
    let params = QueryParams::parse(pairs)?;
    log::info!("Query request: pattern={}", params.q);

    // REF-63: reject empty queries with 400 instead of passing them to the engine
    if params.q.trim().is_empty() {
        return Err(ApiError::bad_request(
            "QuerySyntaxError",
            "Query parameter 'q' cannot be empty",
        ));
    }

    // Parse language filter
    let language = match params.lang.as_deref() {
        Some(lang_str) => Some(Language::from_name(lang_str).ok_or_else(|| {
            ApiError::bad_request(
                "QuerySyntaxError",
                format!(
                    "Unknown language '{}'. Supported: {}",
                    lang_str,
                    Language::supported_names_help()
                ),
            )
        })?),
        None => None,
    };

    // A kind Reflex does not know is refused: as a filter it matched nothing.
    let kind = match params.kind.as_deref() {
        Some(s) => Some(SymbolKind::from_name(s).ok_or_else(|| {
            ApiError::bad_request(
                "QuerySyntaxError",
                format!(
                    "Unknown symbol kind '{}'. Supported: {}",
                    s,
                    SymbolKind::supported_names_help()
                ),
            )
        })?),
        None => None,
    };

    // Smart behavior: --kind implies --symbols
    let symbols_mode = params.symbols || kind.is_some();

    // Smart limit handling (same as CLI and MCP)
    let final_limit = if params.paths && params.limit.is_none() {
        None // --paths without explicit limit means no limit
    } else if let Some(user_limit) = params.limit {
        Some(user_limit) // Use user-specified limit
    } else {
        Some(crate::query::DEFAULT_PAGE)
    };

    let filter = QueryFilter {
        language,
        kind,
        use_ast: false,
        use_regex: params.regex,
        limit: final_limit,
        symbols_mode,
        expand: params.expand,
        file_pattern: params.file,
        exact: params.exact,
        use_contains: params.contains,
        ignore_case: params.ignore_case,
        timeout_secs: params.timeout,
        glob_patterns: params.glob,
        exclude_patterns: params.exclude,
        paths_only: params.paths,
        offset: params.offset,
        force: params.force,
        suppress_output: true, // HTTP API always returns JSON, suppress warnings
        include_dependencies: params.dependencies,
        include_locks: params.include_locks,
        include_generated: params.include_generated,
        exclude_text: params.exclude_text,
        ..Default::default()
    };

    let cache = CacheManager::new(&state.cache_path);
    let engine = match state.update {
        Some(opts) => QueryEngine::new(cache).with_update(opts),
        None => QueryEngine::new(cache),
    };
    let (pattern, paths_only) = (params.q, params.paths);
    match blocking(move || engine.search_with_metadata(&pattern, filter)).await {
        Ok(mut response) => {
            response.hint = response.hint.as_deref().map(http_words);
            for warning in &mut response.warnings {
                *warning = http_words(warning);
            }
            Ok(if paths_only {
                Json(crate::mcp::paths_only_result(&response)).into_response()
            } else {
                Json(response).into_response()
            })
        }
        Err(e) => {
            log::error!("Query error: {}", e);
            Err(ApiError::from_anyhow(&e))
        }
    }
}

// GET /stats endpoint
async fn handle_stats_endpoint(
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, ApiError> {
    log::info!("Stats request");

    let cache_path = state.cache_path.clone();
    let update = state.update;
    let stats = blocking(move || {
        let cache = CacheManager::new(&cache_path);
        if let Some(opts) = update
            && let crate::auto_update::Updated::Skipped(reason) =
                crate::auto_update::update_if_stale(&cache, &opts)?
        {
            log::warn!("Index not updated: {reason}");
        }
        if !cache.exists() {
            return Ok(None);
        }
        cache.stats().map(Some)
    })
    .await;

    match stats {
        Ok(Some(stats)) => {
            let mut answer = serde_json::to_value(stats)
                .map_err(|e| ApiError::from_anyhow(&anyhow::Error::from(e)))?;
            crate::mcp::add_freshness_fields(&mut answer, &state.cache_path);
            Ok(Json(answer))
        }
        Ok(None) => Err(ApiError {
            status: StatusCode::NOT_FOUND,
            kind: "IndexNotFound",
            message: "No index found. Run 'rfx index' first.".to_string(),
        }),
        Err(e) => {
            log::error!("Stats error: {}", e);
            Err(ApiError::from_anyhow(&e))
        }
    }
}

/// Request body for POST /index. An unknown key is refused, like an unknown
/// query parameter.
#[derive(Debug, serde::Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct IndexRequest {
    #[serde(default)]
    force: bool,
    #[serde(default)]
    languages: Vec<String>,
}

// POST /index endpoint
// REF-72: accept requests with no Content-Type header (treat as empty/default request).
async fn handle_index_endpoint(
    State(state): State<Arc<AppState>>,
    request: axum::extract::Request,
) -> Result<Json<IndexStats>, ApiError> {
    let has_content_type = request
        .headers()
        .contains_key(axum::http::header::CONTENT_TYPE);

    let req = if !has_content_type {
        IndexRequest::default()
    } else {
        let body_bytes = axum::body::to_bytes(request.into_body(), 1 << 20)
            .await
            .map_err(|e| ApiError::bad_request("IoError", e.to_string()))?;
        if body_bytes.is_empty() {
            IndexRequest::default()
        } else {
            serde_json::from_slice::<IndexRequest>(&body_bytes).map_err(|e| {
                ApiError::bad_request("ParseError", format!("Invalid JSON body: {}", e))
            })?
        }
    };

    log::info!(
        "Index request: force={}, languages={:?}",
        req.force,
        req.languages
    );

    // The names `lang` and `rfx index --languages` accept; an unknown one is
    // refused (it was dropped, and a list of only unknown names indexed everything).
    let lang_filters = req
        .languages
        .iter()
        .map(|s| {
            Language::from_name(s).ok_or_else(|| {
                ApiError::invalid_params(format!(
                    "Unknown language '{}' in \"languages\". Supported: {}",
                    s,
                    Language::supported_names_help()
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let path = state.cache_path.clone();
    let force = req.force;

    // Index, save the languages (none: keep the saved ones) and start the symbol
    // pass (`index_on_request`).
    match blocking(move || crate::auto_update::index_on_request(&path, force, &lang_filters)).await
    {
        Ok(stats) => Ok(Json(stats)),
        Err(e) => {
            log::error!("Index error: {}", e);
            Err(ApiError::from_anyhow(&e))
        }
    }
}

// Health check endpoint — REF-70: returns JSON for consistency with other endpoints
async fn handle_health() -> impl IntoResponse {
    (
        StatusCode::OK,
        Json(json!({ "status": "ok", "service": "reflex" })),
    )
}

// 404 fallback — REF-71: unknown routes return JSON error body
async fn handle_not_found() -> ApiError {
    ApiError {
        status: StatusCode::NOT_FOUND,
        kind: "NotFound",
        message: "Endpoint not found".to_string(),
    }
}

/// A known path asked with the wrong method (`GET /index`).
async fn handle_method_not_allowed(method: axum::http::Method, uri: axum::http::Uri) -> ApiError {
    let allowed = match uri.path() {
        "/index" => "POST",
        _ => "GET",
    };
    ApiError {
        status: StatusCode::METHOD_NOT_ALLOWED,
        kind: "MethodNotAllowed",
        message: format!("{method} is not allowed on {}; use {allowed}", uri.path()),
    }
}

/// HTTP round trips: a real listener on a free port, a real client.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexer::Indexer;
    use serde_json::Value;
    use std::path::Path;

    /// A workspace with Rust, C#, Zig, a doc, a lock file and a generated file,
    /// indexed.
    fn workspace() -> tempfile::TempDir {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let files = [
            (
                "src/lib.rs",
                "pub fn alpha_beta() {}\nfn caller() { alpha_beta(); }\n",
            ),
            ("src/foo.cs", "class Foo { void Bar() {} }\n"),
            ("src/z.zig", "const z = 1;\n"),
            ("docs/notes.md", "alpha_beta is documented here\n"),
            ("Cargo.lock", "[[package]]\nname = \"serde_pinned_word\"\n"),
            ("web/app.min.js", "var minified_marker_word = 1;\n"),
        ];
        for (path, text) in files {
            let path = root.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        Indexer::new(
            CacheManager::new(root),
            crate::models::IndexConfig::default(),
        )
        .index(root, false)
        .unwrap();
        temp
    }

    /// Serve `root` on a free port; the base URL.
    async fn serve(root: &Path) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = router(root.to_path_buf(), None);
        tokio::spawn(async move { axum::serve(listener, app).await });
        format!("http://{addr}")
    }

    /// Status, content type and JSON body of a GET.
    async fn get(base: &str, path_and_query: &str) -> (u16, String, Value) {
        reply(
            reqwest::get(format!("{base}{path_and_query}"))
                .await
                .unwrap(),
        )
        .await
    }

    async fn post_index(base: &str, body: &str) -> (u16, String, Value) {
        let response = reqwest::Client::new()
            .post(format!("{base}/index"))
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap();
        reply(response).await
    }

    async fn reply(response: reqwest::Response) -> (u16, String, Value) {
        let status = response.status().as_u16();
        let content_type = response
            .headers()
            .get("content-type")
            .map(|v| v.to_str().unwrap().to_string())
            .unwrap_or_default();
        let text = response.text().await.unwrap();
        let body = serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("not JSON ({e}): {status} {content_type} {text}"));
        (status, content_type, body)
    }

    /// The paths of a `/query` answer, in order.
    fn paths(body: &Value) -> Vec<String> {
        body["results"]
            .as_array()
            .unwrap_or_else(|| panic!("no results: {body}"))
            .iter()
            .map(|group| group["path"].as_str().unwrap().to_string())
            .collect()
    }

    fn error(body: &Value) -> (&str, &str) {
        (
            body["error"]["kind"].as_str().unwrap_or_default(),
            body["error"]["message"].as_str().unwrap_or_default(),
        )
    }

    /// `glob` / `exclude` were declared as lists the query string could
    /// not fill, so every value was a 400.
    #[tokio::test(flavor = "multi_thread")]
    async fn glob_and_exclude_take_one_pattern_per_parameter() {
        let temp = workspace();
        let base = serve(temp.path()).await;

        let (status, _, all) = get(&base, "/query?q=alpha_beta").await;
        assert_eq!(status, 200, "{all}");
        assert_eq!(paths(&all), ["docs/notes.md", "src/lib.rs"]);

        let (status, _, body) = get(&base, "/query?q=alpha_beta&glob=src/**").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(paths(&body), ["src/lib.rs"]);

        let (_, _, body) = get(&base, "/query?q=alpha_beta&glob=src/**&glob=docs/*.md").await;
        assert_eq!(paths(&body), ["docs/notes.md", "src/lib.rs"]);

        let (_, _, body) = get(&base, "/query?q=alpha_beta&exclude=docs/").await;
        assert_eq!(paths(&body), ["src/lib.rs"]);

        let (status, _, body) = get(&base, "/query?q=alpha_beta&glob=%5B").await;
        assert_eq!(status, 400, "an invalid glob is an error: {body}");
        assert_eq!(error(&body).0, "InvalidParams", "{body}");
    }

    /// An unknown parameter was ignored, so the lock / generated / text
    /// switches did nothing and a typo answered a different question.
    #[tokio::test(flavor = "multi_thread")]
    async fn unknown_parameters_are_refused_and_tier_switches_work() {
        let temp = workspace();
        let base = serve(temp.path()).await;

        let (status, content_type, body) = get(&base, "/query?q=alpha_beta&langg=rust").await;
        assert_eq!(status, 400, "{body}");
        assert!(
            content_type.starts_with("application/json"),
            "{content_type}"
        );
        let (kind, message) = error(&body);
        assert_eq!(kind, "InvalidParams");
        assert!(message.contains("Unknown parameter \"langg\""), "{message}");
        assert!(message.contains("did you mean \"lang\""), "{message}");

        let (status, _, body) = get(&base, "/query?pattern=alpha_beta").await;
        assert_eq!(status, 400);
        assert!(error(&body).1.contains("did you mean \"q\""), "{body}");

        // Lock files: left out by default, with a hint in HTTP words.
        let (status, _, body) = get(&base, "/query?q=serde_pinned_word").await;
        assert_eq!(status, 200, "{body}");
        assert!(paths(&body).is_empty(), "{body}");
        let hint = body["hint"].as_str().unwrap_or_else(|| panic!("{body}"));
        assert!(hint.contains("include_locks=true"), "{hint}");
        assert!(!hint.contains("include_locks:true"), "{hint}");
        let (_, _, body) = get(&base, "/query?q=serde_pinned_word&include_locks=true").await;
        assert_eq!(paths(&body), ["Cargo.lock"]);

        let (_, _, body) = get(&base, "/query?q=minified_marker_word").await;
        assert!(paths(&body).is_empty(), "{body}");
        let (_, _, body) = get(
            &base,
            "/query?q=minified_marker_word&include_generated=true",
        )
        .await;
        assert_eq!(paths(&body), ["web/app.min.js"]);

        let (_, _, body) = get(&base, "/query?q=alpha_beta&exclude_text=true").await;
        assert_eq!(paths(&body), ["src/lib.rs"]);
    }

    /// `paths=true` answers `{paths, total_files}`, as MCP and the CLI do: a cut list
    /// says so, and a zero keeps its hint, in HTTP words.
    #[tokio::test(flavor = "multi_thread")]
    async fn paths_mode_says_when_it_is_cut_and_why_it_is_empty() {
        let temp = workspace();
        let base = serve(temp.path()).await;

        let (status, _, body) = get(&base, "/query?q=alpha_beta&paths=true&limit=1").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["paths"], json!(["docs/notes.md"]), "{body}");
        assert_eq!(body["total_files"], 1, "{body}");
        assert_eq!(body["has_more"], true, "{body}");
        assert!(body.get("results").is_none(), "{body}");

        let (_, _, body) = get(&base, "/query?q=serde_pinned_word&paths=true").await;
        assert_eq!(body["paths"], json!([]), "{body}");
        let hint = body["hint"].as_str().unwrap_or_else(|| panic!("{body}"));
        assert!(hint.contains("include_locks=true"), "{hint}");
    }

    /// `POST /index` knew 11 language names and dropped the rest; a list
    /// of only unknown names indexed everything.
    #[tokio::test(flavor = "multi_thread")]
    async fn index_takes_every_language_name_and_refuses_unknown_ones() {
        let temp = workspace();
        let base = serve(temp.path()).await;

        let (status, _, body) = post_index(&base, r#"{"languages": ["csharp", "zig"]}"#).await;
        assert_eq!(status, 200, "{body}");

        let (status, content_type, body) = post_index(&base, r#"{"languages": ["klingon"]}"#).await;
        assert_eq!(status, 400, "{body}");
        assert!(
            content_type.starts_with("application/json"),
            "{content_type}"
        );
        let (kind, message) = error(&body);
        assert_eq!(kind, "InvalidParams");
        assert!(message.contains("Unknown language 'klingon'"), "{message}");

        let (status, _, body) = post_index(&base, r#"{"languags": ["rust"]}"#).await;
        assert_eq!(status, 400, "an unknown body key is refused: {body}");
        assert!(error(&body).1.contains("languags"), "{body}");
    }

    /// A bad regex and a refused broad query were 500 `IoError`, and
    /// the broad-query message named only the CLI's `--force`.
    #[tokio::test(flavor = "multi_thread")]
    async fn bad_regex_and_broad_query_are_the_callers_errors() {
        let temp = workspace();
        let base = serve(temp.path()).await;

        let (status, _, body) = get(&base, "/query?q=fn(&regex=true").await;
        assert_eq!(status, 400, "{body}");
        let (kind, message) = error(&body);
        assert_eq!(kind, "QuerySyntaxError", "{body}");
        assert!(message.starts_with("Invalid regex pattern"), "{message}");
        assert_eq!(
            message.matches("Invalid regex pattern").count(),
            1,
            "{message}"
        );

        let (status, _, body) = get(&base, "/query?q=ab&symbols=true").await;
        assert_eq!(status, 400, "{body}");
        let (kind, message) = error(&body);
        assert_eq!(kind, "QueryTooBroad");
        assert!(message.contains("pass force=true"), "{message}");

        let (status, _, body) = get(&base, "/query?q=ab&symbols=true&force=true").await;
        assert_eq!(status, 200, "force=true runs it: {body}");
    }

    /// Query-string errors were `text/plain`; every error is now JSON,
    /// a wrong method included.
    #[tokio::test(flavor = "multi_thread")]
    async fn every_error_is_json() {
        let temp = workspace();
        let base = serve(temp.path()).await;

        for (query, needle) in [
            ("/query", "Missing required parameter \"q\""),
            (
                "/query?q=x&limit=ten",
                "\"limit\" must be a non-negative integer",
            ),
            (
                "/query?q=x&symbols=yes",
                "\"symbols\" must be true or false",
            ),
            (
                "/query?q=x&lang=rust&lang=go",
                "\"lang\" was given more than once",
            ),
        ] {
            let (status, content_type, body) = get(&base, query).await;
            assert_eq!(status, 400, "{query}: {body}");
            assert!(
                content_type.starts_with("application/json"),
                "{query}: {content_type}"
            );
            let (kind, message) = error(&body);
            assert_eq!(kind, "InvalidParams", "{query}");
            assert!(message.contains(needle), "{query}: {message}");
        }

        let (status, _, body) = get(&base, "/index").await;
        assert_eq!(status, 405, "{body}");
        assert_eq!(error(&body).0, "MethodNotAllowed");

        let (status, _, body) = get(&base, "/nowhere").await;
        assert_eq!(status, 404, "{body}");
        assert_eq!(error(&body).0, "NotFound");

        // Booleans are case-insensitive; a repeated glob is not a duplicate.
        let (status, _, body) = get(&base, "/query?q=alpha_beta&contains=TRUE").await;
        assert_eq!(status, 200, "{body}");
    }

    /// An unknown `kind` answered a confident zero.
    #[tokio::test(flavor = "multi_thread")]
    async fn unknown_kind_is_refused_with_the_valid_kinds() {
        let temp = workspace();
        let base = serve(temp.path()).await;
        let (status, _, body) = get(&base, "/query?q=alpha_beta&kind=bogus").await;
        assert_eq!(status, 400, "{body}");
        let message = error(&body).1;
        assert!(message.contains("Unknown symbol kind 'bogus'"), "{message}");
        assert!(message.contains("function"), "{message}");
    }

    /// `/stats` keyed languages `Rust`, `CSharp`; results say `rust`, `csharp`.
    #[tokio::test(flavor = "multi_thread")]
    async fn stats_name_languages_like_results_do() {
        let temp = workspace();
        let base = serve(temp.path()).await;
        let (status, _, body) = get(&base, "/stats").await;
        assert_eq!(status, 200, "{body}");
        let keys: Vec<&str> = body["files_by_language"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        for key in &keys {
            assert_eq!(key.to_lowercase(), *key, "{keys:?}");
        }
        assert!(
            keys.contains(&"rust") && keys.contains(&"csharp"),
            "{keys:?}"
        );
        assert_eq!(body["lines_by_language"]["rust"], 2, "{body}");
        // The freshness contract: every answer that reads the index says if it is current.
        assert_eq!(body["status"], "fresh", "{body}");
        assert_eq!(body["can_trust_results"], true, "{body}");

        let (_, _, body) = post_index(&base, "{}").await;
        assert!(body["files_by_language"]["rust"].is_number(), "{body}");
    }

    #[test]
    fn hints_name_query_parameters() {
        assert_eq!(
            http_words("pass contains:true (--contains), or lang:\"lock\""),
            "pass contains=true (--contains), or lang=lock"
        );
    }
}
