//! LLM provider implementations

pub mod anthropic;
#[cfg(test)]
pub mod mock;
pub mod openai;
pub mod openai_compatible;
pub mod openrouter;
pub mod wire;

use anyhow::{Context, Result};
use async_trait::async_trait;
use std::collections::HashMap;
use std::time::Duration;

/// What shape the model must answer in.
#[derive(Debug, Clone, Copy)]
pub enum OutputMode<'a> {
    /// Free text.
    Text,
    /// Any JSON object (OpenAI `json_object`, Anthropic prompt-only).
    JsonObject,
    /// JSON that matches `schema` (OpenAI strict `json_schema`, Anthropic forced tool use).
    JsonSchema {
        name: &'a str,
        schema: &'a serde_json::Value,
    },
}

impl OutputMode<'_> {
    /// Stable label for cache keys and logs.
    pub fn label(&self) -> &'static str {
        match self {
            OutputMode::Text => "text",
            OutputMode::JsonObject => "json_object",
            OutputMode::JsonSchema { .. } => "json_schema",
        }
    }

    pub fn is_json(&self) -> bool {
        !matches!(self, OutputMode::Text)
    }
}

/// A completion request with a separate system prompt and an explicit output contract.
///
/// Pulse builds it; `rfx ask` gets one from [`LlmProvider::complete`].
#[derive(Debug, Clone, Copy)]
pub struct CompletionRequest<'a> {
    pub system: &'a str,
    pub user: &'a str,
    pub output: OutputMode<'a>,
    pub max_tokens: u32,
    pub temperature: f32,
    /// Task id for logs and test routing. Never sent to the provider.
    pub tag: &'a str,
}

/// Token usage as the provider reports it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    /// Input tokens served from the provider's prompt cache, when reported.
    #[serde(default)]
    pub cached_input_tokens: u32,
}

/// Why the model stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    End,
    MaxTokens,
    Other(String),
}

#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub text: String,
    pub usage: Option<Usage>,
    pub stop: StopReason,
    pub model: String,
}

/// The token limit of an `rfx ask` request.
const ASK_MAX_TOKENS: u32 = 4000;

/// How much larger the token limit of the one retry is, when a limit cut the answer.
pub const MORE_ROOM: u32 = 4;

impl CompletionResponse {
    /// True when the token limit left nothing usable: cut JSON never parses, and a model
    /// that thinks can spend the whole limit before it answers.
    pub fn needs_more_room(&self, json: bool) -> bool {
        self.stop == StopReason::MaxTokens && (json || self.text.trim().is_empty())
    }
}

/// Classification of a provider failure. Fatal kinds will not succeed on retry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderErrorKind {
    Auth,
    NotFound,
    BadRequest,
    RateLimited,
    Server,
    Timeout,
    Network,
    Malformed,
}

impl ProviderErrorKind {
    /// Auth, NotFound and BadRequest fail the same way every time.
    pub fn is_fatal(&self) -> bool {
        matches!(self, Self::Auth | Self::NotFound | Self::BadRequest)
    }

    /// Transient failures worth a retry with backoff.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::RateLimited | Self::Server | Self::Timeout | Self::Network
        )
    }
}

/// A classified provider error. Returned inside `anyhow::Error`; recover it with
/// `err.downcast_ref::<ProviderError>()`.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{provider} API error ({kind:?}{}): {body}", status.map(|s| format!(", HTTP {s}")).unwrap_or_default())]
pub struct ProviderError {
    pub provider: String,
    pub kind: ProviderErrorKind,
    pub status: Option<u16>,
    pub retry_after: Option<Duration>,
    pub body: String,
}

/// What a provider supports natively.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProviderCaps {
    pub system_role: bool,
    pub json_object: bool,
    pub json_schema: bool,
    pub reports_usage: bool,
}

/// Trait for LLM providers that generate structured query responses
// `#[async_trait]` puts `#[must_use]` on the boxed future of a default method, and
// clippy 1.99 reports that as `double_must_use`. The code is fine.
#[allow(clippy::double_must_use)]
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// Send one prompt and get the text of the answer. `rfx ask` uses this.
    ///
    /// `json_mode` asks for a JSON object (query generation); without it the answer is
    /// free text. Built on [`Self::complete_request`], so `rfx ask` and Pulse send the
    /// same fields: a provider has no second request body to keep right.
    async fn complete(&self, prompt: &str, json_mode: bool) -> Result<String> {
        let mut req = CompletionRequest {
            system: "",
            user: prompt,
            output: if json_mode {
                OutputMode::JsonObject
            } else {
                OutputMode::Text
            },
            max_tokens: ASK_MAX_TOKENS,
            temperature: 0.1,
            tag: "ask",
        };
        let mut resp = self.complete_request(&req).await?;
        if resp.needs_more_room(json_mode) {
            req.max_tokens = req.max_tokens.saturating_mul(MORE_ROOM);
            resp = self.complete_request(&req).await?;
        }
        if resp.text.trim().is_empty() {
            anyhow::bail!(
                "{} ({}) gave no answer: {}",
                self.name(),
                self.model(),
                match resp.stop {
                    StopReason::End => "the response has no text".to_string(),
                    StopReason::MaxTokens =>
                        format!("it used all {} tokens before it answered", req.max_tokens),
                    StopReason::Other(reason) => format!("it stopped with '{reason}'"),
                }
            );
        }
        Ok(resp.text)
    }

    /// Get provider name (for logging and error messages)
    fn name(&self) -> &str;

    /// The model this instance calls (configured, else [`default_model_for`]).
    fn model(&self) -> &str;

    /// Native capabilities. The default claims none.
    fn caps(&self) -> ProviderCaps {
        ProviderCaps::default()
    }

    /// Send a structured request.
    async fn complete_request(&self, req: &CompletionRequest<'_>) -> Result<CompletionResponse>;
}

/// The models Reflex names, per provider. The first is the default when the user sets
/// none, and the one the setup wizard recommends; the others are the wizard's list when
/// the provider's own list cannot be fetched.
///
/// The only place a model id is written (`model_ids_are_written_in_one_table`). Before you
/// change it, read the provider's deprecations page. Checked 2026-12-24.
const MODELS: &[(&str, &[&str])] = &[
    ("openai", &["gpt-6-luna", "gpt-6.2-sol", "gpt-6.3-astra"]),
    (
        "anthropic",
        &["claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"],
    ),
    ("openrouter", &["anthropic/claude-haiku-5.5"]),
];

/// The models Reflex names for a provider, default first. Empty for `openai-compatible`
/// (only its user knows what the endpoint serves) and for an unknown provider.
pub fn known_models(provider_name: &str) -> &'static [&'static str] {
    MODELS
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(provider_name))
        .map_or(&[], |(_, models)| models)
}

/// The model a provider calls when none is configured. Empty when there is none.
pub fn default_model_for(provider_name: &str) -> &'static str {
    known_models(provider_name).first().copied().unwrap_or("")
}

/// Put the default model first, where the setup wizard shows "(recommended)".
fn default_first(provider_name: &str, ids: &mut [String]) {
    let default = default_model_for(provider_name);
    if let Some(pos) = ids.iter().position(|id| id == default) {
        ids[..=pos].rotate_right(1);
    }
}

/// Create a provider instance from name, API key, and request timeout.
pub fn create_provider(
    provider_name: &str,
    api_key: String,
    model: Option<String>,
    options: Option<HashMap<String, String>>,
    timeout_secs: u64,
) -> Result<Box<dyn LlmProvider>> {
    match provider_name.to_lowercase().as_str() {
        "openai" => Ok(Box::new(openai::OpenAiProvider::new(
            api_key,
            model,
            timeout_secs,
        )?)),
        "anthropic" => Ok(Box::new(anthropic::AnthropicProvider::new(
            api_key,
            model,
            timeout_secs,
        )?)),
        "openrouter" => {
            let sort = options.as_ref().and_then(|o| o.get("sort").cloned());
            Ok(Box::new(openrouter::OpenRouterProvider::new(
                api_key,
                model,
                sort,
                timeout_secs,
            )?))
        }
        "openai-compatible" | "openai_compatible" => {
            let base_url = options
                .as_ref()
                .and_then(|o| o.get("base_url").cloned())
                .context(
                    "openai-compatible provider requires 'base_url' in options \
                     (set credentials.openai_compatible_base_url in ~/.reflex/config.toml \
                     or the OPENAI_COMPATIBLE_BASE_URL env var)",
                )?;
            let model = model.unwrap_or_default();
            let key = if api_key.is_empty() {
                None
            } else {
                Some(api_key)
            };
            Ok(Box::new(openai_compatible::OpenAiCompatibleProvider::new(
                key,
                model,
                base_url,
                timeout_secs,
            )?))
        }
        _ => anyhow::bail!(
            "Unknown provider: {}. Supported: openai, anthropic, openrouter, openai-compatible",
            provider_name
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_create_provider_openai() {
        let provider = create_provider("openai", "test-key".to_string(), None, None, 300);
        assert!(provider.is_ok());
        assert_eq!(provider.unwrap().name(), "openai");
    }

    /// A provider with no model configured calls the table's default.
    #[test]
    fn each_provider_calls_the_default_of_the_table() {
        for name in ["openai", "anthropic", "openrouter", "OpenAI"] {
            let provider = create_provider(name, "k".into(), None, None, 300).unwrap();
            assert!(!default_model_for(name).is_empty(), "{name}");
            assert_eq!(provider.model(), default_model_for(name));
        }
        for name in ["openai-compatible", "openai_compatible", "unknown"] {
            assert_eq!(default_model_for(name), "");
        }
    }

    #[test]
    fn the_default_model_is_listed_first() {
        let ids = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let default = default_model_for("anthropic");
        let mut with = ids(&["a", "b", default, "c"]);
        default_first("anthropic", &mut with);
        assert_eq!(with, ids(&[default, "a", "b", "c"]));
        let mut without = ids(&["a", "b"]);
        default_first("anthropic", &mut without);
        assert_eq!(without, ids(&["a", "b"]));
    }

    /// Model ids go out of service. Written in 4 files, a default was retired in one and
    /// recommended in another (#137). Outside `MODELS`, only a doc comment (the help text)
    /// may quote one, and only one that the table has.
    #[test]
    fn model_ids_are_written_in_one_table() {
        let id =
            regex::Regex::new(r#""((?:[a-z]+/)?(?:gpt-|claude-(?:[a-z]+-)?)\d[^"]*)""#).unwrap();
        let known: Vec<&str> = MODELS.iter().flat_map(|(_, m)| m.iter().copied()).collect();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let (mut seen_table, mut wrong) = (false, Vec::new());
        for entry in crate::walk_order::walk_builder(&root).build().flatten() {
            let path = entry.path();
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let text = std::fs::read_to_string(path).unwrap();
            let code = text.split("#[cfg(test)]\nmod tests").next().unwrap();
            let table = path.ends_with("semantic/providers/mod.rs");
            for (n, line) in code.lines().enumerate() {
                for found in id.captures_iter(line) {
                    let quoted = known.contains(&&found[1]) && line.trim_start().starts_with("//");
                    seen_table |= table;
                    if !table && !quoted {
                        wrong.push(format!("{}:{}: {}", path.display(), n + 1, &found[1]));
                    }
                }
            }
        }
        assert!(
            seen_table,
            "the pattern no longer finds the ids of `MODELS`"
        );
        assert!(wrong.is_empty(), "use `known_models`: {wrong:#?}");
    }

    /// Answers each request with the next scripted (text, stop) and records its limit.
    struct Scripted(
        std::sync::Mutex<Vec<(&'static str, StopReason)>>,
        std::sync::Mutex<Vec<u32>>,
    );

    #[async_trait]
    impl LlmProvider for Scripted {
        fn name(&self) -> &str {
            "scripted"
        }
        fn model(&self) -> &str {
            "m"
        }
        async fn complete_request(
            &self,
            req: &CompletionRequest<'_>,
        ) -> Result<CompletionResponse> {
            self.1.lock().unwrap().push(req.max_tokens);
            let (text, stop) = self.0.lock().unwrap().remove(0);
            Ok(CompletionResponse {
                text: text.into(),
                usage: None,
                stop,
                model: "m".into(),
            })
        }
    }

    async fn ask(json: bool, script: &[(&'static str, StopReason)]) -> (Result<String>, Vec<u32>) {
        let p = Scripted(std::sync::Mutex::new(script.to_vec()), Default::default());
        let answer = p.complete("q", json).await;
        (answer, p.1.into_inner().unwrap())
    }

    /// A model that thinks can spend the whole limit before it answers.
    #[tokio::test]
    async fn an_answer_cut_by_the_limit_is_asked_again_with_more_room() {
        use StopReason::{End, MaxTokens, Other};
        let more = vec![ASK_MAX_TOKENS, ASK_MAX_TOKENS * MORE_ROOM];

        let (answer, limits) = ask(false, &[("", MaxTokens), ("yes", End)]).await;
        assert_eq!((answer.unwrap().as_str(), limits), ("yes", more.clone()));
        let (answer, limits) = ask(true, &[("{\"a\":", MaxTokens), ("{}", End)]).await;
        assert_eq!((answer.unwrap().as_str(), limits), ("{}", more));
        // Cut free text is still an answer.
        let (answer, limits) = ask(false, &[("half", MaxTokens)]).await;
        assert_eq!((answer.unwrap().as_str(), limits.len()), ("half", 1));

        let (answer, _) = ask(false, &[("", MaxTokens), ("", MaxTokens)]).await;
        let said = answer.unwrap_err().to_string();
        assert!(said.contains("used all 16000 tokens"), "{said}");
        let (answer, _) = ask(false, &[("", Other("refusal".into()))]).await;
        let said = answer.unwrap_err().to_string();
        assert!(said.contains("stopped with 'refusal'"), "{said}");
    }

    #[test]
    fn test_create_provider_case_insensitive() {
        let provider = create_provider("OpenAI", "test-key".to_string(), None, None, 300);
        assert!(provider.is_ok());
    }

    #[test]
    fn test_create_provider_unknown() {
        let provider = create_provider("unknown", "test-key".to_string(), None, None, 300);
        assert!(provider.is_err());
        if let Err(e) = provider {
            assert!(e.to_string().contains("Unknown provider"));
        }
    }

    #[test]
    fn test_create_provider_openrouter() {
        let provider = create_provider("openrouter", "test-key".to_string(), None, None, 300);
        assert!(provider.is_ok());
        assert_eq!(provider.unwrap().name(), "openrouter");
    }

    #[test]
    fn test_create_provider_openrouter_with_sort() {
        let mut opts = HashMap::new();
        opts.insert("sort".to_string(), "speed".to_string());
        let provider = create_provider(
            "openrouter",
            "test-key".to_string(),
            Some("openai/gpt-4o-mini".to_string()),
            Some(opts),
            300,
        );
        assert!(provider.is_ok());
    }

    #[test]
    fn test_create_provider_openai_compatible_with_base_url() {
        let mut opts = HashMap::new();
        opts.insert(
            "base_url".to_string(),
            "http://localhost:1234/v1".to_string(),
        );
        let provider = create_provider(
            "openai-compatible",
            "test-key".to_string(),
            Some("qwen2.5-coder".to_string()),
            Some(opts),
            300,
        );
        assert!(provider.is_ok());
        assert_eq!(provider.unwrap().name(), "openai-compatible");
    }

    #[test]
    fn test_create_provider_openai_compatible_accepts_underscore_alias() {
        let mut opts = HashMap::new();
        opts.insert(
            "base_url".to_string(),
            "http://localhost:1234/v1".to_string(),
        );
        let provider = create_provider(
            "openai_compatible",
            "test-key".to_string(),
            Some("qwen2.5-coder".to_string()),
            Some(opts),
            300,
        );
        assert!(provider.is_ok());
    }

    #[test]
    fn test_create_provider_openai_compatible_allows_empty_api_key() {
        let mut opts = HashMap::new();
        opts.insert(
            "base_url".to_string(),
            "http://localhost:1234/v1".to_string(),
        );
        let provider = create_provider(
            "openai-compatible",
            String::new(),
            Some("qwen2.5-coder".to_string()),
            Some(opts),
            300,
        );
        assert!(provider.is_ok());
    }

    #[test]
    fn test_create_provider_openai_compatible_requires_base_url() {
        let provider = create_provider(
            "openai-compatible",
            String::new(),
            Some("qwen2.5-coder".to_string()),
            None,
            300,
        );
        assert!(provider.is_err());
        if let Err(e) = provider {
            assert!(e.to_string().contains("base_url"));
        }
    }

    #[test]
    fn test_create_provider_openai_compatible_requires_model() {
        let mut opts = HashMap::new();
        opts.insert(
            "base_url".to_string(),
            "http://localhost:1234/v1".to_string(),
        );
        let provider = create_provider("openai-compatible", String::new(), None, Some(opts), 300);
        assert!(provider.is_err());
    }
}
