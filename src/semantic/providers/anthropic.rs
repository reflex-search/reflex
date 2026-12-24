//! Anthropic API provider implementation

use super::wire;
use super::{CompletionRequest, CompletionResponse, LlmProvider, OutputMode, ProviderCaps};
use anyhow::{Context, Result};
use async_trait::async_trait;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const MESSAGES_URL: &str = "https://api.anthropic.com/v1/messages";

/// Anthropic provider for Claude models
pub struct AnthropicProvider {
    client: reqwest::Client,
    api_key: String,
    model: String,
    /// Cleared after the model rejects `output_config.format`; later requests ask by prompt only.
    native_schema: AtomicBool,
}

impl AnthropicProvider {
    /// Create a new Anthropic provider
    pub fn new(api_key: String, model: Option<String>, timeout_secs: u64) -> Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .context("Failed to build reqwest client")?;
        Ok(Self {
            client,
            api_key,
            model: model.unwrap_or_else(|| super::default_model_for("anthropic").to_string()),
            native_schema: AtomicBool::new(true),
        })
    }

    async fn send_messages(&self, body: &serde_json::Value) -> Result<CompletionResponse> {
        let request = self
            .client
            .post(MESSAGES_URL)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01");
        let data = wire::post_json(self.name(), request, body).await?;
        Ok(wire::parse_anthropic(self.name(), &data, &self.model)?)
    }
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    fn name(&self) -> &str {
        "anthropic"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn caps(&self) -> ProviderCaps {
        ProviderCaps {
            system_role: true,
            json_object: false,
            json_schema: self.native_schema.load(Ordering::Relaxed),
            reports_usage: true,
        }
    }

    async fn complete_request(&self, req: &CompletionRequest<'_>) -> Result<CompletionResponse> {
        let wants_schema = matches!(req.output, OutputMode::JsonSchema { .. });
        let native = wants_schema && self.native_schema.load(Ordering::Relaxed);
        let body = wire::anthropic_body(&self.model, req, native);
        match self.send_messages(&body).await {
            Err(e)
                if native
                    && e.downcast_ref::<super::ProviderError>()
                        .is_some_and(wire::is_output_format_rejection) =>
            {
                log::info!(
                    "anthropic: {} rejected output_config.format; using prompt-only JSON",
                    self.model
                );
                self.native_schema.store(false, Ordering::Relaxed);
                self.send_messages(&wire::anthropic_body(&self.model, req, false))
                    .await
            }
            other => other,
        }
    }
}

/// Fetch chat models from Anthropic's `/v1/models` endpoint.
///
/// Unlike OpenAI, Anthropic only ships chat-capable Claude models on this
/// endpoint, so no allow/deny filtering is needed — every returned ID is a
/// valid chat model.
pub async fn fetch_models(api_key: &str) -> Result<Vec<String>> {
    let client = reqwest::Client::new();

    let response = client
        .get("https://api.anthropic.com/v1/models?limit=1000")
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await
        .context("Failed to fetch models from Anthropic")?;

    if !response.status().is_success() {
        let status = response.status();
        let body = response
            .text()
            .await
            .unwrap_or_else(|_| "Unknown error".to_string());
        anyhow::bail!("Anthropic API error ({}): {}", status, body);
    }

    let data: serde_json::Value = response
        .json()
        .await
        .context("Failed to parse Anthropic models response")?;

    if data["has_more"].as_bool() == Some(true) {
        log::warn!(
            "Anthropic /v1/models returned has_more=true with limit=1000; pagination may be needed"
        );
    }

    let arr = data["data"]
        .as_array()
        .context("No 'data' array in Anthropic models response")?;

    let mut ids: Vec<String> = arr
        .iter()
        .filter_map(|m| m["id"].as_str().map(String::from))
        .collect();

    // The API returns the newest model first; keep that order after the default.
    super::default_first("anthropic", &mut ids);
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_with_custom_model() {
        let provider = AnthropicProvider::new(
            "test-key".to_string(),
            Some("claude-3-5-sonnet-20241022".to_string()),
            300,
        )
        .unwrap();
        assert_eq!(provider.model, "claude-3-5-sonnet-20241022");
    }
}
