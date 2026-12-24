//! OpenAI API provider implementation

use super::wire::{self, ChatFormat};
use super::{CompletionRequest, CompletionResponse, LlmProvider, ProviderCaps};
use anyhow::{Context, Result};
use async_trait::async_trait;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

/// OpenAI provider for GPT models
pub struct OpenAiProvider {
    client: reqwest::Client,
    api_key: String,
    model: String,
    /// Weakest output format known to work (see [`ChatFormat`]).
    format_cap: AtomicU8,
}

impl OpenAiProvider {
    /// Create a new OpenAI provider
    pub fn new(api_key: String, model: Option<String>, timeout_secs: u64) -> Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .context("Failed to build reqwest client")?;
        Ok(Self {
            client,
            api_key,
            model: model.unwrap_or_else(|| super::default_model_for("openai").to_string()),
            format_cap: AtomicU8::new(ChatFormat::JsonSchema.as_u8()),
        })
    }
}

#[async_trait]
impl LlmProvider for OpenAiProvider {
    fn name(&self) -> &str {
        "openai"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn caps(&self) -> ProviderCaps {
        let cap = ChatFormat::from_u8(self.format_cap.load(Ordering::Relaxed));
        ProviderCaps {
            system_role: true,
            json_object: cap != ChatFormat::None,
            json_schema: cap == ChatFormat::JsonSchema,
            reports_usage: true,
        }
    }

    async fn complete_request(&self, req: &CompletionRequest<'_>) -> Result<CompletionResponse> {
        wire::chat_complete(
            self.name(),
            &self.client,
            "https://api.openai.com/v1/chat/completions",
            Some(&self.api_key),
            &[],
            &self.model,
            req,
            &self.format_cap,
            &|_, _| {},
        )
        .await
    }
}

/// Fetch chat-capable models from OpenAI's `/v1/models` endpoint.
///
/// OpenAI's listing endpoint returns every model the key can access (chat,
/// embeddings, TTS, image, moderation, fine-tuned variants, dated snapshots),
/// and provides no category field — so filter by ID heuristics.
pub async fn fetch_models(api_key: &str) -> Result<Vec<String>> {
    let client = reqwest::Client::new();

    let response = client
        .get("https://api.openai.com/v1/models")
        .header("Authorization", format!("Bearer {}", api_key))
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await
        .context("Failed to fetch models from OpenAI")?;

    if !response.status().is_success() {
        let status = response.status();
        let body = response
            .text()
            .await
            .unwrap_or_else(|_| "Unknown error".to_string());
        anyhow::bail!("OpenAI API error ({}): {}", status, body);
    }

    let data: serde_json::Value = response
        .json()
        .await
        .context("Failed to parse OpenAI models response")?;

    let arr = data["data"]
        .as_array()
        .context("No 'data' array in OpenAI models response")?;

    let mut ids: Vec<String> = arr
        .iter()
        .filter_map(|m| m["id"].as_str().map(String::from))
        .filter(|id| is_chat_model(id))
        .collect();

    ids.sort_by(|a, b| b.cmp(a));
    super::default_first("openai", &mut ids);
    Ok(ids)
}

fn is_chat_model(id: &str) -> bool {
    let chat = wire::gpt_major(id) == Some(4)
        || wire::is_openai_reasoning_model(id)
        || id.starts_with("chatgpt-");
    if !chat {
        return false;
    }
    const DENIED_SUBSTRINGS: &[&str] = &[
        "-realtime",
        "-audio",
        "-image",
        "-tts",
        "-search",
        "-embedding",
        "-moderation",
        "-transcribe",
    ];
    !DENIED_SUBSTRINGS.iter().any(|d| id.contains(d))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_with_custom_model() {
        let provider =
            OpenAiProvider::new("test-key".to_string(), Some("gpt-4o".to_string()), 300).unwrap();
        assert_eq!(provider.model, "gpt-4o");
    }

    #[test]
    fn test_is_chat_model_keeps_chat_families() {
        for id in [
            "gpt-6-luna",
            "gpt-6.2-sol",
            "gpt-5.1",
            "gpt-5",
            "gpt-4.1",
            "gpt-4o",
            "gpt-4o-mini",
            "o1",
            "o1-mini",
            "o3",
            "o3-mini",
            "o4-mini",
            "chatgpt-4o-latest",
        ] {
            assert!(is_chat_model(id), "expected chat model: {}", id);
        }
    }

    #[test]
    fn test_is_chat_model_rejects_non_chat() {
        for id in [
            "text-embedding-3-large",
            "tts-1",
            "whisper-1",
            "dall-e-3",
            "gpt-image-1",
            "omni-moderation-latest",
            "gpt-4o-realtime-preview",
            "gpt-4o-audio-preview",
            "gpt-4o-transcribe",
            "gpt-4o-search-preview",
            "babbage-002",
            "davinci-002",
        ] {
            assert!(!is_chat_model(id), "expected non-chat model: {}", id);
        }
    }
}
