use jarvis_plugin_sdk::{Map, Value, json};
use reqwest::Client;
use serde::Deserialize;
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct Target {
    pub tag: &'static str,
    pub url: String,
    pub api_key: String,
    pub model: String,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub routing_mode: String,
    pub complex_min_chars: usize,
    pub complex_keywords: Vec<String>,
    pub fast: Target,
    pub smart: Target,
    pub temperature: f64,
    pub max_tokens: u64,
    pub enable_tools: bool,
    pub custom_system_prompt: String,
    pub max_system_chars: usize,
    pub timeout_ms: u64,
}

impl Config {
    pub fn from_settings(settings: &Map<String, Value>) -> Self {
        let get_str = |key: &str, default: &str| -> String {
            settings
                .get(key)
                .and_then(Value::as_str)
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| default.to_string())
        };
        let routing_mode = get_str("routing_mode", "auto");
        let complex_min_chars = settings
            .get("complex_min_chars")
            .and_then(Value::as_u64)
            .unwrap_or(110) as usize;
        let kw_raw = get_str(
            "complex_keywords",
            "объясни, подробно, напиши, код, сравни, проанализируй, придумай, расскажи, почему, инструкция, перевод, переведи",
        );
        let complex_keywords = kw_raw
            .split(',')
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        let fast = Target {
            tag: "Fast",
            url: get_str("fast_url", "http://192.168.1.100:8080/v1")
                .trim_end_matches('/')
                .to_string(),
            api_key: get_str("fast_api_key", ""),
            model: get_str("fast_model", "default"),
        };
        let smart = Target {
            tag: "Smart",
            url: get_str("smart_url", "")
                .trim_end_matches('/')
                .to_string(),
            api_key: get_str("smart_api_key", ""),
            model: get_str("smart_model", "default"),
        };
        let temperature = settings
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(0.7);
        let max_tokens = settings
            .get("max_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(512);
        let enable_tools = settings
            .get("enable_tools")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let custom_system_prompt = get_str("custom_system_prompt", "");
        let max_system_chars = settings
            .get("max_system_chars")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let timeout_ms = settings
            .get("timeout_ms")
            .and_then(Value::as_u64)
            .unwrap_or(28000)
            .min(29000);
        Self {
            routing_mode,
            complex_min_chars,
            complex_keywords,
            fast,
            smart,
            temperature,
            max_tokens,
            enable_tools,
            custom_system_prompt,
            max_system_chars,
            timeout_ms,
        }
    }
}

#[derive(Deserialize)]
struct ModelsResponse {
    data: Option<Vec<ModelItem>>,
}

#[derive(Deserialize)]
struct ModelItem {
    id: Option<String>,
}

#[derive(Deserialize)]
struct ChatCompletionResponse {
    choices: Option<Vec<ChatChoice>>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: Option<ChatMessage>,
}

#[derive(Deserialize)]
struct ChatMessage {
    content: Option<String>,
    tool_calls: Option<Vec<OpenAiToolCall>>,
}

#[derive(Deserialize)]
struct OpenAiToolCall {
    id: Option<String>,
    function: Option<OpenAiFunctionCall>,
}

#[derive(Deserialize)]
struct OpenAiFunctionCall {
    name: Option<String>,
    arguments: Option<Value>,
}

fn strip_thinking(text: &str) -> String {
    let mut result = text.to_string();
    while let Some(start) = result.find("<think>") {
        if let Some(end_rel) = result[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            result.replace_range(start..end, "");
        } else {
            result.truncate(start);
            break;
        }
    }
    result.trim().to_string()
}

fn get_last_user_text(messages: &[Value]) -> String {
    for msg in messages.iter().rev() {
        if msg.get("role").and_then(Value::as_str) == Some("user") {
            if let Some(content_str) = msg.get("content").and_then(Value::as_str) {
                return content_str.to_string();
            }
            if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
                let parts: Vec<&str> = blocks
                    .iter()
                    .filter_map(|b| b.get("text").and_then(Value::as_str))
                    .collect();
                return parts.join(" ");
            }
        }
    }
    String::new()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 || s.chars().count() <= max_chars {
        return s.to_string();
    }
    s.chars().take(max_chars).collect()
}

fn prepare_messages(raw_messages: Option<&Value>, cfg: &Config) -> Value {
    let Some(arr) = raw_messages.and_then(Value::as_array) else {
        return Value::Array(Vec::new());
    };
    let has_custom = !cfg.custom_system_prompt.is_empty();
    if !has_custom && cfg.max_system_chars == 0 {
        return Value::Array(arr.clone());
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut custom_inserted = false;
    for msg in arr {
        if msg.get("role").and_then(Value::as_str) == Some("system") {
            if has_custom {
                if !custom_inserted {
                    let mut m = msg.clone();
                    m["content"] = Value::String(truncate_chars(
                        &cfg.custom_system_prompt,
                        cfg.max_system_chars,
                    ));
                    out.push(m);
                    custom_inserted = true;
                }
            } else {
                let mut m = msg.clone();
                if let Some(text) = m.get("content").and_then(Value::as_str) {
                    m["content"] = Value::String(truncate_chars(text, cfg.max_system_chars));
                } else if let Some(blocks) = m.get("content").and_then(Value::as_array) {
                    let joined: String = blocks
                        .iter()
                        .filter_map(|b| b.get("text").and_then(Value::as_str))
                        .collect::<Vec<&str>>()
                        .join("\n");
                    m["content"] = Value::String(truncate_chars(&joined, cfg.max_system_chars));
                }
                out.push(m);
            }
        } else {
            out.push(msg.clone());
        }
    }
    if has_custom && !custom_inserted {
        out.insert(
            0,
            json!({
                "role": "system",
                "content": truncate_chars(&cfg.custom_system_prompt, cfg.max_system_chars)
            }),
        );
    }
    Value::Array(out)
}

fn is_complex_query(user_text: &str, cfg: &Config) -> bool {
    let text = user_text.trim();
    if text.is_empty() {
        return false;
    }
    if text.chars().count() >= cfg.complex_min_chars {
        return true;
    }
    if text.contains("```") || text.contains('\n') {
        return true;
    }
    let lower = text.to_lowercase();
    cfg.complex_keywords.iter().any(|kw| lower.contains(kw))
}

pub fn build_route_chain(messages: &[Value], cfg: &Config) -> Vec<Target> {
    let has_fast = !cfg.fast.url.is_empty();
    let has_smart = !cfg.smart.url.is_empty();
    let mut chain = Vec::with_capacity(2);
    match cfg.routing_mode.as_str() {
        "fast_only" => {
            if has_fast {
                chain.push(cfg.fast.clone());
            }
        }
        "smart_only" => {
            if has_smart {
                chain.push(cfg.smart.clone());
            }
        }
        "failover" => {
            if has_fast {
                chain.push(cfg.fast.clone());
            }
            if has_smart {
                chain.push(cfg.smart.clone());
            }
        }
        _ => {
            if is_complex_query(&get_last_user_text(messages), cfg) {
                if has_smart {
                    chain.push(cfg.smart.clone());
                }
                if has_fast {
                    chain.push(cfg.fast.clone());
                }
            } else {
                if has_fast {
                    chain.push(cfg.fast.clone());
                }
                if has_smart {
                    chain.push(cfg.smart.clone());
                }
            }
        }
    }
    chain
}

pub async fn check_one_server(client: &Client, target: &Target) -> Option<String> {
    if target.url.is_empty() {
        return None;
    }
    let endpoint = format!("{}/models", target.url);
    let mut req = client.get(&endpoint).timeout(Duration::from_secs(4));
    if !target.api_key.is_empty() {
        req = req.bearer_auth(&target.api_key);
    }
    match req.send().await {
        Ok(resp) => {
            let status = resp.status();
            if !status.is_success() {
                return Some(format!("{}: HTTP {}", target.tag, status.as_u16()));
            }
            if let Ok(parsed) = resp.json::<ModelsResponse>().await {
                if let Some(first) = parsed.data.as_ref().and_then(|d| d.first()) {
                    return Some(format!(
                        "{}: OK ({})",
                        target.tag,
                        first.id.as_deref().unwrap_or("ok")
                    ));
                }
            }
            Some(format!("{}: OK", target.tag))
        }
        Err(e) => Some(format!("{}: недоступен ({})", target.tag, e)),
    }
}

pub async fn send_to_target(
    client: &Client,
    target: &Target,
    params: &Value,
    cfg: &Config,
    timeout: Duration,
) -> Result<Value, String> {
    let model = if !target.model.is_empty() {
        target.model.clone()
    } else {
        params
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("default")
            .to_string()
    };
    let messages = prepare_messages(params.get("messages"), cfg);
    let mut payload = json!({
        "model": model,
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "stream": false
    });
    if cfg.enable_tools {
        if let Some(tools) = params.get("tools").and_then(Value::as_array) {
            if !tools.is_empty() {
                payload["tools"] = Value::Array(tools.clone());
                payload["tool_choice"] = json!("auto");
            }
        }
    }
    let endpoint = format!("{}/chat/completions", target.url);
    let mut req = client
        .post(&endpoint)
        .timeout(timeout)
        .header("Accept", "application/json")
        .json(&payload);
    if !target.api_key.is_empty() {
        req = req.bearer_auth(&target.api_key);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("{} сбой сети: {}", target.tag, e))?;
    let status = resp.status();
    let body_text = resp
        .text()
        .await
        .map_err(|e| format!("{} ошибка чтения: {}", target.tag, e))?;
    if !status.is_success() {
        let preview: String = body_text.chars().take(140).collect();
        return Err(format!("{} HTTP {}: {}", target.tag, status.as_u16(), preview));
    }
    let parsed: ChatCompletionResponse = serde_json::from_str(&body_text)
        .map_err(|e| format!("{}: некорректный JSON ({})", target.tag, e))?;
    let msg = parsed
        .choices
        .and_then(|mut c| if c.is_empty() { None } else { Some(c.remove(0)) })
        .and_then(|c| c.message)
        .ok_or_else(|| format!("{}: пустой ответ", target.tag))?;
    let text = strip_thinking(msg.content.as_deref().unwrap_or(""));
    if let Some(tool_calls) = msg.tool_calls {
        let mut out_calls = Vec::new();
        for (i, tc) in tool_calls.into_iter().enumerate() {
            if let Some(func) = tc.function {
                let name = func.name.unwrap_or_default();
                if name.is_empty() {
                    continue;
                }
                let args_str = match func.arguments {
                    Some(Value::String(s)) => s,
                    Some(other) => other.to_string(),
                    None => "{}".to_string(),
                };
                out_calls.push(json!({
                    "id": tc.id.unwrap_or_else(|| format!("call_{}", i + 1)),
                    "name": name,
                    "arguments": args_str
                }));
            }
        }
        if !out_calls.is_empty() {
            return Ok(json!({ "text": text, "tool_calls": out_calls }));
        }
    }
    if text.is_empty() {
        return Err(format!("{}: модель вернула пустой текст", target.tag));
    }
    Ok(Value::String(text))
}
