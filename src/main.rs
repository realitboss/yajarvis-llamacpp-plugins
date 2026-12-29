use jarvis_plugin_sdk::{Map, Plugin, Response, Value, json, process};
use reqwest::Client;
use serde::Deserialize;
use std::sync::{Arc, RwLock};
use std::time::Duration;

#[derive(Clone, Debug)]
struct Target {
    tag: &'static str,
    url: String,
    api_key: String,
    model: String,
}

#[derive(Clone, Debug)]
struct Config {
    routing_mode: String,
    complex_min_chars: usize,
    complex_keywords: Vec<String>,
    fast: Target,
    smart: Target,
    temperature: f64,
    max_tokens: u64,
    enable_tools: bool,
    timeout_ms: u64,
}

impl Config {
    fn from_settings(settings: &Map<String, Value>) -> Self {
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
            url: get_str("fast_url", "http://192.168.1.100:8080")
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

        let mut timeout_ms = settings
            .get("timeout_ms")
            .and_then(Value::as_u64)
            .unwrap_or(28000);
        if timeout_ms > 29000 {
            timeout_ms = 29000;
        }

        Self {
            routing_mode,
            complex_min_chars,
            complex_keywords,
            fast,
            smart,
            temperature,
            max_tokens,
            enable_tools,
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

struct LlamaCppPlugin {
    config: Arc<RwLock<Config>>,
    client: Client,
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
                let mut parts = Vec::new();
                for block in blocks {
                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                        parts.push(t);
                    }
                }
                return parts.join(" ");
            }
        }
    }
    String::new()
}

fn is_complex_query(user_text: &str, cfg: &Config) -> bool {
    let text = user_text.trim();
    if text.is_empty() {
        return false;
    }

    if text.chars().count() >= cfg.complex_min_chars {
        return true;
    }

    if text.contains("\x60\x60\x60") || text.contains('\n') {
        return true;
    }
    
    let lower = text.to_lowercase();
    for kw in &cfg.complex_keywords {
        if lower.contains(kw) {
            return true;
        }
    }

    false
}

fn build_route_chain(messages: &[Value], cfg: &Config) -> Vec<Target> {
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
            let user_text = get_last_user_text(messages);
            if is_complex_query(&user_text, cfg) {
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

async fn check_one_server(client: &Client, target: &Target) -> Option<String> {
    if target.url.is_empty() {
        return None;
    }

    let endpoint = format!("{}/v1/models", target.url);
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
                if let Some(items) = parsed.data {
                    if let Some(first) = items.first() {
                        let id = first.id.as_deref().unwrap_or("ok");
                        return Some(format!("{}: OK ({})", target.tag, id));
                    }
                }
            }
            Some(format!("{}: OK", target.tag))
        }
        Err(e) => Some(format!("{}: недоступен ({})", target.tag, e)),
    }
}
async fn send_to_target(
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

    let messages = params
        .get("messages")
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));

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

    let endpoint = format!("{}/v1/chat/completions", target.url);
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
        .map_err(|e| format!("{} ошибка чтения ответа: {}", target.tag, e))?;

    if !status.is_success() {
        let preview: String = body_text.chars().take(140).collect();
        return Err(format!(
            "{} HTTP {}: {}",
            target.tag,
            status.as_u16(),
            preview
        ));
    }

    let parsed: ChatCompletionResponse = serde_json::from_str(&body_text)
        .map_err(|e| format!("{}: некорректный JSON ({})", target.tag, e))?;

    let msg = parsed
        .choices
        .and_then(|mut c| if c.is_empty() { None } else { Some(c.remove(0)) })
        .and_then(|c| c.message)
        .ok_or_else(|| format!("{}: пустой ответ модели", target.tag))?;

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
            return Ok(json!({
                "text": text,
                "tool_calls": out_calls
            }));
        }
    }

    if text.is_empty() {
        return Err(format!("{}: модель вернула пустой текст", target.tag));
    }

    Ok(Value::String(text))
}
impl Plugin for LlamaCppPlugin {
    fn configure(&self, settings: Map<String, Value>) {
        if let Ok(mut cfg) = self.config.write() {
            *cfg = Config::from_settings(&settings);
        }
    }

    fn request(&self, method: &str, params: Value) -> Response<'_> {
        let method = method.to_owned();
        let config = self.config.clone();
        let client = self.client.clone();

        Box::pin(async move {
            let cfg = config
                .read()
                .map(|c| c.clone())
                .map_err(|_| "Ошибка блокировки конфигурации".to_string())?;

            match method.as_str() {
                "panel.action" => {
                    let action = params.get("action").and_then(Value::as_str).unwrap_or("");
                    if action == "test-connection" {
                        let mut parts = Vec::new();
                        if let Some(f) = check_one_server(&client, &cfg.fast).await {
                            parts.push(f);
                        } else {
                            parts.push("Fast: не задан".to_string());
                        }
                        if let Some(s) = check_one_server(&client, &cfg.smart).await {
                            parts.push(s);
                        }
                        Ok(json!({ "message": parts.join(" | ") }))
                    } else {
                        Ok(json!({ "message": "Неизвестное действие" }))
                    }
                }
                "llm.chat" => {
                    let messages = params
                        .get("messages")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();

                    let chain = build_route_chain(&messages, &cfg);
                    if chain.is_empty() {
                        return Err(
                            "Не задан ни один URL сервера llama.cpp в настройках плагина."
                                .to_string(),
                        );
                    }

                    let total_ms = cfg.timeout_ms;
                    let first_ms = ((total_ms as f64) * 0.65).round() as u64;
                    let second_ms = total_ms.saturating_sub(first_ms).max(5000);
                    let mut errors = Vec::new();

                    for (idx, target) in chain.iter().enumerate() {
                        let attempt_ms = if chain.len() == 1 {
                            total_ms
                        } else if idx == 0 {
                            first_ms
                        } else {
                            second_ms
                        };

                        eprintln!(
                            "llamacpp-llm: маршрут -> {} ({}, таймаут {} мс)",
                            target.tag, target.url, attempt_ms
                        );

                        match send_to_target(
                            &client,
                            target,
                            &params,
                            &cfg,
                            Duration::from_millis(attempt_ms),
                        )
                        .await
                        {
                            Ok(val) => return Ok(val),
                            Err(err) => {
                                eprintln!("llamacpp-llm: отказ {}", err);
                                errors.push(err);
                            }
                        }
                    }

                    Err(format!(
                        "Все серверы llama.cpp недоступны: {}",
                        errors.join("; ")
                    ))
                }
                _ => Ok(Value::Null),
            }
        })
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> std::io::Result<()> {
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(4))
        .build()
        .unwrap_or_else(|_| Client::new());

    process::serve(move |init| {
        Ok(Box::new(LlamaCppPlugin {
            config: Arc::new(RwLock::new(Config::from_settings(&init.settings))),
            client: client.clone(),
        }))
    })
    .await
}
