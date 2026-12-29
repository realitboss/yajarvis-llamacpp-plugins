mod router;

use jarvis_plugin_sdk::{Map, Plugin, Response, Value, json, process};
use reqwest::Client;
use router::{Config, build_route_chain, check_one_server, send_to_target};
use std::sync::{Arc, RwLock};
use std::time::Duration;

struct LlamaCppPlugin {
    config: Arc<RwLock<Config>>,
    client: Client,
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
                .map_err(|_| "Ошибка конфигурации".to_string())?;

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
                        return Err("Не задан ни один URL сервера llama.cpp.".to_string());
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
