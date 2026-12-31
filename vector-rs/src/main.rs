// wok-vector: real-time multimodal layer in Rust
// Transparent overlay + screen capture + input control + model calls via HTTP

use enigo::{Enigo, Mouse, Keyboard};
use serde::{Deserialize, Serialize};
use std::process::Command;
use std::time::{Duration, Instant};

#[derive(Serialize, Deserialize, Debug, Clone)]
struct Action {
    kind: String,
    x: Option<i32>,
    y: Option<i32>,
    text: Option<String>,
    bbox: Option<(i32, i32, i32, i32)>,
}

#[derive(Serialize, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Serialize)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    temperature: f32,
    max_tokens: i32,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: ChatMessage,
}

fn capture_screen(path: &str) -> bool {
    // Use scrot on Linux, fallback to import (ImageMagick)
    Command::new("scrot")
        .arg(path)
        .status()
        .map(|s| s.success())
        .unwrap_or_else(|_| {
            Command::new("import")
                .arg("-window")
                .arg("root")
                .arg(path)
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        })
}

fn call_model(messages: Vec<ChatMessage>) -> String {
    let client = reqwest::blocking::Client::new();
    let req = ChatRequest {
        messages,
        temperature: 0.7,
        max_tokens: 256,
    };
    match client
        .post("http://127.0.0.1:8000/v1/chat/completions")
        .json(&req)
        .send()
    {
        Ok(resp) => {
            if let Ok(cr) = resp.json::<ChatResponse>() {
                cr.choices.first().map(|c| c.message.content.clone()).unwrap_or_default()
            } else {
                "[parse error]".to_string()
            }
        }
        Err(e) => format!("[model error: {}]", e),
    }
}

fn main() {
    println!("[wok-vector] starting (Rust)");
    println!("[wok-vector] model endpoint: http://127.0.0.1:8000/v1/chat/completions");

    let mut enigo = Enigo::new(&enigo::Settings::default()).unwrap();
    let mut frame_count = 0;
    let start = Instant::now();

    loop {
        if start.elapsed() > Duration::from_secs(10) {
            // Demo: run 10 seconds then exit
            break;
        }

        // Capture screen
        let path = format!("/tmp/wok-frame-{}.png", frame_count);
        if capture_screen(&path) {
            frame_count += 1;
        }

        // Demo: move mouse in a circle
        let t = start.elapsed().as_secs_f64();
        let x = 640 + (60.0 * t.cos()) as i32;
        let y = 360 + (60.0 * t.sin()) as i32;
        enigo.move_mouse(x, y, enigo::Coordinate::Abs);

        std::thread::sleep(Duration::from_millis(83)); // ~12 FPS
    }

    println!("[wok-vector] captured {} frames in {:?}", frame_count, start.elapsed());
    println!("[wok-vector] done");
}
