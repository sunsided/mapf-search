//! Moving values between JavaScript and Rust ([`read`], [`write`]), and the time limit.

use js_sys::JSON;
use mapf_search::{Budget, Limits, Stats};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use wasm_bindgen::prelude::*;

use crate::options::{self, LimitOptions};

#[wasm_bindgen]
extern "C" {
    /// Milliseconds on a clock that never goes back. In browsers, workers and Node.
    #[wasm_bindgen(js_namespace = performance)]
    fn now() -> f64;
}

/// Turns a panic, which is a bug in the library, into a JavaScript exception with the
/// message instead of a bare `unreachable`.
#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| {
        wasm_bindgen::throw_str(&format!("bug in mapf-search: {info}"))
    }));
}

/// A JavaScript `Error` with `message`.
#[must_use]
pub fn error(message: &str) -> JsValue {
    js_sys::Error::new(message).into()
}

/// Reads `value` as a `T`. `name` is the argument's name for the error message.
///
/// # Errors
///
/// Returns an `Error` if `value` is not what `T` expects.
pub fn read<T: DeserializeOwned>(name: &str, value: &JsValue) -> Result<T, JsValue> {
    // `undefined` and functions have no JSON form; `null` gives a fitting error message.
    let text = JSON::stringify(value)?.as_string();

    serde_json::from_str(text.as_deref().unwrap_or("null"))
        .map_err(|e| error(&format!("invalid {name}: {e}")))
}

/// Reads the options of a solver; `undefined` means no options.
///
/// # Errors
///
/// Returns an `Error` for an unknown option or a value that does not fit.
pub fn read_options<T: DeserializeOwned>(value: &JsValue) -> Result<(LimitOptions, T), JsValue> {
    let options: Map<String, Value> = if value.is_undefined() {
        Map::new()
    } else {
        read("options", value)?
    };

    options::parse(options).map_err(|message| error(&message))
}

/// Writes `value` as a plain JavaScript value.
///
/// # Errors
///
/// Returns an `Error` if `value` has no JSON form.
pub fn write(value: &impl Serialize) -> Result<JsValue, JsValue> {
    let text = serde_json::to_string(value).map_err(|e| error(&e.to_string()))?;

    JSON::parse(&text)
}

/// The budget for `limits`. The time starts now.
#[must_use]
pub fn budget(limits: LimitOptions) -> impl Budget<Stats> {
    let deadline = limits.timeout_ms.map(|timeout| now() + timeout);

    move |stats: &Stats| {
        limits
            .max_expansions
            .is_some_and(|max| stats.expanded >= max)
            || deadline.is_some_and(|deadline| now() >= deadline)
    }
}

/// The limits for a solver that only counts expansions.
///
/// # Errors
///
/// Returns an `Error` if there is a time limit.
pub fn expansion_limits(limits: LimitOptions) -> Result<Limits, JsValue> {
    if limits.timeout_ms.is_some() {
        return Err(error(
            "option timeoutMs is not supported here; use maxExpansions",
        ));
    }

    Ok(limits
        .max_expansions
        .map_or(Limits::NONE, Limits::expansions))
}
