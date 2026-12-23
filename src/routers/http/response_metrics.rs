//! Observe public OpenAI HTTP response bodies without changing their framing.

use std::time::Instant;

use metrics::histogram;
use serde_json::Value;

use super::sse::{event_fields, FrameScanner};

const BODY_LIMIT: usize = 1024 * 1024;

pub(super) fn supports_route(route: &str) -> bool {
    matches!(
        route,
        "/v1/completions" | "/v1/chat/completions" | "/v1/responses"
    )
}

pub(super) fn is_error(value: &Value) -> bool {
    value.get("error").is_some_and(|err| !err.is_null())
        || value.get("object").and_then(Value::as_str) == Some("error")
}

pub(super) fn choices(value: &Value) -> Option<&[Value]> {
    value.get("choices")?.as_array().map(Vec::as_slice)
}

pub(super) fn has_aborted_choice(route: &str, choices: Option<&[Value]>) -> bool {
    matches!(route, "/v1/completions" | "/v1/chat/completions")
        && choices.is_some_and(|choices| {
            choices
                .iter()
                .any(|choice| choice.get("finish_reason").and_then(Value::as_str) == Some("abort"))
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResponseOutcome {
    Success,
    Pending,
    Failure,
}

pub(super) fn responses_outcome(value: &Value) -> ResponseOutcome {
    if is_error(value) {
        return ResponseOutcome::Failure;
    }
    match value.get("status").and_then(Value::as_str) {
        Some("completed") => ResponseOutcome::Success,
        Some("queued" | "in_progress") => ResponseOutcome::Pending,
        Some("incomplete")
            if value
                .pointer("/incomplete_details/reason")
                .and_then(Value::as_str)
                == Some("max_output_tokens") =>
        {
            ResponseOutcome::Success
        }
        _ => ResponseOutcome::Failure,
    }
}

pub(super) struct Sse {
    route: &'static str,
    echo: bool,
    scanner: FrameScanner,
    event: Vec<u8>,
    oversized: bool,
    uncertain: bool,
    first_event: bool,
    first_output: bool,
    terminal: bool,
    failed: bool,
}

impl Sse {
    pub(super) fn new(route: &'static str, echo: bool) -> Self {
        Self {
            route,
            echo,
            scanner: FrameScanner::default(),
            event: Vec::new(),
            oversized: false,
            uncertain: false,
            first_event: true,
            first_output: false,
            terminal: false,
            failed: false,
        }
    }

    pub(super) fn observe(&mut self, mut bytes: &[u8], started: Instant, at: Instant) {
        while !bytes.is_empty() && !self.first_output {
            // If the preceding completed event ended at the CR of a CRLF delimiter,
            // consume its carried-over LF before charging bytes to the next event.
            if self.event.is_empty() && !self.oversized && std::mem::take(&mut self.scanner.skip_lf)
            {
                if let Some(rest) = bytes.strip_prefix(b"\n") {
                    bytes = rest;
                    continue;
                }
            }
            let end = self.scanner.frame_end(bytes);
            let len = end.unwrap_or(bytes.len());
            if !self.oversized && len <= BODY_LIMIT - self.event.len() {
                self.event.extend_from_slice(&bytes[..len]);
            } else {
                self.oversized = true;
                self.event.clear();
            }
            bytes = &bytes[len..];
            if end.is_some() {
                let first_event = std::mem::take(&mut self.first_event);
                if std::mem::take(&mut self.oversized) {
                    // The omitted event could hide output or a failure.
                    self.uncertain = true;
                    continue;
                }
                let event = std::mem::take(&mut self.event);
                let fields = if first_event {
                    event.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&event)
                } else {
                    &event
                };
                if self.event(fields) && !self.uncertain && !self.first_output {
                    self.first_output = true;
                    histogram!("vllm_router_ttft_seconds", "route" => self.route, "stream" => "true")
                        .record(at.duration_since(started).as_secs_f64());
                }
                self.event = event;
                self.event.clear();
            }
        }
    }

    fn event(&mut self, event: &[u8]) -> bool {
        let (kind, data) = event_fields(event);
        let kind = kind.and_then(|kind| std::str::from_utf8(kind).ok());
        let failed = |kind| matches!(kind, "error" | "response.failed" | "response.cancelled");
        let incomplete_header = kind == Some("response.incomplete");
        if kind.is_some_and(failed)
            || (incomplete_header && (self.route != "/v1/responses" || data.is_empty()))
        {
            self.failed = true;
            return false;
        }
        if data.is_empty() {
            return false;
        }
        if data == b"[DONE]" {
            // Responses may append the sentinel after a terminal event, but
            // only the event itself can establish a successful response.
            if self.route == "/v1/responses" {
                self.failed |= !self.terminal || incomplete_header;
            } else {
                self.terminal = true;
            }
            return false;
        }
        let Ok(value) = serde_json::from_slice::<Value>(&data) else {
            // A malformed data event is not successful stream evidence.
            self.failed = true;
            return false;
        };
        let event_type = value
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let incomplete_event = incomplete_header || event_type == "response.incomplete";
        let choices = choices(&value);
        if is_error(&value) || failed(event_type) || has_aborted_choice(self.route, choices) {
            self.failed = true;
            return false;
        }
        if self.failed || (self.terminal && !incomplete_event) {
            return false;
        }
        if incomplete_event || (self.route == "/v1/responses" && event_type == "response.completed")
        {
            let response = &value["response"];
            if self.route != "/v1/responses"
                || responses_outcome(response) != ResponseOutcome::Success
                || (incomplete_event && response["status"] != "incomplete")
            {
                self.failed = true;
            } else if !self.terminal {
                self.terminal = true;
            }
            return false;
        }
        if self.route == "/v1/responses" {
            return matches!(
                event_type,
                "response.output_text.delta"
                    | "response.refusal.delta"
                    | "response.reasoning_text.delta"
                    | "response.reasoning_summary_text.delta"
                    | "response.function_call_arguments.delta"
            ) && nonempty(value.get("delta"))
                && !self.echo;
        }
        let Some(choices) = choices else {
            return false;
        };
        if self.echo {
            return false;
        }
        choices.iter().any(|choice| {
            if self.route == "/v1/completions" {
                nonempty(choice.get("text"))
            } else {
                let Some(delta) = choice.get("delta") else {
                    return false;
                };
                ["content", "reasoning_content", "reasoning", "refusal"]
                    .iter()
                    .any(|key| nonempty(delta.get(*key)))
                    || nonempty(delta.pointer("/function_call/arguments"))
                    || delta
                        .get("tool_calls")
                        .and_then(Value::as_array)
                        .is_some_and(|tools| {
                            tools
                                .iter()
                                .any(|tool| nonempty(tool.pointer("/function/arguments")))
                        })
            }
        })
    }
}

fn nonempty(value: Option<&Value>) -> bool {
    value.and_then(Value::as_str).is_some_and(|s| !s.is_empty())
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use std::time::Duration;

    const RESPONSES: &str = "/v1/responses";
    const COMPLETIONS: &str = "/v1/completions";
    const CHAT: &str = "/v1/chat/completions";

    fn recorder() -> metrics_exporter_prometheus::PrometheusRecorder {
        metrics_exporter_prometheus::PrometheusBuilder::new()
            .set_buckets(&[0.01, 1., 10.])
            .unwrap()
            .build_recorder()
    }

    fn feed(observer: &mut Sse, chunks: &[String]) {
        let now = Instant::now();
        for (n, chunk) in chunks.iter().enumerate() {
            observer.observe(
                chunk.as_bytes(),
                now,
                now + Duration::from_millis(n as u64 + 1),
            );
        }
    }

    #[test]
    fn classifies_chat_output_without_counting_metadata() {
        let mut sse = Sse::new(CHAT, false);
        assert!(!sse.event(br#"data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}"#));
        assert!(!sse.event(br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"id":"call","function":{"name":"lookup","arguments":""}}]}}]}"#));
        assert!(sse.event(br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"arguments":"{"}}]}}]}"#));
        assert!(
            sse.event(br#"data: {"choices":[{"index":0,"delta":{"reasoning_content":"think"}}]}"#)
        );
        assert!(sse.event(br#"data: {"choices":[{"index":0,"delta":{"content":"yes"}}]}"#));
    }

    #[test]
    fn skips_echo_and_responses_metadata() {
        let mut sse = Sse::new(COMPLETIONS, true);
        assert!(!sse.event(br#"data: {"choices":[{"index":0,"text":"echo and maybe output"}]}"#));
        let mut sse = Sse::new(RESPONSES, false);
        assert!(
            !sse.event(br#"data: {"type":"response.output_item.added","item":{"type":"message"}}"#)
        );
        assert!(sse.event(br#"data: {"type":"response.output_text.delta","delta":"hello"}"#));
        assert!(!sse.event(br#"data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":3,"output_tokens":1}}}"#));
        assert!(sse.terminal);
        assert!(!sse.event(b"event: response.failed"));
        assert!(sse.failed);
    }

    #[test]
    fn ttft_records_first_token_before_later_oversized_frame_across_chunkings() {
        let first = "data: {\"choices\":[{\"text\":\"hi\"}]}\n\n".to_owned();
        let oversized = format!(
            "data: {{\"choices\":[{{\"text\":\"{}\"}}]}}\n\n",
            "x".repeat(BODY_LIMIT + 16)
        );
        let done = "data: [DONE]\n\n";
        let ttft_key =
            format!("vllm_router_ttft_seconds_count{{route=\"{COMPLETIONS}\",stream=\"true\"}} 1");

        for (chunks, expect_ttft) in [
            // Generated event followed by an oversized event: TTFT is recorded
            // identically whether split across body frames or coalesced in one.
            (vec![first.clone(), format!("{oversized}{done}")], true),
            (vec![format!("{first}{oversized}{done}")], true),
            // Oversized event before the first generated event: earlier frame
            // is uncertain, so TTFT is suppressed in both chunkings.
            (vec![oversized.clone(), format!("{first}{done}")], false),
            (vec![format!("{oversized}{first}{done}")], false),
        ] {
            let recorder = recorder();
            let mut observer = Sse::new(COMPLETIONS, false);
            metrics::with_local_recorder(&recorder, || {
                feed(&mut observer, &chunks);
            });
            let scrape = recorder.handle().render();
            assert_eq!(
                scrape.lines().any(|line| line == ttft_key),
                expect_ttft,
                "expect_ttft={expect_ttft}, chunks_len={}, scrape={scrape}",
                chunks.len()
            );
        }
    }

    #[test]
    fn carried_over_crlf_lf_is_excluded_from_next_event_body_limit() {
        let preceding = ": keepalive\r\n\r\n";
        let preceding_to_cr = &preceding[..preceding.len() - 1];

        let out_prefix = "data: {\"choices\":[{\"text\":\"";
        let out_suffix = "\"}]}\r\n\r\n";
        let exact_output = format!(
            "{out_prefix}{}{out_suffix}",
            "x".repeat(BODY_LIMIT - out_prefix.len() - out_suffix.len())
        );
        assert_eq!(exact_output.len(), BODY_LIMIT);
        let exact_output_to_cr = &exact_output[..exact_output.len() - 1];

        let multiline_header = "event: message\r\n";
        let multiline_body = format!(
            "{out_prefix}{}{out_suffix}",
            "m".repeat(BODY_LIMIT - multiline_header.len() - out_prefix.len() - out_suffix.len())
        );
        let exact_multiline = format!("{multiline_header}{multiline_body}");
        assert_eq!(exact_multiline.len(), BODY_LIMIT);

        let u_prefix = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3},\"pad\":\"";
        let u_suffix = "\"}\r\n\r\n";
        let exact_usage = format!(
            "{u_prefix}{}{u_suffix}",
            "y".repeat(BODY_LIMIT - u_prefix.len() - u_suffix.len())
        );
        assert_eq!(exact_usage.len(), BODY_LIMIT);

        let done = "data: [DONE]\r\n\r\n";
        let ttft_key =
            format!("vllm_router_ttft_seconds_count{{route=\"{COMPLETIONS}\",stream=\"true\"}} 1");

        for chunks in [
            // Coalesced in a single body chunk.
            vec![format!("{preceding}{exact_output}{exact_usage}{done}")],
            // Split between CR and LF of preceding delimiter, followed by a full
            // BODY_LIMIT output event in the same chunk (1 + BODY_LIMIT bytes).
            vec![
                preceding_to_cr.to_owned(),
                format!("\n{exact_output}"),
                exact_usage.clone(),
                done.to_owned(),
            ],
            // Isolated 1-byte carried-over LF chunk followed by full BODY_LIMIT events.
            vec![
                preceding_to_cr.to_owned(),
                "\n".to_owned(),
                exact_output.clone(),
                exact_usage.clone(),
                done.to_owned(),
            ],
            // Split at output event's final CR, followed by a full BODY_LIMIT usage event.
            vec![
                format!("{preceding}{exact_output_to_cr}"),
                format!("\n{exact_usage}{done}"),
            ],
            // Bare-CR preceding delimiter leaves non-LF leading byte of exact-limit event intact.
            vec![
                ": keepalive\r\r".to_owned(),
                format!("{exact_output}{exact_usage}{done}"),
            ],
            // Mid-event CRLF split inside an exact-limit multi-line event still counts once.
            vec![
                "event: message\r".to_owned(),
                format!("\n{multiline_body}{exact_usage}{done}"),
            ],
        ] {
            let recorder = recorder();
            let mut observer = Sse::new(COMPLETIONS, false);
            metrics::with_local_recorder(&recorder, || {
                feed(&mut observer, &chunks);
            });
            let scrape = recorder.handle().render();
            assert!(
                scrape.lines().any(|line| line == ttft_key),
                "missing TTFT for chunks_len={}: {scrape}",
                chunks.len()
            );
        }

        // One byte over BODY_LIMIT (and unfinished oversized mid-event CR/LF splits)
        // are still rejected across chunkings.
        let over_suffix = "\"}]}\n\n";
        let over_output = format!(
            "{out_prefix}{}{over_suffix}",
            "z".repeat(BODY_LIMIT + 1 - out_prefix.len() - over_suffix.len())
        );
        assert_eq!(over_output.len(), BODY_LIMIT + 1);
        for chunks in [
            vec![format!("{preceding}{over_output}{exact_usage}{done}")],
            vec![
                preceding_to_cr.to_owned(),
                format!("\n{over_output}{exact_usage}{done}"),
            ],
            vec![
                format!("data: {}\r", "z".repeat(BODY_LIMIT)),
                format!("\ndata: tail\r\n\r\n{exact_output}{exact_usage}{done}"),
            ],
        ] {
            let recorder = recorder();
            let mut observer = Sse::new(COMPLETIONS, false);
            metrics::with_local_recorder(&recorder, || {
                feed(&mut observer, &chunks);
            });
            let scrape = recorder.handle().render();
            assert!(!scrape.lines().any(|line| line == ttft_key), "{scrape}");
        }
    }
}
