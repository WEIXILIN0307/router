//! Request metrics scoped to one HTTP inference request, outside retry and P/D attempts.

use std::{
    future::{poll_fn, Future},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use http_body::{Body as HttpBody, Frame, SizeHint};
use metrics::{gauge, histogram, Gauge};
use parking_lot::Mutex;

use crate::{
    config::types::RoutingMode,
    core::{ConnectionMode, Worker},
    server::AppContext,
};

use super::response_metrics::{Observer, Usage};

fn start_gauge(model: &str) -> (String, Gauge) {
    let gauge = gauge!("vllm_router_active_requests", "model" => model.to_owned());
    gauge.increment(1);
    (model.to_owned(), gauge)
}

struct RequestState {
    model: Option<(String, Gauge)>,
    stream: bool,
    echo: bool,
    preprocess: Option<StageTimer>,
}

impl RequestState {
    fn active(&self) -> bool {
        self.model.is_some()
    }

    fn release(&mut self) {
        if let Some((_, gauge)) = self.model.take() {
            gauge.decrement(1);
        }
    }
}

tokio::task_local! {
    static REQUEST: Arc<Mutex<RequestState>>;
}

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Preprocess,
    Route,
    PrefillDispatch,
    DecodeDispatch,
}

impl Stage {
    fn label(self) -> &'static str {
        match self {
            Self::Preprocess => "preprocess",
            Self::Route => "route",
            Self::PrefillDispatch => "prefill_dispatch",
            Self::DecodeDispatch => "decode_dispatch",
        }
    }
}

enum TimerState {
    Running(Instant),
    Paused,
}

pub(super) struct StageTimer {
    stage: Stage,
    gauge: Gauge,
    state: TimerState,
    elapsed: Duration,
    discarded: bool,
}

impl StageTimer {
    fn new(stage: Stage) -> Self {
        let gauge = gauge!("vllm_router_stage_requests", "stage" => stage.label());
        gauge.increment(1);
        Self {
            stage,
            gauge,
            state: TimerState::Running(Instant::now()),
            elapsed: Duration::ZERO,
            discarded: false,
        }
    }

    fn pause(&mut self) {
        if let TimerState::Running(started) = std::mem::replace(&mut self.state, TimerState::Paused)
        {
            self.elapsed += started.elapsed();
            self.gauge.decrement(1);
        }
    }

    fn resume(&mut self) {
        debug_assert!(
            matches!(self.state, TimerState::Paused),
            "StageTimer::resume called while already running"
        );
        if matches!(self.state, TimerState::Paused) {
            self.gauge.increment(1);
            self.state = TimerState::Running(Instant::now());
        }
    }

    /// Release the in-flight stage gauge without recording a duration sample
    /// (used when a mixed-pool request is handed off to gRPC or falls back before selection).
    pub(super) fn discard(mut self) {
        self.discarded = true;
    }
}

impl Drop for StageTimer {
    fn drop(&mut self) {
        self.pause();
        if !self.discarded {
            histogram!("vllm_router_stage_duration_seconds", "stage" => self.stage.label())
                .record(self.elapsed.as_secs_f64());
        }
    }
}

pub(super) fn active() -> bool {
    REQUEST
        .try_with(|request| request.lock().active())
        .unwrap_or(false)
}

pub(super) fn stage(stage: Stage) -> Option<StageTimer> {
    active().then(|| StageTimer::new(stage))
}

/// Observe an admission future whose only suspension is waiting for capacity.
/// A permit granted on the first poll does not enter the queued phase.
pub(super) async fn admission_wait<T>(
    future: impl Future<Output = T>,
    mut routing: Option<&mut StageTimer>,
) -> T {
    if routing.is_none() && !active() {
        return future.await;
    }
    let mut future = std::pin::pin!(future);
    let mut queued = false;
    poll_fn(|cx| {
        let result = future.as_mut().poll(cx);
        match &result {
            Poll::Pending if !queued => {
                queued = true;
                if let Some(routing) = routing.as_deref_mut() {
                    routing.pause();
                }
            }
            Poll::Ready(_) if queued => {
                if let Some(routing) = routing.as_deref_mut() {
                    routing.resume();
                }
            }
            _ => {}
        }
        result
    })
    .await
}

/// Start preprocessing after admission so queue time is excluded.
pub(crate) async fn admitted(request: Request, next: Next) -> Response {
    let _ = REQUEST.try_with(|state| {
        let mut state = state.lock();
        if state.active() {
            state.preprocess = Some(StageTimer::new(Stage::Preprocess));
        }
    });
    next.run(request).await
}

/// Stop the clock while a mixed pool selects a worker. If selection
/// chooses gRPC, disable() can still discard the pending HTTP sample.
pub(super) fn pause_preprocess() {
    let _ = REQUEST.try_with(|request| {
        if let Some(timer) = request.lock().preprocess.as_mut() {
            timer.pause();
        }
    });
}

pub(super) fn end_preprocess() {
    let _ = REQUEST.try_with(|request| request.lock().preprocess.take());
}

pub(super) fn stream(stream: bool) {
    let _ = REQUEST.try_with(|request| request.lock().stream = stream);
}

pub(super) fn echo(echo: bool) {
    let _ = REQUEST.try_with(|request| request.lock().echo = echo);
}

/// Per-response status for HTTP forwarding loops that run outside the body
/// poll. If a retry discards a response, this evidence is discarded with it.
#[derive(Clone, Default)]
pub(super) struct ProducerEvidence(Arc<ProducerState>);

/// Both body wrappers must settle on the last declared byte, since Hyper
/// may stop polling there. The inner Program wrapper settles first.
pub(super) fn content_length(headers: &http::HeaderMap) -> Option<u64> {
    if headers.contains_key(http::header::TRANSFER_ENCODING) {
        return None;
    }
    headers
        .get(http::header::CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .parse()
        .ok()
}

pub(super) fn consume_bytes(remaining: &mut Option<u64>, count: usize) {
    *remaining = remaining.and_then(|n| n.checked_sub(count as u64));
}

/// An inner observer needs the terminal poll to settle a successful turn.
#[derive(Clone, Copy)]
pub(super) struct RequiresBodyEof;

#[derive(Default)]
struct ProducerState {
    failed: AtomicBool,
    usage: Mutex<Option<Usage>>,
}

impl ProducerEvidence {
    pub(super) fn current() -> Option<Self> {
        active().then(Self::default)
    }

    pub(super) fn fail(evidence: Option<&Self>) {
        if let Some(evidence) = evidence {
            evidence.0.failed.store(true, Ordering::Release);
        }
    }

    pub(super) fn hidden_usage(&self, usage: Usage) {
        *self.0.usage.lock() = Some(usage);
    }

    fn failed(&self) -> bool {
        self.0.failed.load(Ordering::Acquire)
    }
}

fn with_request(f: impl FnOnce(&mut RequestState)) {
    let _ = REQUEST.try_with(|request| f(&mut request.lock()));
}

pub(super) fn worker(worker: &dyn Worker) {
    if worker.connection_mode() == ConnectionMode::Grpc {
        return disable();
    }
    with_request(|state| {
        let name = worker.model_id();
        if state.model.as_ref().is_some_and(|(model, _)| model == name) {
            return;
        }
        state.release();
        state.model = Some(start_gauge(name));
    });
}

pub(super) fn disable() {
    with_request(|state| {
        state.release();
        if let Some(preprocess) = state.preprocess.take() {
            preprocess.discard();
        }
    });
}

pub(crate) async fn middleware(
    State(context): State<Arc<AppContext>>,
    request: Request,
    next: Next,
) -> Response {
    let config = &context.router_config;
    if request.method() != http::Method::POST
        || route_label(request.uri().path()).is_none()
        || config.epd.is_some()
        || matches!(config.mode, RoutingMode::OpenAI { .. })
    {
        return next.run(request).await;
    }

    // The pool can change while admission is pending. Keep the request scope
    // for gRPC-only pools, but wait for HTTP selection to start the gauge.
    let registry = &context.worker_registry;
    let count_on_entry = registry.get_by_connection(&ConnectionMode::Grpc).is_empty()
        || !registry.get_by_connection(&ConnectionMode::Http).is_empty();
    track_request(request, next, count_on_entry).await
}

fn route_label(path: &str) -> Option<&'static str> {
    match path {
        "/v1/chat/completions" => Some("/v1/chat/completions"),
        "/v1/completions" => Some("/v1/completions"),
        "/v1/responses" => Some("/v1/responses"),
        "/generate" => Some("/generate"),
        "/inference/v1/generate" => Some("/inference/v1/generate"),
        _ => None,
    }
}

async fn track_request(request: Request, next: Next, count_on_entry: bool) -> Response {
    let started = Instant::now();
    let route = route_label(request.uri().path()).expect("measured route has a static label");
    let model = count_on_entry.then(|| start_gauge("unresolved"));
    let state = Arc::new(Mutex::new(RequestState {
        model,
        stream: false,
        echo: false,
        preprocess: None,
    }));
    let guard = RequestGuard(state.clone());
    let response = REQUEST.scope(state.clone(), next.run(request)).await;
    let (mut parts, body) = response.into_parts();
    let (is_stream, echo, enabled) = {
        let mut state = state.lock();
        state.preprocess.take();
        (state.stream, state.echo, state.active())
    };
    if !enabled || body.is_end_stream() {
        return Response::from_parts(parts, body);
    }

    let content_type = parts
        .headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<mime::Mime>().ok());
    let identity = parts
        .headers
        .get_all(http::header::CONTENT_ENCODING)
        .iter()
        .all(|value| value.as_bytes().eq_ignore_ascii_case(b"identity"));
    let sse = is_stream
        && content_type
            .as_ref()
            .is_some_and(|ty| ty.essence_str() == "text/event-stream");
    let json = !is_stream
        && content_type.is_some_and(|ty| {
            ty.subtype() == "json" || ty.suffix().is_some_and(|suffix| suffix == "json")
        });
    let observer = (parts.status.is_success() && identity && (sse || json))
        .then(|| Observer::new(route, sse, echo))
        .flatten();
    let evidence = parts.extensions.remove::<ProducerEvidence>();
    let requires_eof = parts.extensions.remove::<RequiresBodyEof>().is_some() || evidence.is_some();
    let remaining_bytes = if body.size_hint().exact().is_some() {
        None
    } else if requires_eof {
        parts.headers.remove(http::header::CONTENT_LENGTH);
        None
    } else {
        content_length(&parts.headers)
    };
    if remaining_bytes == Some(0) {
        return Response::from_parts(parts, body);
    }
    Response::from_parts(
        parts,
        Body::new(MeasuredBody {
            body,
            guard: Some(guard),
            observer,
            started,
            route,
            evidence,
            remaining_bytes,
        }),
    )
}

struct RequestGuard(Arc<Mutex<RequestState>>);

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.0.lock().release();
    }
}

struct MeasuredBody {
    body: Body,
    guard: Option<RequestGuard>,
    observer: Option<Observer>,
    started: Instant,
    route: &'static str,
    evidence: Option<ProducerEvidence>,
    remaining_bytes: Option<u64>,
}

impl HttpBody for MeasuredBody {
    type Data = bytes::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        let result = Pin::new(&mut this.body).poll_frame(cx);
        if let Poll::Ready(frame) = &result {
            if let Some(bytes) = frame.as_ref().and_then(|f| f.as_ref().ok()?.data_ref()) {
                consume_bytes(&mut this.remaining_bytes, bytes.len());
                if let Some(observer) = &mut this.observer {
                    observer.observe(bytes, this.started, Instant::now());
                }
            }
            let failed = frame.as_ref().is_some_and(Result::is_err)
                || this.evidence.as_ref().is_some_and(ProducerEvidence::failed);
            if frame.as_ref().is_none_or(Result::is_err)
                || this.body.is_end_stream()
                || this.remaining_bytes == Some(0)
            {
                if !failed {
                    if let Some(observer) = this.observer.take() {
                        let usage = this.evidence.as_ref().and_then(|e| *e.0.usage.lock());
                        observer.finish(this.route, usage);
                    }
                }
                this.guard.take();
            }
        }
        result
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use axum::{
        http::{header, StatusCode},
        response::IntoResponse,
        routing::post,
        Router,
    };
    use tokio::sync::oneshot;
    use tower::ServiceExt;

    async fn measure(request: Request, next: Next) -> Response {
        track_request(request, next, true).await
    }

    fn local_recorder() -> metrics_exporter_prometheus::PrometheusRecorder {
        metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder()
    }

    #[tokio::test]
    async fn http_retry_reactivates_after_grpc_selection() {
        use crate::core::{BasicWorker, WorkerType};

        let recorder = local_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let app = Router::new()
            .route(
                "/v1/completions",
                post(|| async {
                    let grpc = BasicWorker::new("grpc://first".into(), WorkerType::Regular);
                    let http = BasicWorker::new("http://retry".into(), WorkerType::Regular);
                    worker(&grpc);
                    REQUEST.with(|state| assert!(!state.lock().active()));
                    worker(&http);
                    REQUEST.with(|state| assert!(state.lock().active()));
                    StatusCode::OK
                }),
            )
            .layer(axum::middleware::from_fn(measure));
        let request = Request::post("/v1/completions")
            .body(Body::empty())
            .unwrap();
        assert_eq!(app.oneshot(request).await.unwrap().status(), StatusCode::OK);
    }

    #[test]
    fn fixed_length_lazy_error_counts_active_until_drained_or_dropped() {
        let recorder = local_recorder();
        let handle = recorder.handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                for drain in [true, false] {
                    let (send, recv) = oneshot::channel::<bytes::Bytes>();
                    let pending = Arc::new(Mutex::new(Some(recv)));
                    let app = Router::new()
                        .route(
                            "/v1/completions",
                            post(move || async move {
                                let recv = pending.lock().take().unwrap();
                                (
                                    StatusCode::TOO_MANY_REQUESTS,
                                    [(header::CONTENT_LENGTH, "3")],
                                    Body::from_stream(futures_util::stream::once(recv)),
                                )
                                    .into_response()
                            }),
                        )
                        .layer(axum::middleware::from_fn(measure));
                    let response = app
                        .oneshot(
                            Request::builder()
                                .method("POST")
                                .uri("/v1/completions")
                                .body(Body::empty())
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(response.headers()[header::CONTENT_LENGTH], "3");
                    let active = |count| {
                        format!("vllm_router_active_requests{{model=\"unresolved\"}} {count}")
                    };
                    assert!(handle.render().lines().any(|line| line == active(1)));
                    if drain {
                        send.send(bytes::Bytes::from_static(b"err")).unwrap();
                        assert_eq!(
                            axum::body::to_bytes(response.into_body(), 3).await.unwrap(),
                            "err"
                        );
                    } else {
                        drop(response);
                    }
                    let scrape = handle.render();
                    assert!(scrape.lines().any(|line| line == active(0)));
                }
            })
        });
    }

    #[test]
    fn stage_timer_pause_and_resume_keep_gauge_balanced() {
        let recorder = local_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let mut timer = StageTimer::new(Stage::Route);
            assert!(handle
                .render()
                .lines()
                .any(|line| line == "vllm_router_stage_requests{stage=\"route\"} 1"));
            timer.pause();
            timer.pause(); // idempotent
            assert!(handle
                .render()
                .lines()
                .any(|line| line == "vllm_router_stage_requests{stage=\"route\"} 0"));
            timer.resume();
            assert!(handle
                .render()
                .lines()
                .any(|line| line == "vllm_router_stage_requests{stage=\"route\"} 1"));
            drop(timer);
            let scrape = handle.render();
            assert!(scrape
                .lines()
                .any(|line| line == "vllm_router_stage_requests{stage=\"route\"} 0"));
            assert!(scrape
                .lines()
                .any(|line| line == "vllm_router_stage_duration_seconds_count{stage=\"route\"} 1"));
        });
    }

    #[test]
    fn disable_discards_preprocess_without_recording_stage_duration() {
        let recorder = local_recorder();
        let handle = recorder.handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let app = Router::new()
                    .route(
                        "/v1/completions",
                        post(|| async {
                            disable();
                            StatusCode::OK
                        }),
                    )
                    .route_layer(axum::middleware::from_fn(admitted))
                    .route_layer(axum::middleware::from_fn(measure));
                let response = app
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/completions")
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let scrape = handle.render();
                assert!(scrape
                    .lines()
                    .any(|line| line == "vllm_router_active_requests{model=\"unresolved\"} 0"));
                assert!(scrape
                    .lines()
                    .any(|line| line == "vllm_router_stage_requests{stage=\"preprocess\"} 0"));
                assert!(!scrape.contains("vllm_router_stage_duration_seconds"));
            })
        });
    }

    #[test]
    fn hidden_usage_from_producer_evidence_records_token_histograms() {
        let recorder = local_recorder();
        let handle = recorder.handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let app = Router::new()
                    .route(
                        "/v1/completions",
                        post(|| async {
                            stream(true);
                            let evidence = ProducerEvidence::current().unwrap();
                            evidence.hidden_usage((Some(11), Some(3)));
                            let mut response = (
                                [(header::CONTENT_TYPE, "text/event-stream")],
                                "data: {\"choices\":[{\"text\":\"hi\"}]}\n\ndata: [DONE]\n\n",
                            )
                                .into_response();
                            response.extensions_mut().insert(evidence);
                            response
                        }),
                    )
                    .layer(axum::middleware::from_fn(measure));
                let response = app
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/completions")
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let _ = axum::body::to_bytes(response.into_body(), 4096)
                    .await
                    .unwrap();
                let scrape = handle.render();
                assert!(scrape
                    .lines()
                    .any(|line| line
                        == "vllm_router_input_tokens_count{route=\"/v1/completions\"} 1"));
                assert!(scrape
                    .lines()
                    .any(|line| line
                        == "vllm_router_output_tokens_count{route=\"/v1/completions\"} 1"));
            })
        });
    }

    #[test]
    fn fixed_length_tracking_ignores_transfer_encoding_and_overrun() {
        let mut headers = http::HeaderMap::new();
        assert_eq!(content_length(&headers), None);
        headers.insert(header::CONTENT_LENGTH, "0".parse().unwrap());
        assert_eq!(content_length(&headers), Some(0));
        headers.insert(header::CONTENT_LENGTH, "5".parse().unwrap());
        let mut remaining = content_length(&headers);
        consume_bytes(&mut remaining, 3);
        assert_eq!(remaining, Some(2));
        consume_bytes(&mut remaining, 3);
        assert_eq!(remaining, None);
        headers.insert(header::TRANSFER_ENCODING, "chunked".parse().unwrap());
        assert_eq!(content_length(&headers), None);
    }

    #[test]
    fn fixed_length_lazy_json_preserves_content_length_and_records_metrics() {
        let recorder = local_recorder();
        let handle = recorder.handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let payload = br#"{"choices":[{"text":"ok"}],"usage":{"prompt_tokens":5,"completion_tokens":2}}"#;
                let app = Router::new()
                    .route(
                        "/v1/completions",
                        post(move || async move {
                            let len = payload.len().to_string();
                            (
                                StatusCode::OK,
                                [
                                    (header::CONTENT_TYPE, "application/json"),
                                    (header::CONTENT_LENGTH, len.as_str()),
                                ],
                                Body::from_stream(futures_util::stream::once(async move {
                                    Ok::<_, axum::Error>(bytes::Bytes::from_static(payload))
                                })),
                            )
                                .into_response()
                        }),
                    )
                    .layer(axum::middleware::from_fn(measure));
                let response = app
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/completions")
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    response.headers()[header::CONTENT_LENGTH],
                    payload.len().to_string()
                );
                // Simulate Hyper stopping after Content-Length bytes without a trailing None poll.
                use futures_util::StreamExt;
                let mut stream = response.into_body().into_data_stream();
                let chunk = stream.next().await.unwrap().unwrap();
                assert_eq!(chunk.as_ref(), payload);
                drop(stream);

                let scrape = handle.render();
                assert!(
                    scrape
                        .lines()
                        .any(|line| line == r#"vllm_router_active_requests{model="unresolved"} 0"#),
                    "{scrape}"
                );
                assert!(
                    scrape
                        .lines()
                        .any(|line| line == r#"vllm_router_input_tokens_sum{route="/v1/completions"} 5"#),
                    "{scrape}"
                );
                assert!(
                    scrape
                        .lines()
                        .any(|line| line == r#"vllm_router_output_tokens_sum{route="/v1/completions"} 2"#),
                    "{scrape}"
                );
            })
        });
    }
}
