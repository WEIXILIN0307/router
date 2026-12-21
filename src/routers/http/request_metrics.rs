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
use metrics::{counter, gauge, histogram, Gauge};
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

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Queued,
    Routing,
    Prefill,
    Decode,
    Streaming,
}

impl Phase {
    fn label(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Routing => "routing",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Streaming => "streaming",
        }
    }
}

struct RequestState {
    phase: Phase,
    prefill_pending: bool,
    parallel_failure: Option<Handoff>,
    model: Option<(String, Gauge)>,
    upstream_completed: bool,
    stream: bool,
    echo: bool,
    preprocess: Option<StageTimer>,
    handoff_pending: Option<PendingHandoff>,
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

    fn mark_upstream_completed(&mut self) {
        self.upstream_completed = true;
    }

    fn finish_on_drop(&mut self) {
        let cancelled = self.active() && !self.upstream_completed;
        self.release();
        if cancelled {
            // When both P/D legs are outstanding, P gates the response
            // and wins over D. Once P finishes, D owns the wait.
            let stage = if self.prefill_pending {
                Phase::Prefill
            } else {
                self.phase
            };
            counter!("vllm_router_requests_cancelled_total", "stage" => stage.label()).increment(1);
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
    let mut previous_phase = Phase::Routing;
    poll_fn(|cx| {
        let result = future.as_mut().poll(cx);
        match &result {
            Poll::Pending if !queued => {
                queued = true;
                if let Some(routing) = routing.as_deref_mut() {
                    routing.pause();
                }
                previous_phase = REQUEST
                    .try_with(|request| std::mem::replace(&mut request.lock().phase, Phase::Queued))
                    .unwrap_or(Phase::Routing);
            }
            Poll::Ready(_) if queued => {
                phase(previous_phase);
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

/// Transition an admitted HTTP inference request from admission queueing into
/// request preprocessing, decoupling `concurrency_limit_middleware` from metrics.
pub(crate) async fn admitted(request: Request, next: Next) -> Response {
    let _ = REQUEST.try_with(|state| {
        let mut state = state.lock();
        if state.active() {
            state.phase = Phase::Routing;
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

#[derive(Clone, Copy)]
pub(super) enum Handoff {
    Ok,
    Rejected,
    Timeout,
    Failed,
}

#[derive(Clone, Copy)]
enum PendingHandoff {
    Outcome,
    FailureOnly,
}

impl Handoff {
    fn record(self) {
        let result = match self {
            Self::Ok => "ok",
            Self::Rejected => "rejected",
            Self::Timeout => "timeout",
            Self::Failed => "failed",
        };
        counter!("vllm_router_pd_handoff_total", "result" => result).increment(1);
    }

    /// Records a terminal P/D handoff outcome and marks `upstream_completed = true`
    /// so dropping the request guard afterward does not attribute this upstream
    /// outcome to client cancellation. Callers that retry after a failure must
    /// reset completion state via [`retrying()`].
    pub(super) fn observed(self) {
        let _ = REQUEST.try_with(|request| {
            let mut state = request.lock();
            if state.active() {
                state.mark_upstream_completed();
                self.record();
            }
        });
    }

    /// Classifies a non-success HTTP status and records it via [`Self::observed`],
    /// including marking the request upstream-completed.
    pub(super) fn http_failure(status: http::StatusCode) {
        if let Some(failure) = Self::from_status(status) {
            failure.observed();
        }
    }

    pub(super) fn from_status(status: http::StatusCode) -> Option<Self> {
        (!status.is_success()).then(|| {
            if matches!(
                status,
                http::StatusCode::REQUEST_TIMEOUT | http::StatusCode::GATEWAY_TIMEOUT
            ) {
                Self::Timeout
            } else if status.is_client_error() {
                Self::Rejected
            } else {
                Self::Failed
            }
        })
    }

    pub(super) fn from_error(error: &(dyn std::error::Error + 'static)) -> Self {
        let mut source = Some(error);
        while let Some(error) = source {
            if error
                .downcast_ref::<reqwest::Error>()
                .is_some_and(reqwest::Error::is_timeout)
            {
                return Self::Timeout;
            }
            if let Some(pd) = error.downcast_ref::<super::pd_request_error::PdRequestError>() {
                return Self::from_status(pd.status()).unwrap_or(Self::Failed);
            }
            // SSE rewriting wraps the sanitized P/D error in io::Error. Its
            // source() skips the wrapped error itself.
            source = match error.downcast_ref::<std::io::Error>() {
                Some(io) => io.get_ref().map(|inner| inner as &dyn std::error::Error),
                None => error.source(),
            };
        }
        Self::Failed
    }

    pub(super) fn pending(verified_envelope: bool) {
        Self::pending_after_prefill(verified_envelope, true);
    }

    pub(super) fn pending_after_prefill(verified_envelope: bool, prefill_terminal: bool) {
        let pending = verified_envelope.then_some(if prefill_terminal {
            PendingHandoff::Outcome
        } else {
            PendingHandoff::FailureOnly
        });
        let _ = REQUEST.try_with(|request| request.lock().handoff_pending = pending);
    }
}

/// Keep one failure per attempt, even when the client drops the join.
/// A leg drained in a background task no longer has the request scope.
pub(super) struct ParallelHandoff(Option<Arc<Mutex<RequestState>>>);

impl ParallelHandoff {
    pub(super) fn new() -> Self {
        Self(REQUEST.try_with(Arc::clone).ok())
    }

    pub(super) fn prefill(failure: Handoff) {
        Self::observe(failure, true);
    }

    pub(super) fn decode(failure: Handoff) {
        Self::observe(failure, false);
    }

    fn observe(failure: Handoff, prefill: bool) {
        let _ = REQUEST.try_with(|request| {
            let mut state = request.lock();
            if state.active() {
                state.mark_upstream_completed();
                // Prefer the prefill failure if both legs fail.
                if prefill || state.parallel_failure.is_none() {
                    state.parallel_failure = Some(failure);
                }
            }
        });
    }

    pub(super) fn finish(self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|request| request.lock().parallel_failure.is_some())
    }
}

impl Drop for ParallelHandoff {
    fn drop(&mut self) {
        if let Some(failure) = self
            .0
            .as_ref()
            .and_then(|request| request.lock().parallel_failure.take())
        {
            failure.record();
        }
    }
}

pub(super) fn phase(phase: Phase) {
    let _ = REQUEST.try_with(|request| request.lock().phase = phase);
}

/// Record that upstream has already produced a terminal outcome so dropping
/// the request guard will not attribute the request to client cancellation.
pub(super) fn mark_upstream_completed() {
    let _ = REQUEST.try_with(|request| request.lock().mark_upstream_completed());
}

pub(super) fn retrying() {
    let _ = REQUEST.try_with(|request| {
        let mut state = request.lock();
        state.phase = Phase::Routing;
        state.upstream_completed = false;
    });
}

pub(super) fn prefill_pending(pending: bool) {
    let _ = REQUEST.try_with(|request| request.lock().prefill_pending = pending);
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
        phase: Phase::Queued,
        prefill_pending: false,
        parallel_failure: None,
        model,
        upstream_completed: false,
        stream: false,
        echo: false,
        preprocess: None,
        handoff_pending: None,
    }));
    let guard = RequestGuard(state.clone());
    let response = REQUEST.scope(state.clone(), next.run(request)).await;
    let (mut parts, body) = response.into_parts();
    let (is_stream, echo, enabled, handoff_pending) = {
        let mut state = state.lock();
        state.preprocess.take();
        (
            state.stream,
            state.echo,
            state.active(),
            state.handoff_pending,
        )
    };
    if !enabled || body.is_end_stream() {
        // Hyper need not poll an empty buffered body. A successful status
        // without any response bytes cannot complete a pending handoff.
        if enabled && handoff_pending.is_some() && parts.status.is_success() {
            Handoff::Failed.record();
        }
        guard.complete();
        return Response::from_parts(parts, body);
    }

    // Error headers rule out client cancellation, but a passthrough error
    // body can still be in flight. Keep the guard until the body terminates.
    if !parts.status.is_success() {
        guard.mark_upstream_completed();
    } else if is_stream {
        state.lock().phase = Phase::Streaming;
    } else if body.size_hint().exact().is_some() {
        // This non-streaming body already completed upstream.
        guard.mark_upstream_completed();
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
        if handoff_pending.is_some() && parts.status.is_success() {
            Handoff::Failed.record();
        }
        guard.complete();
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
            handoff_pending,
            remaining_bytes,
            saw_data: false,
        }),
    )
}

struct RequestGuard(Arc<Mutex<RequestState>>);

impl RequestGuard {
    fn complete(self) {
        self.mark_upstream_completed();
    }

    fn mark_upstream_completed(&self) {
        self.0.lock().mark_upstream_completed();
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.0.lock().finish_on_drop();
    }
}

struct MeasuredBody {
    body: Body,
    guard: Option<RequestGuard>,
    observer: Option<Observer>,
    started: Instant,
    route: &'static str,
    evidence: Option<ProducerEvidence>,
    handoff_pending: Option<PendingHandoff>,
    remaining_bytes: Option<u64>,
    saw_data: bool,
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
                if !bytes.is_empty() {
                    this.saw_data = true;
                }
                consume_bytes(&mut this.remaining_bytes, bytes.len());
                if let Some(observer) = &mut this.observer {
                    observer.observe(bytes, this.started, Instant::now());
                    if observer.terminal() {
                        if let Some(guard) = &this.guard {
                            guard.mark_upstream_completed();
                        }
                    }
                }
            }
            let failed = frame.as_ref().is_some_and(Result::is_err)
                || this.evidence.as_ref().is_some_and(ProducerEvidence::failed);
            if failed {
                if let Some(guard) = &this.guard {
                    guard.mark_upstream_completed();
                }
            }
            if frame.as_ref().is_none_or(Result::is_err)
                || this.body.is_end_stream()
                || this.remaining_bytes == Some(0)
            {
                if let Some(Err(error)) = frame {
                    if this.handoff_pending.take().is_some() {
                        Handoff::from_error(error).record();
                    }
                }
                if !failed {
                    // Opaque payloads only provide HTTP-level evidence. An observer
                    // returning None (e.g. a queued response) must stay uncounted.
                    let observed = match this.observer.take() {
                        Some(observer) => {
                            let usage = this.evidence.as_ref().and_then(|e| *e.0.usage.lock());
                            observer.finish(this.route, usage)
                        }
                        None => Some(this.saw_data),
                    };
                    match (this.handoff_pending.take(), observed) {
                        (Some(PendingHandoff::Outcome), Some(true)) => Handoff::Ok.record(),
                        (Some(_), Some(false)) => Handoff::Failed.record(),
                        _ => {}
                    }
                }
                if let Some(guard) = this.guard.take() {
                    guard.complete();
                }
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

impl Drop for MeasuredBody {
    fn drop(&mut self) {
        // The client may stop reading as soon as it sees an upstream error.
        // EOF and transport errors already settle the pending handoff in poll_frame.
        if self.observer.as_ref().is_some_and(Observer::failed)
            && self.handoff_pending.take().is_some()
        {
            Handoff::Failed.record();
        }
        if self.body.is_end_stream() || self.evidence.as_ref().is_some_and(ProducerEvidence::failed)
        {
            if let Some(guard) = self.guard.take() {
                guard.complete();
            }
        }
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
                    assert!(!scrape.contains("vllm_router_requests_cancelled_total"));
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
    fn parallel_handoff_prefers_prefill_and_suppresses_cancellation() {
        let recorder = local_recorder();
        let handle = recorder.handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let state = Arc::new(Mutex::new(RequestState {
                    phase: Phase::Decode,
                    prefill_pending: true,
                    parallel_failure: None,
                    model: Some(start_gauge("m")),
                    upstream_completed: false,
                    stream: false,
                    echo: false,
                    preprocess: None,
                    handoff_pending: None,
                }));
                let guard = RequestGuard(state.clone());
                REQUEST
                    .scope(state, async {
                        let handoff = ParallelHandoff::new();
                        ParallelHandoff::decode(Handoff::Timeout);
                        ParallelHandoff::prefill(Handoff::Rejected);
                        // Dropping without finish (as on client disconnect) settles once with Prefill winning.
                        drop(handoff);
                    })
                    .await;
                drop(guard);
                let scrape = handle.render();
                assert!(scrape
                    .lines()
                    .any(|line| line == "vllm_router_pd_handoff_total{result=\"rejected\"} 1"));
                assert!(!scrape.contains("result=\"timeout\""));
                assert!(!scrape.contains("vllm_router_requests_cancelled_total"));
                assert!(scrape
                    .lines()
                    .any(|line| line == "vllm_router_active_requests{model=\"m\"} 0"));
            })
        });
    }

    #[tokio::test]
    async fn handoff_without_a_payload_observer() {
        for (path, body, prefill_terminal, expected) in [
            ("/generate", "ok", true, Some("ok")),
            ("/v1/completions", "", true, Some("failed")),
            ("/v1/responses", "ok", false, None),
        ] {
            let recorder = local_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            let app = Router::new()
                .route(
                    path,
                    post(move || async move {
                        Handoff::pending_after_prefill(true, prefill_terminal);
                        body
                    }),
                )
                .layer(axum::middleware::from_fn(measure));
            let request = Request::post(path).body(Body::empty()).unwrap();
            let response = app.oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                axum::body::to_bytes(response.into_body(), 4096)
                    .await
                    .unwrap(),
                body
            );

            let scrape = recorder.handle().render();
            let mut samples = scrape
                .lines()
                .filter(|l| l.starts_with("vllm_router_pd_handoff_total{"));
            let expected = expected
                .map(|result| format!(r#"vllm_router_pd_handoff_total{{result="{result}"}} 1"#));
            assert_eq!(samples.next(), expected.as_deref(), "{path}");
            assert_eq!(samples.next(), None);
            assert!(!scrape.contains("vllm_router_requests_cancelled_total"));
            assert!(!scrape.contains("vllm_router_ttft_seconds"));
            assert!(!scrape.contains("vllm_router_input_tokens"));
        }
    }

    #[test]
    fn admitted_layer_transitions_queued_to_routing_and_preprocess() {
        let recorder = local_recorder();
        let handle = recorder.handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                // Dropping before `admitted` runs attributes cancellation to `queued`.
                let (entered_tx, entered_rx) = oneshot::channel();
                let entered_tx = Arc::new(Mutex::new(Some(entered_tx)));
                let blocking_limiter = move |req: Request, next: Next| {
                    let entered_tx = entered_tx.clone();
                    async move {
                        let _ = entered_tx.lock().take().unwrap().send(());
                        std::future::pending::<()>().await;
                        next.run(req).await
                    }
                };
                let app = Router::new()
                    .route("/v1/completions", post(|| async { StatusCode::OK }))
                    .route_layer(axum::middleware::from_fn(admitted))
                    .route_layer(axum::middleware::from_fn(blocking_limiter))
                    .route_layer(axum::middleware::from_fn(measure));
                let task = tokio::spawn(
                    app.oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/completions")
                            .body(Body::empty())
                            .unwrap(),
                    ),
                );
                entered_rx.await.unwrap();
                assert!(!handle.render().contains("stage=\"preprocess\""));
                task.abort();
                let _ = task.await;
                let scrape = handle.render();
                assert!(
                    scrape
                        .lines()
                        .any(|line| line
                            == "vllm_router_requests_cancelled_total{stage=\"queued\"} 1")
                );

                // Passing `admitted` starts `preprocess` and shifts cancellation to `routing`.
                let (ready_tx, ready_rx) = oneshot::channel();
                let ready_tx = Arc::new(Mutex::new(Some(ready_tx)));
                let app = Router::new()
                    .route(
                        "/v1/completions",
                        post(move || {
                            let ready_tx = ready_tx.clone();
                            async move {
                                let _ = ready_tx.lock().take().unwrap().send(());
                                std::future::pending::<StatusCode>().await
                            }
                        }),
                    )
                    .route_layer(axum::middleware::from_fn(admitted))
                    .route_layer(axum::middleware::from_fn(measure));
                let task = tokio::spawn(
                    app.oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/completions")
                            .body(Body::empty())
                            .unwrap(),
                    ),
                );
                ready_rx.await.unwrap();
                assert!(handle
                    .render()
                    .lines()
                    .any(|line| line == "vllm_router_stage_requests{stage=\"preprocess\"} 1"));
                task.abort();
                let _ = task.await;
                let scrape = handle.render();
                assert!(scrape.lines().any(
                    |line| line == "vllm_router_requests_cancelled_total{stage=\"routing\"} 1"
                ));
                assert!(scrape
                    .lines()
                    .any(|line| line == "vllm_router_stage_requests{stage=\"preprocess\"} 0"));
            })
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
                assert!(!scrape.contains("vllm_router_requests_cancelled_total"));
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
                            Handoff::pending(true);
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
                assert!(!scrape.contains("vllm_router_requests_cancelled_total"), "{scrape}");
                assert!(
                    scrape
                        .lines()
                        .any(|line| line == r#"vllm_router_pd_handoff_total{result="ok"} 1"#),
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
