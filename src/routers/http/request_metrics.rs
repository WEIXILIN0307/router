//! Request metrics scoped to one HTTP inference request, outside retry and P/D attempts.

use std::{
    future::{poll_fn, Future},
    pin::Pin,
    sync::Arc,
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

fn start_gauge(model: &str) -> (String, Gauge) {
    let gauge = gauge!("vllm_router_active_requests", "model" => model.to_owned());
    gauge.increment(1);
    (model.to_owned(), gauge)
}

struct RequestState {
    model: Option<(String, Gauge)>,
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
        || !is_measured_route(request.uri().path())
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

fn is_measured_route(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/responses"
            | "/generate"
            | "/inference/v1/generate"
    )
}

async fn track_request(request: Request, next: Next, count_on_entry: bool) -> Response {
    let model = count_on_entry.then(|| start_gauge("unresolved"));
    let state = Arc::new(Mutex::new(RequestState {
        model,
        preprocess: None,
    }));
    let guard = RequestGuard(state.clone());
    let response = REQUEST.scope(state.clone(), next.run(request)).await;
    state.lock().preprocess.take();
    if !state.lock().active() || response.body().is_end_stream() {
        return response;
    }
    response.map(|body| {
        Body::new(MeasuredBody {
            body,
            guard: Some(guard),
        })
    })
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
            if frame.as_ref().is_none_or(Result::is_err) || this.body.is_end_stream() {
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
}
