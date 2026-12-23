#![cfg(all(feature = "cpu", feature = "ready"))]

#[path = "common/metrics.rs"]
mod metrics_test;
#[path = "common/mock_vllm_rs.rs"]
mod mock_vllm_rs;
use metrics_test::{run_scenario, sample, Metrics};

use std::{sync::Arc, time::Duration};

use axum::{
    body::{Body, Bytes},
    extract::State,
    http::{header::CONTENT_TYPE, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post as axum_post},
    Json, Router,
};
use serde_json::{json, Value};
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot},
    task::JoinHandle,
};
use tokio_stream::wrappers::ReceiverStream;
use vllm_router_rs::{
    config::{KvConnector, PolicyConfig, RouterConfig, RoutingMode},
    middleware::{QueueProcessor, QueuedRequest, TokenBucket},
    routers::{RouterFactory, RouterTrait},
    server::{build_app, AppContext, AppState},
};

const COMPLETIONS: &str = "/v1/completions";
const CHAT: &str = "/v1/chat/completions";
const RESPONSES: &str = "/v1/responses";

struct Server {
    url: String,
    task: JoinHandle<()>,
}

impl Server {
    async fn start(app: Router) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self { url, task }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct Call {
    request: Value,
    respond: oneshot::Sender<Response>,
}

struct Worker {
    server: Server,
    calls: mpsc::Receiver<Call>,
}

impl Worker {
    async fn start() -> Self {
        let (tx, calls) = mpsc::channel(8);
        let app = Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route(
                "/query",
                get(|| async { Json(json!({"0":{"engine_id":"mock-p"}})) }),
            )
            .route(
                "/get_server_info",
                get(|| async { Json(json!({"model_id":"test-model","data_parallel_size":1})) }),
            )
            .route(
                "/metrics",
                get(|| async {
                    concat!(
                        "vllm:kv_cache_usage_perc{engine=\"0\"} 0\n",
                        "vllm:num_requests_running{engine=\"0\"} 0\n",
                        "vllm:num_requests_waiting{engine=\"0\"} 0\n",
                    )
                }),
            )
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({"object":"list","data":[{"id":"test-model","object":"model"}]}))
                }),
            )
            .route(COMPLETIONS, axum_post(mock))
            .route(CHAT, axum_post(mock))
            .route(RESPONSES, axum_post(mock))
            .route("/generate", axum_post(mock))
            .route("/v1/completions/render", axum_post(mock))
            .with_state(tx);
        Self {
            server: Server::start(app).await,
            calls,
        }
    }

    async fn call(&mut self) -> Call {
        self.calls.recv().await.unwrap()
    }
}

async fn mock(State(tx): State<mpsc::Sender<Call>>, Json(request): Json<Value>) -> Response {
    let (respond, rx) = oneshot::channel();
    tx.send(Call { request, respond }).await.unwrap();
    rx.await
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn router(config: RouterConfig) -> Server {
    router_with_queue(config, None).await
}

async fn router_with_queue(
    config: RouterConfig,
    queue: Option<mpsc::Sender<QueuedRequest>>,
) -> Server {
    let context = Arc::new(
        AppContext::new(
            config.clone(),
            reqwest::Client::builder()
                .timeout(Duration::from_secs(config.request_timeout_secs))
                .build()
                .unwrap(),
            config.max_concurrent_requests,
            Some(1),
            vec![],
        )
        .unwrap(),
    );
    let router: Arc<dyn RouterTrait> =
        Arc::from(RouterFactory::create_router(&context).await.unwrap());
    Server::start(build_app(
        Arc::new(AppState {
            router,
            context,
            concurrency_queue_tx: queue,
            router_manager: None,
        }),
        1024 * 1024,
        vec![],
        vec![],
        false,
    ))
    .await
}

fn config(mode: RoutingMode) -> RouterConfig {
    RouterConfig {
        mode,
        policy: PolicyConfig::RoundRobin,
        worker_startup_timeout_secs: 5,
        request_timeout_secs: 20,
        retry: vllm_router_rs::config::RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 1,
            jitter_factor: 0.,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn post(server: &Server, path: &str, body: Value) -> JoinHandle<reqwest::Response> {
    let url = format!("{}{path}", server.url);
    tokio::spawn(async move {
        reqwest::Client::new()
            .post(url)
            .json(&body)
            .send()
            .await
            .unwrap()
    })
}

type SseTx = mpsc::Sender<Result<Bytes, std::io::Error>>;

fn stream_reply(call: Call) -> SseTx {
    let (tx, rx) = mpsc::channel(8);
    call.respond
        .send(
            (
                [(CONTENT_TYPE, "text/event-stream")],
                Body::from_stream(ReceiverStream::new(rx)),
            )
                .into_response(),
        )
        .unwrap();
    tx
}

async fn send(tx: &SseTx, bytes: &'static str) {
    tx.send(Ok(Bytes::from_static(bytes.as_bytes())))
        .await
        .unwrap();
}

async fn read_until(response: &mut reqwest::Response, until: &str) {
    let mut content = Vec::new();
    while !content.ends_with(until.as_bytes()) {
        content.extend(response.chunk().await.unwrap().expect("SSE data"));
    }
}

#[tokio::test]
async fn http_gauge_follows_grpc_to_http_replacement() {
    run_scenario(async |metrics| {
        let grpc = mock_vllm_rs::MockVllmRsServer::spawn().await;
        let mut http = Worker::start().await;
        let mut cfg = config(RoutingMode::Regular {
            worker_urls: vec![grpc.grpc_url.clone()],
        });
        // Hold admission until the live pool has changed transport.
        cfg.max_concurrent_requests = 0;
        let (queue, mut rx) = mpsc::channel(2);
        let app = router_with_queue(cfg, Some(queue)).await;
        let submit = || {
            post(
                &app,
                COMPLETIONS,
                json!({"model":"test-model","prompt":"hi"}),
            )
        };
        let queued = submit();
        let before = metrics
            .wait("request queued on gRPC", |_| !rx.is_empty())
            .await;
        assert_eq!(sample(&before, "active_requests", &[]), 0.);

        let client = reqwest::Client::new();
        for (path, url) in [
            ("remove_worker", &grpc.grpc_url),
            ("add_worker", &http.server.url),
        ] {
            client
                .post(format!("{}/{path}?url={url}", app.url))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap();
        }

        let fresh = submit();
        let after = metrics
            .wait("request queued on HTTP", |_| rx.len() == 2)
            .await;
        assert_eq!(sample(&after, "active_requests", &[]), 1.);
        assert_eq!(
            sample(&after, "active_requests", &[("model", "unresolved")]),
            1.
        );

        rx.close();
        QueueProcessor::new(Arc::new(TokenBucket::new(2, 1)), rx, Duration::from_secs(5))
            .run()
            .await;
        let first = http.call().await;
        let second = http.call().await;
        let active = metrics.scrape();
        assert_eq!(
            sample(&active, "active_requests", &[("model", "unknown")]),
            2.
        );
        assert_eq!(sample(&active, "active_requests", &[]), 2.);
        first.respond.send(completion_reply()).unwrap();
        metrics
            .wait("first response drained", |s| {
                sample(s, "active_requests", &[]) == 1.
            })
            .await;
        second.respond.send(completion_reply()).unwrap();
        for request in [queued, fresh] {
            request
                .await
                .unwrap()
                .error_for_status()
                .unwrap()
                .bytes()
                .await
                .unwrap();
        }
        assert_eq!(sample(&metrics.scrape(), "active_requests", &[]), 0.);
    })
    .await;
}

async fn expect_cancel(metrics: &Metrics, stage: &str, all: f64) {
    metrics
        .wait(&format!("{stage} cancellation"), |scrape| {
            sample(scrape, "active_requests", &[]) == 0.
                && sample(scrape, "requests_cancelled_total", &[("stage", stage)]) == 1.
        })
        .await;
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "requests_cancelled_total", &[]), all);
    assert_eq!(sample(&scrape, "stage_requests", &[]), 0.);
}

async fn ordinary(metrics: &Metrics) {
    let mut worker = Worker::start().await;
    let router = router(config(RoutingMode::Regular {
        worker_urls: vec![worker.server.url.clone()],
    }))
    .await;

    // Streaming happy path: bounded model label, TTFT on first complete output event, usage buckets.
    let request = post(
        &router,
        COMPLETIONS,
        json!({"model":"user-generated-label","prompt":"hi","stream":true,"stream_options":{"include_usage":true}}),
    );
    let call = worker.call().await;
    assert_eq!(call.request["stream"], true);
    let tx = stream_reply(call);
    let mut response = request.await.unwrap();

    send(&tx, "data: {\"choices\":[{\"index\":0,\"text\":\"f").await;
    read_until(&mut response, "\"f").await;
    let scrape = metrics.scrape();
    assert_eq!(
        sample(&scrape, "active_requests", &[("model", "unknown")]),
        1.
    );
    assert!(!scrape.contains("model=\"user-generated-label\""));
    assert_eq!(sample(&scrape, "ttft_seconds_count", &[]), 0.);

    send(&tx, "irst\"}]}\r\n\r\n").await;
    read_until(&mut response, "}]}\r\n\r\n").await;
    let route = ("route", COMPLETIONS);
    let scrape = metrics.scrape();
    assert_eq!(
        sample(&scrape, "ttft_seconds_count", &[route, ("stream", "true")]),
        1.
    );
    assert_eq!(
        sample(&scrape, "ttft_seconds_bucket", &[route, ("le", "120")]),
        1.
    );

    send(
        &tx,
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":17,\"completion_tokens\":4}}\n\ndata: [DONE]\n\n",
    )
    .await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "active_requests", &[]), 0.);
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 1.);
    assert_eq!(
        sample(&scrape, "input_tokens_bucket", &[route, ("le", "16")]),
        0.
    );
    assert_eq!(
        sample(&scrape, "input_tokens_bucket", &[route, ("le", "32")]),
        1.
    );
    assert_eq!(
        sample(&scrape, "output_tokens_bucket", &[route, ("le", "4")]),
        1.
    );

    // Non-streaming retry: one logical active request across retry, no non-stream TTFT.
    let request = post(
        &router,
        COMPLETIONS,
        json!({"model":"test-model","prompt":"hi"}),
    );
    worker
        .call()
        .await
        .respond
        .send(StatusCode::SERVICE_UNAVAILABLE.into_response())
        .unwrap();
    let call = worker.call().await;
    assert_eq!(sample(&metrics.scrape(), "active_requests", &[]), 1.);
    call.respond
        .send(
            Json(json!({"choices":[{"text":"ok"}],"usage":{"prompt_tokens":5,"completion_tokens":1}}))
                .into_response(),
        )
        .unwrap();
    let response = request.await.unwrap();
    assert!(response.status().is_success());
    response.bytes().await.unwrap();
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "active_requests", &[]), 0.);
    assert_eq!(sample(&scrape, "ttft_seconds_count", &[route]), 1.);
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 2.);
    assert_eq!(sample(&scrape, "output_tokens_count", &[route]), 2.);

    // Streaming client disconnect attributes once to `streaming`.
    let request = post(
        &router,
        COMPLETIONS,
        json!({"model":"test-model","prompt":"hi","stream":true}),
    );
    let _tx = stream_reply(worker.call().await);
    drop(request.await.unwrap());
    expect_cancel(metrics, "streaming", 1.).await;
}

async fn chat_and_responses(metrics: &Metrics) {
    let mut worker = Worker::start().await;
    let router = router(config(RoutingMode::Regular {
        worker_urls: vec![worker.server.url.clone()],
    }))
    .await;

    // Chat SSE: metadata does not trigger TTFT; reasoning/content delta does.
    let request = post(
        &router,
        CHAT,
        json!({
            "model":"test-model", "messages":[{"role":"user","content":"hello"}], "stream":true,
            "stream_options":{"include_usage":true},
        }),
    );
    let tx = stream_reply(worker.call().await);
    let mut response = request.await.unwrap().error_for_status().unwrap();
    send(
        &tx,
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    )
    .await;
    read_until(&mut response, "\"assistant\"}}]}\n\n").await;
    let route = ("route", CHAT);
    assert_eq!(
        sample(&metrics.scrape(), "ttft_seconds_count", &[route]),
        0.
    );
    send(
        &tx,
        concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Think\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":17,\"completion_tokens\":2}}\n\n",
            "data: [DONE]\n\n",
        ),
    )
    .await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape();
    assert_eq!(
        sample(&scrape, "ttft_seconds_count", &[route, ("stream", "true")]),
        1.
    );
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 1.);
    assert_eq!(sample(&scrape, "output_tokens_count", &[route]), 1.);

    // Responses SSE happy path.
    let request = post(
        &router,
        RESPONSES,
        json!({"model":"test-model","input":"hello","stream":true}),
    );
    let tx = stream_reply(worker.call().await);
    let mut response = request.await.unwrap().error_for_status().unwrap();
    send(
        &tx,
        "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"message\"}}\n\n",
    )
    .await;
    read_until(&mut response, "\"message\"}}\n\n").await;
    let route = ("route", RESPONSES);
    assert_eq!(
        sample(&metrics.scrape(), "ttft_seconds_count", &[route]),
        0.
    );
    send(
        &tx,
        concat!(
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":8,\"output_tokens\":1}}}\n\n",
            "data: [DONE]\n\n",
        ),
    )
    .await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape();
    assert_eq!(
        sample(&scrape, "ttft_seconds_count", &[route, ("stream", "true")]),
        1.
    );
    assert_eq!(sample(&scrape, "input_tokens_count", &[route]), 1.);
    assert_eq!(
        sample(&scrape, "output_tokens_bucket", &[route, ("le", "1")]),
        1.
    );
}

async fn queue_and_routing_cancellation(metrics: &Metrics) {
    let mut worker = Worker::start().await;
    let mode = RoutingMode::Regular {
        worker_urls: vec![worker.server.url.clone()],
    };
    let (queue, mut pending) = mpsc::channel(1);
    let queued_router = router_with_queue(
        RouterConfig {
            max_concurrent_requests: 0,
            ..config(mode.clone())
        },
        Some(queue),
    )
    .await;

    let request = post(
        &queued_router,
        COMPLETIONS,
        json!({"model":"test-model","prompt":"queued"}),
    );
    let _queued = pending.recv().await.unwrap();
    request.abort();
    let _ = request.await;
    expect_cancel(metrics, "queued", 1.).await;

    // Cache-aware render RPC holds routing open before worker dispatch.
    let routing_router = router(RouterConfig {
        policy: PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 10,
            balance_rel_threshold: 2.,
            eviction_interval_secs: 120,
            max_tree_size: 1000,
        },
        ..config(mode)
    })
    .await;
    let request = post(
        &routing_router,
        COMPLETIONS,
        json!({"model":"test-model","prompt":"routing"}),
    );
    let _render = worker.call().await;
    assert_eq!(
        sample(&metrics.scrape(), "stage_requests", &[("stage", "route")]),
        1.
    );
    request.abort();
    let _ = request.await;
    expect_cancel(metrics, "routing", 2.).await;
}

fn completion_reply() -> Response {
    Json(json!({"choices":[{"text":"ok"}],"usage":{"prompt_tokens":6,"completion_tokens":2}}))
        .into_response()
}

fn prefill_reply(path: &str) -> Response {
    let mut reply = match path {
        COMPLETIONS => json!({"choices":[{"text":"p"}]}),
        CHAT => json!({"choices":[{"message":{"role":"assistant","content":"p"}}]}),
        RESPONSES => json!({}), // KV-only acknowledgement
        "/generate" => json!({"text":"p"}),
        _ => unreachable!(),
    };
    reply["kv_transfer_params"] = json!({
        "transfer_mode":"push","do_remote_prefill":true,
        "remote_engine_id":"mock-P","remote_host":"127.0.0.1","remote_port":1234,"tp_size":1
    });
    Json(reply).into_response()
}

fn pd_mode(prefill: &Worker, decode: &Worker) -> RoutingMode {
    RoutingMode::VllmPrefillDecode {
        prefill_urls: vec![(prefill.server.url.clone(), None)],
        decode_urls: vec![decode.server.url.clone()],
        prefill_policy: None,
        decode_policy: None,
        discovery_address: None,
    }
}

#[tokio::test]
async fn mooncake_counts_only_the_first_failed_leg() {
    run_scenario(async |metrics| {
        let mut prefill = Worker::start().await;
        let mut decode = Worker::start().await;
        let mut cfg = config(pd_mode(&prefill, &decode));
        cfg.kv_connector = KvConnector::Mooncake;
        let RoutingMode::VllmPrefillDecode { prefill_urls, .. } = &mut cfg.mode else {
            unreachable!()
        };
        prefill_urls[0].1 = reqwest::Url::parse(&prefill.server.url).unwrap().port();
        let router = router(cfg).await;
        for (i, fail_prefill) in [true, false].into_iter().enumerate() {
            let request = post(
                &router,
                COMPLETIONS,
                json!({"model":"test-model","prompt":"hi"}),
            );
            let (p, d) = tokio::join!(prefill.call(), decode.call());
            let (first, draining) = if fail_prefill { (p, d) } else { (d, p) };
            first
                .respond
                .send(StatusCode::BAD_REQUEST.into_response())
                .unwrap();
            assert_eq!(request.await.unwrap().status(), StatusCode::BAD_REQUEST);
            draining
                .respond
                .send(StatusCode::INTERNAL_SERVER_ERROR.into_response())
                .unwrap();
            let scrape = metrics
                .wait("peer dispatch to finish", |s| {
                    sample(s, "stage_requests", &[]) == 0.
                })
                .await;
            assert_eq!(
                sample(&scrape, "pd_handoff_total", &[("result", "rejected")]),
                (i + 1) as f64
            );
            assert_eq!(sample(&scrape, "pd_handoff_total", &[]), (i + 1) as f64);
            assert_eq!(sample(&scrape, "requests_cancelled_total", &[]), 0.);
        }

        // A malformed 200 from Prefill fails before the draining Decode returns.
        let request = post(
            &router,
            COMPLETIONS,
            json!({"model":"test-model","prompt":"hi"}),
        );
        let (p, d) = tokio::join!(prefill.call(), decode.call());
        p.respond.send("{".into_response()).unwrap();
        assert_eq!(
            request.await.unwrap().status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        d.respond
            .send(StatusCode::GATEWAY_TIMEOUT.into_response())
            .unwrap();
        let scrape = metrics
            .wait("decode drain", |s| sample(s, "stage_requests", &[]) == 0.)
            .await;
        assert_eq!(
            sample(&scrape, "pd_handoff_total", &[("result", "failed")]),
            1.
        );
        assert_eq!(sample(&scrape, "pd_handoff_total", &[]), 3.);
    })
    .await;
}

#[tokio::test]
async fn decode_stream_timeout_after_headers_counts_once() {
    run_scenario(async |metrics| {
        let mut prefill = Worker::start().await;
        let mut decode = Worker::start().await;
        let mut cfg = config(pd_mode(&prefill, &decode));
        cfg.kv_connector = KvConnector::Nixl;
        cfg.request_timeout_secs = 2;
        let router = router(cfg).await;
        let request = post(
            &router,
            COMPLETIONS,
            json!({"model":"test-model","prompt":"hi","stream":true}),
        );
        prefill
            .call()
            .await
            .respond
            .send(prefill_reply(COMPLETIONS))
            .unwrap();
        let tx = stream_reply(decode.call().await);
        let mut response = request.await.unwrap().error_for_status().unwrap();
        let event = "data: {\"choices\":[{\"index\":0,\"text\":\"ok\"}]}\n\n";
        send(&tx, event).await;
        read_until(&mut response, event).await;
        // Keep Decode open until the router's upstream deadline expires.
        assert!(response.bytes().await.is_err());
        let scrape = metrics.scrape();
        assert_eq!(
            sample(&scrape, "pd_handoff_total", &[("result", "timeout")]),
            1.
        );
        assert_eq!(sample(&scrape, "pd_handoff_total", &[]), 1.);
        assert_eq!(sample(&scrape, "active_requests", &[]), 0.);
        assert_eq!(sample(&scrape, "requests_cancelled_total", &[]), 0.);
    })
    .await;
}

async fn pd(metrics: &Metrics) {
    let mut prefill = Worker::start().await;
    let mut decode = Worker::start().await;
    let mut cfg = config(pd_mode(&prefill, &decode));
    cfg.kv_connector = KvConnector::Nixl;
    let router = router(cfg).await;
    let request_body = || json!({"model":"test-model","prompt":"hi","stream":false});

    // Serial P/D: stalled P raises `prefill_dispatch` while `route` stays flat.
    let request = post(&router, COMPLETIONS, request_body());
    let p = prefill.call().await;
    assert!(p.request.get("kv_transfer_params").is_some());
    let scrape = metrics.scrape();
    assert_eq!(
        sample(&scrape, "stage_requests", &[("stage", "prefill_dispatch")]),
        1.
    );
    assert_eq!(sample(&scrape, "stage_requests", &[("stage", "route")]), 0.);
    assert_eq!(
        sample(&scrape, "stage_requests", &[("stage", "decode_dispatch")]),
        0.
    );
    assert!(decode.calls.try_recv().is_err());
    p.respond.send(prefill_reply(COMPLETIONS)).unwrap();
    let d = decode.call().await;
    assert!(d.request["kv_transfer_params"].is_object());
    d.respond.send(completion_reply()).unwrap();
    request
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "pd_handoff_total", &[("result", "ok")]), 1.);
    assert_eq!(
        sample(
            &scrape,
            "stage_duration_seconds_bucket",
            &[("stage", "prefill_dispatch"), ("le", "240")]
        ),
        1.
    );
    assert_eq!(sample(&scrape, "stage_requests", &[]), 0.);

    // Concurrent NIXL push: P and D stages overlap under one logical request.
    let mut streaming = request_body();
    streaming["stream"] = json!(true);
    let request = post(&router, COMPLETIONS, streaming);
    let (p, d) = tokio::join!(prefill.call(), decode.call());
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "active_requests", &[]), 1.);
    assert_eq!(
        sample(&scrape, "stage_requests", &[("stage", "prefill_dispatch")]),
        1.
    );
    assert_eq!(
        sample(&scrape, "stage_requests", &[("stage", "decode_dispatch")]),
        1.
    );
    assert_eq!(sample(&scrape, "stage_requests", &[("stage", "route")]), 0.);
    p.respond.send(prefill_reply(COMPLETIONS)).unwrap();
    let tx = stream_reply(d);
    let response = request.await.unwrap().error_for_status().unwrap();
    send(
        &tx,
        "data: {\"choices\":[{\"index\":0,\"text\":\"ok\"}]}\n\ndata: [DONE]\n\n",
    )
    .await;
    drop(tx);
    response.bytes().await.unwrap();
    let scrape = metrics.scrape();
    assert_eq!(sample(&scrape, "pd_handoff_total", &[("result", "ok")]), 2.);
    assert_eq!(
        sample(&scrape, "ttft_seconds_count", &[("route", COMPLETIONS)]),
        1.
    );
    assert_eq!(sample(&scrape, "stage_requests", &[]), 0.);

    // Cancellation while both P and D are active attributes to `prefill`.
    let request = post(&router, COMPLETIONS, request_body());
    let (_p, _d) = tokio::join!(prefill.call(), decode.call());
    request.abort();
    let _ = request.await;
    expect_cancel(metrics, "prefill", 1.).await;

    // Cancellation after P completes attributes to `decode`.
    let request = post(&router, COMPLETIONS, request_body());
    let (p, _d) = tokio::join!(prefill.call(), decode.call());
    p.respond.send(prefill_reply(COMPLETIONS)).unwrap();
    metrics
        .wait("decode after prefill", |scrape| {
            sample(scrape, "stage_requests", &[("stage", "prefill_dispatch")]) == 0.
                && sample(scrape, "stage_requests", &[("stage", "decode_dispatch")]) == 1.
        })
        .await;
    request.abort();
    let _ = request.await;
    expect_cancel(metrics, "decode", 2.).await;

    // Unobserved payloads settle on clean, non-empty EOF without token samples.
    for (path, body, reply) in [
        (
            "/generate",
            json!({"text":"hi","sampling_params":{"max_new_tokens":4}}),
            Json(json!({"text":"ok"})).into_response(),
        ),
        (COMPLETIONS, request_body(), "passthrough".into_response()),
    ] {
        let before = metrics.scrape();
        let request = post(&router, path, body);
        let (p, d) = tokio::join!(prefill.call(), decode.call());
        p.respond.send(prefill_reply(path)).unwrap();
        d.respond.send(reply).unwrap();
        let response = request.await.unwrap().error_for_status().unwrap();
        if path == COMPLETIONS {
            assert_eq!(
                response.headers()[CONTENT_TYPE],
                "text/plain; charset=utf-8"
            );
            assert_eq!(response.text().await.unwrap(), "passthrough");
        } else {
            response.bytes().await.unwrap();
        }
        let after = metrics.scrape();
        let ok = [("result", "ok")];
        assert_eq!(
            sample(&after, "pd_handoff_total", &ok),
            sample(&before, "pd_handoff_total", &ok) + 1.
        );
        for key in ["input_tokens_count", "output_tokens_count"] {
            assert_eq!(sample(&after, key, &[]), sample(&before, key, &[]));
        }
        assert_eq!(sample(&after, "active_requests", &[]), 0.);
    }

    // Handoff error outcomes do not count as cancellations.
    for (status, result) in [
        (StatusCode::BAD_REQUEST, "rejected"),
        (StatusCode::GATEWAY_TIMEOUT, "timeout"),
        (StatusCode::INTERNAL_SERVER_ERROR, "failed"),
    ] {
        let request = post(&router, COMPLETIONS, request_body());
        let (p, d) = tokio::join!(prefill.call(), decode.call());
        p.respond.send(prefill_reply(COMPLETIONS)).unwrap();
        d.respond.send(status.into_response()).unwrap();
        request.await.unwrap().bytes().await.unwrap();
        let scrape = metrics.scrape();
        assert_eq!(
            sample(&scrape, "pd_handoff_total", &[("result", result)]),
            1.
        );
        assert_eq!(sample(&scrape, "requests_cancelled_total", &[]), 2.);
        assert_eq!(sample(&scrape, "active_requests", &[]), 0.);
    }

    // A Responses prefill may return only KV metadata. Decode still needs a terminal status.
    let responses = json!({"model":"test-model","input":"hi","stream":false});
    let chat =
        json!({"model":"test-model","messages":[{"role":"user","content":"hi"}],"stream":false});
    let usage = json!({"prompt_tokens":6,"completion_tokens":2});
    let tokens = json!({"input_tokens":6,"output_tokens":2});
    for (path, body, reply, success) in [
        (
            RESPONSES,
            responses.clone(),
            json!({"status":"completed","usage":tokens}),
            true,
        ),
        (RESPONSES, responses, json!({"usage":tokens}), false),
        (
            COMPLETIONS,
            request_body(),
            json!({"choices":[],"usage":usage}),
            false,
        ),
        (CHAT, chat, json!({"usage":usage}), false),
    ] {
        let before = metrics.scrape();
        let request = post(&router, path, body);
        let (p, d) = tokio::join!(prefill.call(), decode.call());
        p.respond.send(prefill_reply(path)).unwrap();
        d.respond.send(Json(reply.clone()).into_response()).unwrap();
        let response = request.await.unwrap().error_for_status().unwrap();
        assert_eq!(response.json::<Value>().await.unwrap(), reply);
        let after = metrics.scrape();
        for (result, counted) in [("ok", success), ("failed", !success)] {
            let labels = [("result", result)];
            assert_eq!(
                sample(&after, "pd_handoff_total", &labels),
                sample(&before, "pd_handoff_total", &labels) + f64::from(counted),
                "{path} {reply} {result}"
            );
        }
        for key in ["input_tokens_count", "output_tokens_count"] {
            assert_eq!(
                sample(&after, key, &[]),
                sample(&before, key, &[]) + f64::from(success)
            );
        }
    }
}

async fn program_queue_pauses_route_stage(metrics: &Metrics) {
    let mut prefill = Worker::start().await;
    let mut decode = Worker::start().await;
    let mut cfg = config(pd_mode(&prefill, &decode));
    cfg.program_scheduling = Some(
        serde_json::from_value(json!({
            "token_capacity_per_dp_rank": 64,
            "max_active_programs_per_target": 1,
            "enable_batch_gain_admission": false,
            "decode_buffer_tokens": 8,
            "metrics_interval_seconds": 0.05,
            "queue_timeout_seconds": 20,
            "force_resume_timeout_seconds": 15,
            "pd": {"explicit_ttl": true, "max_prefill_requests_per_target": 1}
        }))
        .unwrap(),
    );
    let router = router(cfg).await;
    let body = |program_id| {
        json!({
            "model": "test-model",
            "prompt": (1..=44).collect::<Vec<u32>>(),
            "max_tokens": 8,
            "vllm_xargs": {"agentic_context": {"program_id": program_id, "expected_resume": false}}
        })
    };

    let first = post(&router, COMPLETIONS, body("holding-capacity"));
    prefill
        .call()
        .await
        .respond
        .send(prefill_reply(COMPLETIONS))
        .unwrap();
    let first_decode = decode.call().await;

    let second = post(&router, COMPLETIONS, body("queued-program"));
    metrics
        .wait("second program to queue", |s| {
            sample(s, "active_requests", &[]) == 2.
                && sample(s, "stage_requests", &[("stage", "route")]) == 0.
        })
        .await;
    assert!(prefill.calls.try_recv().is_err());
    second.abort();
    let _ = second.await;
    metrics
        .wait("queued program cancellation", |s| {
            sample(s, "active_requests", &[]) == 1.
                && sample(s, "requests_cancelled_total", &[("stage", "queued")]) == 1.
        })
        .await;

    first_decode.respond.send(completion_reply()).unwrap();
    first
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(sample(&metrics.scrape(), "active_requests", &[]), 0.);
}

async fn igw_http_with_unrelated_grpc_worker(metrics: &Metrics) {
    use vllm_router_rs::routers::router_manager::{RouterId, RouterManager};

    let mut http = Worker::start().await;
    let cfg = RouterConfig {
        enable_igw: true,
        ..config(RoutingMode::Regular {
            worker_urls: vec![],
        })
    };
    let client = reqwest::Client::new();
    let context = Arc::new(
        AppContext::new(
            cfg.clone(),
            client.clone(),
            cfg.max_concurrent_requests,
            Some(1),
            vec![],
        )
        .unwrap(),
    );
    let manager = Arc::new(RouterManager::new(
        cfg,
        client.clone(),
        context.worker_registry.clone(),
        context.policy_registry.clone(),
    ));
    manager.register_router(
        RouterId::new("http-regular".into()),
        Arc::from(
            RouterFactory::create_regular_router(&[], &context)
                .await
                .unwrap(),
        ),
    );
    let app = Server::start(build_app(
        Arc::new(AppState {
            router: manager.clone(),
            context: context.clone(),
            concurrency_queue_tx: None,
            router_manager: Some(manager),
        }),
        1024 * 1024,
        vec![],
        vec![],
        false,
    ))
    .await;
    for (url, model) in [
        (http.server.url.clone(), "test-model"),
        ("grpc://127.0.0.1:1".into(), "other-model"),
    ] {
        client
            .post(format!("{}/workers", app.url))
            .json(&json!({"url":url,"model_id":model,"worker_type":"regular"}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
    }

    let pending = post(
        &app,
        RESPONSES,
        json!({"model":"test-model","input":"hello"}),
    );
    let call = http.call().await;
    assert_eq!(
        sample(
            &metrics.scrape(),
            "active_requests",
            &[("model", "test-model")]
        ),
        1.
    );
    call.respond
        .send(
            Json(json!({"object":"response","status":"completed","usage":{"input_tokens":4,"output_tokens":2}}))
                .into_response(),
        )
        .unwrap();
    pending
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let after = metrics.scrape();
    assert_eq!(
        sample(&after, "input_tokens_count", &[("route", RESPONSES)]),
        1.
    );
    assert_eq!(sample(&after, "active_requests", &[]), 0.);

    // A request dispatched to the gRPC worker in the same mixed IGW pool must
    // disable metrics without leaking gauges or recording a `route` duration.
    let route_before = sample(
        &after,
        "stage_duration_seconds_count",
        &[("stage", "route")],
    );
    let preprocess_before = sample(
        &after,
        "stage_duration_seconds_count",
        &[("stage", "preprocess")],
    );
    assert_eq!(preprocess_before, 1.);
    let grpc_reply = post(
        &app,
        RESPONSES,
        json!({"model":"other-model","input":"hello"}),
    )
    .await
    .unwrap();
    let _ = grpc_reply.bytes().await;
    let after_grpc = metrics.scrape();
    assert_eq!(sample(&after_grpc, "active_requests", &[]), 0.);
    assert_eq!(
        sample(
            &after_grpc,
            "stage_duration_seconds_count",
            &[("stage", "preprocess")]
        ),
        preprocess_before
    );
    assert_eq!(sample(&after_grpc, "stage_requests", &[]), 0.);
    assert_eq!(
        sample(
            &after_grpc,
            "stage_duration_seconds_count",
            &[("stage", "route")]
        ),
        route_before
    );
}

#[tokio::test]
async fn completion_stream_retry_and_disconnect() {
    run_scenario(ordinary).await;
}

#[tokio::test]
async fn chat_and_responses_ttft_and_usage() {
    run_scenario(chat_and_responses).await;
}

#[tokio::test]
async fn cancellation_before_dispatch() {
    run_scenario(queue_and_routing_cancellation).await;
}

#[tokio::test]
async fn pd_stages_and_handoff_outcomes() {
    run_scenario(pd).await;
}

#[tokio::test]
async fn program_admission_excludes_queue_time_from_routing() {
    run_scenario(program_queue_pauses_route_stage).await;
}

#[tokio::test]
async fn mixed_igw_pool_measures_only_http() {
    run_scenario(igw_http_with_unrelated_grpc_worker).await;
}
