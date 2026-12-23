# HTTP Request Metrics

vLLM Router exports Prometheus metrics for `/v1/chat/completions`, `/v1/completions`,
`/v1/responses`, `/generate`, and `/inference/v1/generate` on regular HTTP and
vLLM P/D routers. These metrics exclude gRPC, EPD, the OpenAI provider proxy,
and custom transparent routes. The active request gauge follows the current
worker pool. If the pool is gRPC-only when a request enters the queue, the
request stays uncounted unless dispatch selects an HTTP worker. In that case,
counting starts at selection with the worker's model label. The same rule
applies when a retry selects a different transport.

Scrape `http://127.0.0.1:29000/metrics` by default. See [Metrics](../README.md#metrics)
to configure the Prometheus host and port.

## Metrics

| Metric | Type | Labels | Description |
| --- | --- | --- | --- |
| `vllm_router_active_requests` | Gauge | `model` | Requests currently in flight. |
| `vllm_router_requests_cancelled_total` | Counter | `stage` | Client disconnects, counted once per request. |
| `vllm_router_ttft_seconds` | Histogram | `route`, `stream` | Time to first streamed output, including queueing and routing. |
| `vllm_router_input_tokens` | Histogram | `route` | Input tokens reported by the engine. |
| `vllm_router_output_tokens` | Histogram | `route` | Output tokens reported by the engine. |
| `vllm_router_stage_requests` | Gauge | `stage` | Requests currently in each stage. |
| `vllm_router_stage_duration_seconds` | Histogram | `stage` | Time spent in each stage. |
| `vllm_router_pd_handoff_total` | Counter | `result` | P/D handoff outcomes (`ok`, `rejected`, `timeout`, `failed`). |
| `vllm_router_warm_remote_total` | Counter | `result` | Remote KV cache outcomes (`hit`, `miss`, `invalidated`). |

## Labels

- `model` is `unresolved` while counting queued requests. After selection, it uses the worker's model ID
  or `unknown` if unavailable. P/D uses the selected decode worker's model ID
  even during prefill.
- `route` is the OpenAI request path. TTFT always has `stream="true"`.
- For cancellations, `stage` is `queued`, `routing`, `prefill`, `decode`, or `streaming`.
- For stage gauges and durations, `stage` is `preprocess`, `route`, `prefill_dispatch`, or `decode_dispatch`.

## Good to know

- All five routes report request, cancellation and stage metrics. Upstream errors and timeouts do not count as client cancellations.
- Only the three OpenAI routes report TTFT and token usage. TTFT excludes requests with `echo=true`. Token metrics require a successful response with usage.
- Prefill and decode dispatch can overlap. Decode dispatch ends when response headers arrive. Use engine metrics for KV transfer and GPU timing.
- Prefill bypass records only decode dispatch. A retry through both workers records its own dispatches and handoff.
- `warm_remote_total` applies to P/D deployments with remote KV cache reuse.
