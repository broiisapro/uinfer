# Epic 06 — Serving many requests at once

## Goal

Answer chat requests over HTTP, and decode several of them in one pass. Decoding is limited by how fast the
weights can be read, and one pass over the weights can serve several sequences. Every request must still get the
answer it would get alone.

| PR | Delivered |
|---|---|
| #150 | Paged KV cache and `forward_batch`: one pass for a token of several sequences |
| #157 | Scheduler, `uinfer serve` and `uinfer-loadgen` |

## How to use it

```
./build/release/bin/uinfer serve --model models/Qwen2.5-0.5B-Instruct --quant int8
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is the capital of Canada?"}], "temperature": 0}'
```

The endpoints are `POST /v1/chat/completions`, whole or with `"stream": true`, and `GET /v1/models`. They follow the
OpenAI API. An option that would change the answer but is not supported, such as `"n": 2`, is an error that names
it. `--max-batch` (8) sets how many sequences are decoded together, `--max-seq` (2048) the longest prompt and answer
together.

## How it works

### Paged cache (#150)

`PagedKVPool` cuts the memory for keys and values into blocks of 16 positions. A sequence holds a `BlockTable`, the
list of its blocks. Finished sequences give their blocks back, and an unused block takes no memory.

### Scheduler (#157)

Requests join and leave the batch between steps. Each `Scheduler::step()` first decodes one token for every
sequence in the batch and delivers it. Then waiting requests take the free places in the order they came, and
their prompts run one after the other.

`submit()` reserves the blocks a request needs in the worst case, so an accepted request always finishes. When they
are not free, it refuses, and the server answers 503. When a step fails, no token is lost or repeated, and the next
`step()` goes on from there.

### Server (#157)

One thread owns the model and the scheduler. Each connection has its own thread, which hands over the request and
reads the answer. A slow reader therefore holds nobody up, and a client that leaves frees its blocks.

There is no authentication, so the server listens on this machine only unless `--host` says otherwise. It then also
refuses requests whose `Host` header names another machine, and it always refuses content types other than JSON.
Both keep web pages from using it through a browser. A request must arrive within 30 seconds and may have 1 MiB.

## Decisions

- **Reserve the worst case** instead of stopping a running request when memory runs out. Fewer requests fit, but
  none fails halfway.
- **Running requests come before new prompts,** because a prompt can take much longer than one token.
- **One request per connection.** An idle connection would keep a thread.

## How it is checked

- `Scheduler.PoolFullyFreed`: 32 requests of random length give the output they give alone, and every block is free
  afterwards.
- `Scheduler.SurvivesEveryFailedAllocation`: each allocation fails once, in turn, and all tokens are still right.
- `ChatServer.*` covers leaving clients, slow clients, a full pool and what a web page could send.
- A nightly fuzz job sends damaged requests to the server (#168). The first ten-minute run on GitHub sent 44,178 without
  a finding.
- `python/tests/test_serve.py` uses the official OpenAI client.

## Results

**No speed is claimed yet.** `uinfer-loadgen --check-gates` requires 8 requests at once to give at least 3 times the
throughput of one (`BATCH8_OVER_BATCH1_MIN`), and the same text at every level. It has not run on an idle machine.

## Known limits

- The bits are the same as alone only on `ref`. Other backends may differ where two logits are almost equal.
- Prompts are not batched: a long one delays the next token of all others.
- The Metal backend can't be used, because it runs one sequence at a time.
- There is no encryption and no authentication.
