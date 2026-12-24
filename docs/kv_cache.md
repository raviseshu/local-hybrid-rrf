# KV Cache

During autoregressive inference the KV cache stores keys and values for every previous token. With long context the KV cache memory grows linearly, so GPU memory usage spikes and prefill latency increases. Paged attention and KV cache eviction reduce memory pressure.
