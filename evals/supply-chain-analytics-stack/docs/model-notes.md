# Model notes (operational)

**known_issue:** Gateway bug on the azure/anthropic/* route: any request with a system message after a user message (minimal repro: system, user, system, user) is rejected with 400 "cache_control.ttl: a ttl='1h' cache_control block must not come after a ttl='5m' block". The gateway injects these cache markers; the client sends none. Auto-Ontology text-to-SQL uses that message shape, so Auto-Ontology uses the Bedrock route of the same model. The Bedrock route accepts the shape; merging system messages first also avoids it. Opus 5.5 on either route sometimes stops with content_filter in single-shot Gym rows.

**auto_ontology_note:** Auto-Ontology (structured data only; uses embeddings, no reranker or parser): keep llama-nemotron-embed-vl-1b-v2. Correctly called, the 3.5 embed had lower table recall on WWI (recall@10 0.825 vs 0.915; all gold tables in top 10 0.634 vs 0.805). Auto-Ontology also does not yet send the 3.5 prefixes. See evidence/retrieval-models/results.json.

**judge:** evaluate.py --model is chosen per run. With one chat model, the judge is the actor's model; prefer a different model when independence matters, and record it.

**Auto-Ontology chat route:** use `aws/anthropic/bedrock-claude-opus-5-5`; the `azure/anthropic/*` route rejects Auto-Ontology's message shape (see known_issue).
