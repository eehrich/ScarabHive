# LLM Usage Tracking

Every client reports what a call used, in one shape, and everything that counts tokens or money reads that shape.
Between the calls, the prompt size is estimated from the text.

## The shape of `usage`

`chat_tools` returns it under `usage`, `chat_tools_streaming` in its last chunk (`{"type": "final", ...}`), and the
`post_llm_response` hook gets the same dict:

```python
{
    "prompt_tokens": 1200,       # the whole input, cache reads and writes included
    "completion_tokens": 300,    # the whole output, thinking included
    "total_tokens": 1500,
    "prompt_tokens_details": {                 # where the provider says so
        "cached_tokens": 900,                  # read from the prompt cache
        "cache_creation_tokens": 200,          # written to it (Anthropic)
        "cache_creation_1h_tokens": 200,       # the part of the writes that was made for 1 h
    },
    "completion_tokens_details": {"reasoning_tokens": 120},
    "cost": 0.0123,              # USD, only from a provider that bills it with the answer
}
```

A client leaves `usage` out when the provider sent none. A reader treats that as "unknown", never as zero.

| Route | Where the numbers come from | What is mapped |
|---|---|---|
| OpenAI SDK | `response.usage`; when streaming, the last chunk (`stream_options: {"include_usage": true}`) | field names are the same |
| `openai_httpx` | `usage` of the body, or of the last SSE chunk that has one | passed through whole, so OpenRouter's `cost` stays |
| `openai_responses` | `usage` of the completed response | `input_tokens` / `output_tokens` and their details |
| Anthropic | `usage` of the message; when streaming, `message_delta` and the final message | `input_tokens` excludes the cache: reads and writes are added to `prompt_tokens` |
| Gemini | `usageMetadata` | `thoughtsTokenCount` is counted apart there and added to `completion_tokens` |
| Ollama | `prompt_eval_count` and `eval_count` of the line with `done: true` | the cost is 0, not unknown |

## Who reads it

- `agent_system.llm.pricing.normalize_usage(usage)` maps any of these dicts to `CallUsage`. Read the numbers through it
  rather than by key: it also knows the providers' own field names.
- `agent_system.llm.pricing.resolve_call_cost(usage, model)` returns `(cost, is_estimate)`. A cost billed by the provider
  wins, 0.0 included; otherwise `config/llm_pricing.yaml` gives an estimate, and `(None, False)` means that the model has
  no entry there.
- The plugin `context_usage_tracker` stores every call in its `usage.db` in the data directory and shows the totals per
  session (sub-agents included), per agent and per model.

## No usage in a streamed answer

- An OpenAI-compatible server that does not know `stream_options`: the final chunk carries no `usage`.
- A stream that ended early (cancelled, cut off): the numbers come only with the last line or chunk of most providers.

## The token estimate

`agent_system.llm.token_utils` estimates the size of a prompt where no provider count exists yet: before the first call,
and for the messages that came since the last one. It counts characters, not tokens, so that it needs no tokenizer per
model. Whoever needs a safe number takes the larger one of the provider's count and the estimate.

| Constant | Value | Why |
|---|---|---|
| `CHARS_PER_TOKEN` | 3.3 | fitted against the real `prompt_tokens` of 2,770 requests (DeepSeek v4, Gemini Flash, GPT-5.6), most of them German prose |
| `JSON_CHARS_PER_TOKEN` | 2.85 | tool arguments and tool schemas are a little denser |
| `TOKENS_PER_IMAGE` | 1120 | Gemini 3 bills an image at a flat rate; an added image raised `prompt_tokens` by 1060 to 1172 |
| `TOKENS_PER_AUDIO_SECOND` | 41 | Gemini documents 32 per second; with a margin |
| `TOKENS_PER_VIDEO_SECOND` | 263 | as documented by Gemini |

How far off it is:

- The median error per model was 2 to 5 % on requests that were not part of the fit, and 9 % for GPT, which comes out too
  high.
- Plain English, code and indented JSON come out 25 to 35 % too high on OpenAI-style tokenizers. Budgets built on the
  estimate therefore trim a little early rather than overflow.
- Claude splits text into about 1.5 times as many tokens, and bills large images at up to about 4,800 tokens. There the
  provider's count corrects the estimate after the first call.
- Words are the wrong unit: rates of 1.3 to 1.8 tokens per word came out 1.36 to 1.47 times too low, because German prose
  splits into more tokens per word than English. The kind of text (prose, code, structured text) hardly changes the rate
  per character.
- A tool result is counted once, like any message. Counted twice, tool-heavy requests came out at 0.82 real tokens per
  estimated one, while text came out at 1.36.

Audio and video are counted by their duration, which `ffprobe` reads from the header. Only an audio file whose header
names none (a browser recording), or a machine without `ffprobe`, has the file decoded. Without a duration the file size
decides (16 KB per second of audio, 100 KB per second of video).
