# Cortex

Provider-agnostic LLM chat with tool use. One model (`CortexRequest`, `CortexMessage`, `CortexTool`,
`CortexToolCall`, `CortexToolResult`, `CortexReasoning`) and one call, `ICortex.CompleteAsync`: a single turn. The caller runs
the tools and loops.

```csharp
services.AddCortex(configuration);   // section "Cortex"
```

| Setting | Default | |
|---|---|---|
| `Provider` | `anthropic` | `anthropic` (Claude API), `bedrock` (Claude in Amazon Bedrock, AWS credential chain), `openai` (OpenAI or any endpoint with its Chat Completions API), `gemini` (Google Gemini API), `ollama` (local) |
| `Model` | `claude-opus-5-5` / `anthropic.claude-opus-5-5` / `gpt-5` / `gemini-2.5-pro` / `qwen3:8b` | Set it: model names change faster than this default |
| `Region` | `eu-central-1` | Bedrock |
| `ApiKey` | `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `GEMINI_API_KEY` | From the host's secrets |
| `OpenAiEndpoint` | `https://api.openai.com/v1/` | Any Chat Completions endpoint (Azure OpenAI v1, vLLM, ...) |
| `GeminiEndpoint` | `https://generativelanguage.googleapis.com/v1beta/` | |
| `Effort` | model default | `low`, `medium`, `high`, `max` |
| `MaxTokens` | 16000 | per answer, unless the request says |
| `OllamaEndpoint` | `http://localhost:11434` | |

`ICortex.StreamAsync` is the same turn with its text handed over while the model writes it (all providers); the response it
returns is complete. `ICortexFactory.Create(options)` builds a model at run time, for example with a customer's own key: keep and
reuse the result. `CortexUnavailableException.KeyRefused` tells a refused key from an outage, and `CortexRequestException` means
the request itself was refused (usually an unknown model).

OpenAI and Gemini are called over plain HTTP (no SDK): OpenAI's Chat Completions with function calling, and Gemini's
`generateContent` with function declarations as full JSON Schema (`parametersJsonSchema`). Gemini's thought signatures come
back as `CortexReasoning` just before the part they belong to and are returned on that part. `Effort` applies to Claude only.

Reasoning parts must be sent back unchanged in the same conversation; they are not the answer. A `Refusal` stop reason means
the model declined; show the person a plain message. `CortexUnavailableException` means the provider could not answer.
