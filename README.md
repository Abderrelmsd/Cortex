# Cortex

Provider-agnostic LLM chat with tool use. One model (`CortexRequest`, `CortexMessage`, `CortexTool`,
`CortexToolCall`, `CortexToolResult`, `CortexReasoning`) and one call, `ICortex.CompleteAsync`: a single turn. The caller runs
the tools and loops.

```csharp
services.AddCortex(configuration);   // section "Cortex"
```

| Setting | Default | |
|---|---|---|
| `Provider` | `bedrock` | `bedrock` (Claude in Amazon Bedrock, AWS credential chain), `anthropic` (Claude API), `ollama` (local) |
| `Model` | `anthropic.claude-opus-5-5` / `claude-opus-5-5` / `qwen3:8b` | |
| `Region` | `eu-central-1` | Bedrock |
| `ApiKey` | `ANTHROPIC_API_KEY` | Claude API |
| `Effort` | model default | `low`, `medium`, `high`, `max` |
| `MaxTokens` | 16000 | per answer, unless the request says |
| `OllamaEndpoint` | `http://localhost:11434` | |

Reasoning parts must be sent back unchanged in the same conversation; they are not the answer. A `Refusal` stop reason means
the model declined; show the person a plain message. `CortexUnavailableException` means the provider could not answer.
