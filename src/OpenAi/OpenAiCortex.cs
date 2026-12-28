using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Cortex.OpenAi;

/// <summary>
/// <see cref="ICortex"/> on OpenAI's Chat Completions API with function calling. Any endpoint that speaks the same API works
/// (set <see cref="CortexOptions.OpenAiEndpoint"/>), for example Azure OpenAI's v1 endpoint or a self-hosted model server.
/// Tool results go back as <c>tool</c> messages; the model's reasoning isn't returned by this API.
/// </summary>
internal sealed class OpenAiCortex(HttpClient http, string model, CortexOptions options) : ICortex
{
    public string Model => model;

    public async Task<CortexResponse> CompleteAsync(CortexRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var body = BuildRequest(model, request, request.MaxTokens ?? options.MaxTokens);
        return ParseResponse(await ProviderCalls.AnswerAsync(http, "chat/completions", body, "OpenAI", cancellationToken).ConfigureAwait(false), model);
    }

    public async Task<CortexResponse> StreamAsync(CortexRequest request, Func<string, CancellationToken, ValueTask> onText, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(onText);
        var body = BuildRequest(model, request, request.MaxTokens ?? options.MaxTokens);
        body["stream"] = true;
        body["stream_options"] = new JsonObject { ["include_usage"] = true };
        var answer = new StreamedAnswer();
        await ProviderCalls.StreamAsync(http, "chat/completions", body, "OpenAI", options.Timeout, async chunk =>
        {
            if (answer.Add(chunk) is { Length: > 0 } text)
            {
                await onText(text, cancellationToken).ConfigureAwait(false);
            }
        }, cancellationToken).ConfigureAwait(false);
        return ParseResponse(answer.Whole(), model);
    }

    /// <summary>Puts the pieces of a streamed answer together into the answer the API gives without streaming.</summary>
    internal sealed class StreamedAnswer
    {
        private readonly StringBuilder _content = new();
        private readonly StringBuilder _refusal = new();
        private readonly SortedDictionary<int, (string? Id, StringBuilder Name, StringBuilder Arguments)> _calls = [];
        private string? _finish;
        private JsonNode? _usage;
        private string? _model;

        /// <summary>Takes a piece and returns the text it added, if any.</summary>
        public string? Add(JsonNode chunk)
        {
            _model ??= (string?)chunk["model"];
            _usage = chunk["usage"]?.DeepClone() ?? _usage;
            var choice = chunk["choices"]?.AsArray().FirstOrDefault();
            _finish = (string?)choice?["finish_reason"] ?? _finish;
            var delta = choice?["delta"];
            foreach (var call in delta?["tool_calls"]?.AsArray() ?? [])
            {
                var index = (int?)call?["index"] ?? _calls.Count;
                var held = _calls.TryGetValue(index, out var found) ? found : (null, new StringBuilder(), new StringBuilder());
                held.Name.Append((string?)call?["function"]?["name"]);
                held.Arguments.Append((string?)call?["function"]?["arguments"]);
                _calls[index] = (held.Id ?? (string?)call?["id"], held.Name, held.Arguments);
            }

            _refusal.Append((string?)delta?["refusal"]);
            var text = (string?)delta?["content"];
            _content.Append(text);
            return text;
        }

        public JsonNode Whole()
        {
            if (_finish is null)
            {
                throw new CortexUnavailableException("OpenAI stopped before the answer was complete.");
            }

            var message = new JsonObject { ["content"] = _content.ToString() };
            if (_refusal.Length > 0)
            {
                message["refusal"] = _refusal.ToString();
            }

            if (_calls.Count > 0)
            {
                message["tool_calls"] = new JsonArray([.. _calls.Values.Select(c => (JsonNode)new JsonObject
                {
                    ["id"] = c.Id,
                    ["function"] = new JsonObject { ["name"] = c.Name.ToString(), ["arguments"] = c.Arguments.ToString() },
                })]);
            }

            return new JsonObject
            {
                ["model"] = _model,
                ["choices"] = new JsonArray(new JsonObject { ["finish_reason"] = _finish, ["message"] = message }),
                ["usage"] = _usage,
            };
        }
    }

    internal static JsonObject BuildRequest(string model, CortexRequest request, int maxTokens)
    {
        var messages = new JsonArray();
        if (request.System.Length > 0)
        {
            messages.Add(new JsonObject { ["role"] = "system", ["content"] = request.System });
        }

        foreach (var message in request.Messages)
        {
            var text = string.Join("\n\n", message.Parts.OfType<CortexText>().Select(t => t.Text));
            if (message.Role == CortexRole.Assistant)
            {
                var item = new JsonObject { ["role"] = "assistant", ["content"] = text.Length > 0 ? text : null };
                var calls = message.Parts.OfType<CortexToolCall>().ToList();
                if (calls.Count > 0)
                {
                    item["tool_calls"] = new JsonArray([.. calls.Select(call => (JsonNode)new JsonObject
                    {
                        ["id"] = call.Id,
                        ["type"] = "function",
                        ["function"] = new JsonObject { ["name"] = call.Name, ["arguments"] = call.Input.GetRawText() },
                    })]);
                }

                messages.Add(item);
                continue;
            }

            // Tool results answer the previous assistant turn's calls, so they come before the person's new text.
            foreach (var result in message.Parts.OfType<CortexToolResult>())
            {
                messages.Add(new JsonObject
                {
                    ["role"] = "tool",
                    ["tool_call_id"] = result.ToolCallId,
                    ["content"] = result.IsError ? $"Error: {result.Content}" : result.Content,
                });
            }

            if (message.Parts.OfType<CortexImage>().Any())
            {
                messages.Add(new JsonObject { ["role"] = "user", ["content"] = new JsonArray([.. message.Parts.Select(Seen).OfType<JsonNode>()]) });
            }
            else if (text.Length > 0)
            {
                messages.Add(new JsonObject { ["role"] = "user", ["content"] = text });
            }
        }

        var body = new JsonObject { ["model"] = model, ["messages"] = messages, ["max_completion_tokens"] = maxTokens };
        if (request.Tools.Count > 0)
        {
            body["tools"] = new JsonArray([.. request.Tools.Select(tool => (JsonNode)new JsonObject
            {
                ["type"] = "function",
                ["function"] = new JsonObject
                {
                    ["name"] = tool.Name,
                    ["description"] = tool.Description,
                    ["parameters"] = tool.InputSchema.DeepClone(),
                },
            })]);
        }

        return body;
    }

    /// <summary>A part of a message with pictures; text and pictures keep their order.</summary>
    private static JsonNode? Seen(CortexPart part) => part switch
    {
        CortexText { Text.Length: > 0 } text => new JsonObject { ["type"] = "text", ["text"] = text.Text },
        CortexImage image => new JsonObject { ["type"] = "image_url", ["image_url"] = new JsonObject { ["url"] = $"data:{image.MediaType};base64,{image.Base64}" } },
        _ => null,
    };

    internal static CortexResponse ParseResponse(JsonNode answer, string model)
    {
        var choice = answer["choices"]?.AsArray().FirstOrDefault();
        var message = choice?["message"];
        var parts = new List<CortexPart>();
        if (message?["content"] is JsonValue content && content.TryGetValue<string>(out var text) && text.Length > 0)
        {
            parts.Add(new CortexText(text));
        }

        foreach (var call in message?["tool_calls"]?.AsArray() ?? [])
        {
            var function = call?["function"];
            if (function?["name"]?.GetValue<string>() is not { Length: > 0 } name)
            {
                continue;
            }

            var raw = function["arguments"]?.GetValue<string>();
            var input = string.IsNullOrWhiteSpace(raw)
                ? JsonSerializer.SerializeToElement(new JsonObject())
                : JsonDocument.Parse(raw).RootElement.Clone();
            parts.Add(new CortexToolCall(call?["id"]?.GetValue<string>() ?? $"call_{parts.Count}", name, input));
        }

        var refused = message?["refusal"] is JsonValue refusal && refusal.TryGetValue<string>(out var reason) && reason.Length > 0;
        if (refused && parts.Count == 0)
        {
            parts.Add(new CortexText(message!["refusal"]!.GetValue<string>()));
        }

        var stop = refused
            ? CortexStopReason.Refusal
            : choice?["finish_reason"]?.GetValue<string>() switch
            {
                "tool_calls" or "function_call" => CortexStopReason.ToolUse,
                "length" => CortexStopReason.MaxTokens,
                "content_filter" => CortexStopReason.Refusal,
                "stop" or null => parts.OfType<CortexToolCall>().Any() ? CortexStopReason.ToolUse : CortexStopReason.EndTurn,
                _ => CortexStopReason.Other,
            };
        var usage = answer["usage"];
        return new CortexResponse(
            parts,
            stop,
            new CortexUsage(usage?["prompt_tokens"]?.GetValue<long>() ?? 0, usage?["completion_tokens"]?.GetValue<long>() ?? 0),
            answer["model"]?.GetValue<string>() ?? model);
    }
}
