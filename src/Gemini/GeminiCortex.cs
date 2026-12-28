using System.Text.Json;
using System.Text.Json.Nodes;

namespace Cortex.Gemini;

/// <summary>
/// <see cref="ICortex"/> on Google's Gemini API (<c>models/{model}:generateContent</c>) with function calling. Gemini's thought
/// signatures come back as <see cref="CortexReasoning"/> just before the part they belong to and are returned on that part,
/// unchanged, as the API requires between tool calls. Function results are matched to their call by id, then by name.
/// </summary>
internal sealed class GeminiCortex(HttpClient http, string model, CortexOptions options) : ICortex
{
    internal const string ProviderName = "gemini";

    public string Model => model;

    public async Task<CortexResponse> CompleteAsync(CortexRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var body = BuildRequest(request, request.MaxTokens ?? options.MaxTokens);
        return ParseResponse(await ProviderCalls.AnswerAsync(http, Path("generateContent"), body, "Gemini", cancellationToken).ConfigureAwait(false), model);
    }

    public async Task<CortexResponse> StreamAsync(CortexRequest request, Func<string, CancellationToken, ValueTask> onText, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(onText);
        var body = BuildRequest(request, request.MaxTokens ?? options.MaxTokens);
        var chunks = new List<JsonNode>();
        await ProviderCalls.StreamAsync(http, Path("streamGenerateContent") + "?alt=sse", body, "Gemini", options.Timeout, async chunk =>
        {
            chunks.Add(chunk);
            foreach (var text in Parts(chunk).Where(p => (bool?)p["thought"] != true).Select(p => (string?)p["text"]).Where(t => !string.IsNullOrEmpty(t)))
            {
                await onText(text!, cancellationToken).ConfigureAwait(false);
            }
        }, cancellationToken).ConfigureAwait(false);
        return ParseResponse(Whole(chunks), model);
    }

    /// <summary>Puts the pieces of a streamed answer together: neighbouring pieces of text become one.</summary>
    internal static JsonNode Whole(IReadOnlyList<JsonNode> chunks)
    {
        if (chunks.Count == 0)
        {
            throw new CortexUnavailableException("Gemini sent an empty answer.");
        }

        var parts = new JsonArray();
        foreach (var part in chunks.SelectMany(Parts))
        {
            if (parts.LastOrDefault() is JsonObject last && Plain(last) && Plain(part))
            {
                last["text"] = (string?)last["text"] + (string?)part["text"];
            }
            else
            {
                parts.Add(part.DeepClone());
            }
        }

        var whole = (JsonObject)chunks[^1].DeepClone();
        if (whole["candidates"]?.AsArray().FirstOrDefault() is JsonObject candidate)
        {
            candidate["content"] = new JsonObject { ["role"] = "model", ["parts"] = parts };
        }

        return whole;

        static bool Plain(JsonObject part) => part.Count == 1 && part.ContainsKey("text");
    }

    private static IEnumerable<JsonObject> Parts(JsonNode chunk) =>
        (chunk["candidates"]?.AsArray().FirstOrDefault()?["content"]?["parts"]?.AsArray() ?? []).OfType<JsonObject>();

    private string Path(string method) => $"models/{Uri.EscapeDataString(model)}:{method}";

    internal static JsonObject BuildRequest(CortexRequest request, int maxTokens)
    {
        var names = new Dictionary<string, string>(StringComparer.Ordinal);
        var contents = new JsonArray();
        foreach (var message in request.Messages)
        {
            var parts = new JsonArray();
            string? signature = null;
            foreach (var part in message.Parts)
            {
                JsonObject? item = part switch
                {
                    CortexReasoning { Provider: ProviderName } reasoning => Remember(reasoning.Signature),
                    CortexReasoning => null,   // another provider's reasoning means nothing to Gemini
                    CortexText text when text.Text.Length > 0 => new JsonObject { ["text"] = text.Text },
                    CortexText => null,
                    CortexImage image => new JsonObject { ["inlineData"] = new JsonObject { ["mimeType"] = image.MediaType, ["data"] = image.Base64 } },
                    CortexToolCall call => Call(call),
                    CortexToolResult result => new JsonObject
                    {
                        ["functionResponse"] = new JsonObject
                        {
                            ["id"] = result.ToolCallId,
                            ["name"] = names.GetValueOrDefault(result.ToolCallId, result.ToolCallId),
                            ["response"] = result.IsError
                                ? new JsonObject { ["error"] = result.Content }
                                : new JsonObject { ["result"] = ParseOrText(result.Content) },
                        },
                    },
                    _ => null,
                };
                if (item is null)
                {
                    continue;
                }

                if (signature is not null)
                {
                    item["thoughtSignature"] = signature;
                    signature = null;
                }

                parts.Add(item);
            }

            if (parts.Count > 0)
            {
                contents.Add(new JsonObject { ["role"] = message.Role == CortexRole.Assistant ? "model" : "user", ["parts"] = parts });
            }

            JsonObject? Remember(string? value)
            {
                signature = value;
                return null;
            }
        }

        var body = new JsonObject
        {
            ["contents"] = contents,
            ["generationConfig"] = new JsonObject { ["maxOutputTokens"] = maxTokens },
        };
        if (request.System.Length > 0)
        {
            body["systemInstruction"] = new JsonObject { ["parts"] = new JsonArray(new JsonObject { ["text"] = request.System }) };
        }

        if (request.Tools.Count > 0)
        {
            body["tools"] = new JsonArray(new JsonObject
            {
                ["functionDeclarations"] = new JsonArray([.. request.Tools.Select(tool => (JsonNode)new JsonObject
                {
                    ["name"] = tool.Name,
                    ["description"] = tool.Description,
                    // Full JSON Schema (the older "parameters" field takes only an OpenAPI subset).
                    ["parametersJsonSchema"] = tool.InputSchema.DeepClone(),
                })]),
            });
        }

        return body;

        JsonObject Call(CortexToolCall call)
        {
            names[call.Id] = call.Name;
            return new JsonObject
            {
                ["functionCall"] = new JsonObject { ["id"] = call.Id, ["name"] = call.Name, ["args"] = JsonNode.Parse(call.Input.GetRawText()) },
            };
        }
    }

    internal static CortexResponse ParseResponse(JsonNode answer, string model)
    {
        var candidate = answer["candidates"]?.AsArray().FirstOrDefault();
        var parts = new List<CortexPart>();
        foreach (var part in candidate?["content"]?["parts"]?.AsArray() ?? [])
        {
            if (part is null || part["thought"]?.GetValue<bool>() == true)
            {
                continue;   // thought summaries are not the answer
            }

            if (part["thoughtSignature"]?.GetValue<string>() is { Length: > 0 } signature)
            {
                parts.Add(new CortexReasoning(ProviderName, null, signature));
            }

            if (part["functionCall"] is JsonObject call && call["name"]?.GetValue<string>() is { Length: > 0 } name)
            {
                var id = call["id"]?.GetValue<string>() is { Length: > 0 } given ? given : $"gemini_{parts.Count}";
                parts.Add(new CortexToolCall(id, name, JsonSerializer.SerializeToElement(call["args"] ?? new JsonObject())));
            }
            else if (part["text"]?.GetValue<string>() is { Length: > 0 } text)
            {
                parts.Add(new CortexText(text));
            }
        }

        var stop = candidate?["finishReason"]?.GetValue<string>() switch
        {
            _ when parts.OfType<CortexToolCall>().Any() => CortexStopReason.ToolUse,
            "STOP" or null => CortexStopReason.EndTurn,
            "MAX_TOKENS" => CortexStopReason.MaxTokens,
            "SAFETY" or "RECITATION" or "PROHIBITED_CONTENT" or "BLOCKLIST" or "SPII" => CortexStopReason.Refusal,
            _ => CortexStopReason.Other,
        };
        if (candidate is null && answer["promptFeedback"]?["blockReason"] is not null)
        {
            stop = CortexStopReason.Refusal;
        }

        var usage = answer["usageMetadata"];
        return new CortexResponse(
            parts,
            stop,
            new CortexUsage(
                usage?["promptTokenCount"]?.GetValue<long>() ?? 0,
                (usage?["candidatesTokenCount"]?.GetValue<long>() ?? 0) + (usage?["thoughtsTokenCount"]?.GetValue<long>() ?? 0)),
            answer["modelVersion"]?.GetValue<string>() ?? model);
    }

    private static JsonNode? ParseOrText(string content)
    {
        try
        {
            return JsonNode.Parse(content);
        }
        catch (JsonException)
        {
            return JsonValue.Create(content);
        }
    }
}
