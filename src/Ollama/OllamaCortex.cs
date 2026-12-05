using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Cortex.Ollama;

/// <summary>
/// <see cref="ICortex"/> on a local Ollama (<c>/api/chat</c> with tools), for development without cloud credentials. Ollama's tool
/// calls carry no ids, so they are numbered here; results go back as <c>tool</c> messages naming the tool.
/// </summary>
internal sealed class OllamaCortex(HttpClient http, string model) : ICortex
{
    public string Model => model;

    public async Task<CortexResponse> CompleteAsync(CortexRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var body = BuildRequest(model, request);
        JsonNode? answer;
        try
        {
            using var response = await http.PostAsJsonAsync("api/chat", body, cancellationToken).ConfigureAwait(false);
            if (!response.IsSuccessStatusCode)
            {
                throw new CortexUnavailableException($"Ollama answered {(int)response.StatusCode}.");
            }

            answer = await response.Content.ReadFromJsonAsync<JsonNode>(cancellationToken).ConfigureAwait(false);
        }
        catch (HttpRequestException ex)
        {
            throw new CortexUnavailableException("Ollama could not be reached.", ex);
        }

        return ParseResponse(answer ?? throw new CortexUnavailableException("Ollama sent an empty answer."), model);
    }

    internal static JsonObject BuildRequest(string model, CortexRequest request)
    {
        var messages = new JsonArray();
        if (request.System.Length > 0)
        {
            messages.Add(new JsonObject { ["role"] = "system", ["content"] = request.System });
        }

        var names = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var message in request.Messages)
        {
            var text = string.Join("\n\n", message.Parts.OfType<CortexText>().Select(t => t.Text));
            if (message.Role == CortexRole.Assistant)
            {
                var item = new JsonObject { ["role"] = "assistant", ["content"] = text };
                var calls = message.Parts.OfType<CortexToolCall>().ToList();
                if (calls.Count > 0)
                {
                    var array = new JsonArray();
                    foreach (var call in calls)
                    {
                        names[call.Id] = call.Name;
                        array.Add(new JsonObject
                        {
                            ["function"] = new JsonObject { ["name"] = call.Name, ["arguments"] = JsonNode.Parse(call.Input.GetRawText()) },
                        });
                    }

                    item["tool_calls"] = array;
                }

                messages.Add(item);
                continue;
            }

            foreach (var result in message.Parts.OfType<CortexToolResult>())
            {
                messages.Add(new JsonObject
                {
                    ["role"] = "tool",
                    ["tool_name"] = names.GetValueOrDefault(result.ToolCallId, string.Empty),
                    ["content"] = result.IsError ? $"Error: {result.Content}" : result.Content,
                });
            }

            if (text.Length > 0)
            {
                messages.Add(new JsonObject { ["role"] = "user", ["content"] = text });
            }
        }

        var tools = new JsonArray();
        foreach (var tool in request.Tools)
        {
            tools.Add(new JsonObject
            {
                ["type"] = "function",
                ["function"] = new JsonObject
                {
                    ["name"] = tool.Name,
                    ["description"] = tool.Description,
                    ["parameters"] = tool.InputSchema.DeepClone(),
                },
            });
        }

        var body = new JsonObject { ["model"] = model, ["messages"] = messages, ["stream"] = false };
        if (tools.Count > 0)
        {
            body["tools"] = tools;
        }

        if (request.MaxTokens is { } max)
        {
            body["options"] = new JsonObject { ["num_predict"] = max };
        }

        return body;
    }

    internal static CortexResponse ParseResponse(JsonNode answer, string model)
    {
        var parts = new List<CortexPart>();
        var message = answer["message"];
        if (message?["content"]?.GetValue<string>() is { Length: > 0 } content)
        {
            parts.Add(new CortexText(content));
        }

        var index = 0;
        foreach (var call in message?["tool_calls"]?.AsArray() ?? [])
        {
            var function = call?["function"];
            if (function?["name"]?.GetValue<string>() is not { Length: > 0 } name)
            {
                continue;
            }

            var arguments = function["arguments"] switch
            {
                JsonValue v when v.TryGetValue<string>(out var raw) => JsonDocument.Parse(raw).RootElement.Clone(),
                JsonNode node => JsonSerializer.SerializeToElement(node),
                null => JsonSerializer.SerializeToElement(new JsonObject()),
            };
            parts.Add(new CortexToolCall($"ollama_{++index}", name, arguments));
        }

        var stop = parts.OfType<CortexToolCall>().Any()
            ? CortexStopReason.ToolUse
            : answer["done_reason"]?.GetValue<string>() switch
            {
                "length" => CortexStopReason.MaxTokens,
                "stop" or null => CortexStopReason.EndTurn,
                _ => CortexStopReason.Other,
            };
        var usage = new CortexUsage(answer["prompt_eval_count"]?.GetValue<long>() ?? 0, answer["eval_count"]?.GetValue<long>() ?? 0);
        return new CortexResponse(parts, stop, usage, answer["model"]?.GetValue<string>() ?? model);
    }
}
