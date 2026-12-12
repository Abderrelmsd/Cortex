using System.Net;
using System.Net.Http.Json;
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
        JsonNode? answer;
        try
        {
            using var response = await http.PostAsJsonAsync("chat/completions", body, cancellationToken).ConfigureAwait(false);
            if (response.StatusCode == HttpStatusCode.BadRequest)
            {
                // The request itself is wrong (a caller's bug), not the provider: say so rather than "unavailable".
                throw new InvalidOperationException($"OpenAI refused the request: {await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false)}");
            }

            if (!response.IsSuccessStatusCode)
            {
                throw new CortexUnavailableException($"OpenAI answered {(int)response.StatusCode}.");
            }

            answer = await response.Content.ReadFromJsonAsync<JsonNode>(cancellationToken).ConfigureAwait(false);
        }
        catch (HttpRequestException ex)
        {
            throw new CortexUnavailableException("OpenAI could not be reached.", ex);
        }

        return ParseResponse(answer ?? throw new CortexUnavailableException("OpenAI sent an empty answer."), model);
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

            if (text.Length > 0)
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
