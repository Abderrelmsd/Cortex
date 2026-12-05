using System.Text.Json;
using Anthropic;
using Anthropic.Exceptions;
using Anthropic.Models.Messages;

namespace Cortex.Anthropic;

/// <summary>
/// <see cref="ICortex"/> on Claude, through the Claude API or Claude in Amazon Bedrock (the same Messages API). Thinking is the
/// model's own (adaptive); its blocks come back as <see cref="CortexReasoning"/> and must be sent back unchanged.
/// </summary>
internal sealed class ClaudeCortex(IAnthropicClient client, string model, CortexOptions options) : ICortex
{
    internal const string ProviderName = "claude";

    public string Model => model;

    public async Task<CortexResponse> CompleteAsync(CortexRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var parameters = new MessageCreateParams
        {
            Model = model,
            MaxTokens = request.MaxTokens ?? options.MaxTokens,
            System = request.System,
            Messages = [.. request.Messages.Select(ToParam)],
            Tools = [.. request.Tools.Select(ToTool)],
        };
        if (EffortOf(options.Effort) is { } effort)
        {
            parameters = parameters with { OutputConfig = new OutputConfig { Effort = effort } };
        }

        Message message;
        try
        {
            message = await client.Messages.Create(parameters, cancellationToken).ConfigureAwait(false);
        }
        catch (AnthropicApiException ex) when (ex is not AnthropicBadRequestException)
        {
            throw new CortexUnavailableException("Claude did not answer.", ex);
        }
        catch (HttpRequestException ex)
        {
            throw new CortexUnavailableException("Claude could not be reached.", ex);
        }

        return FromMessage(message);
    }

    internal static CortexResponse FromMessage(Message message)
    {
        var parts = new List<CortexPart>();
        foreach (var block in message.Content)
        {
            if (block.TryPickText(out var text))
            {
                parts.Add(new CortexText(text.Text));
            }
            else if (block.TryPickThinking(out var thinking))
            {
                parts.Add(new CortexReasoning(ProviderName, thinking.Thinking, thinking.Signature));
            }
            else if (block.TryPickRedactedThinking(out var redacted))
            {
                parts.Add(new CortexReasoning(ProviderName, null, null, redacted.Data));
            }
            else if (block.TryPickToolUse(out var toolUse))
            {
                parts.Add(new CortexToolCall(toolUse.ID, toolUse.Name, JsonSerializer.SerializeToElement(toolUse.Input)));
            }
        }

        var stop = message.StopReason?.Raw() switch
        {
            "end_turn" or "stop_sequence" => CortexStopReason.EndTurn,
            "tool_use" => CortexStopReason.ToolUse,
            "max_tokens" or "model_context_window_exceeded" => CortexStopReason.MaxTokens,
            "refusal" => CortexStopReason.Refusal,
            _ => CortexStopReason.Other,
        };
        return new CortexResponse(parts, stop, new CortexUsage(message.Usage.InputTokens, message.Usage.OutputTokens), message.Model.Raw());
    }

    internal static MessageParam ToParam(CortexMessage message)
    {
        var blocks = new List<ContentBlockParam>();
        foreach (var part in message.Parts)
        {
            switch (part)
            {
                case CortexText t when t.Text.Length > 0:
                    blocks.Add(new TextBlockParam { Text = t.Text });
                    break;
                case CortexReasoning { Provider: ProviderName, RedactedData: { } data }:
                    blocks.Add(new RedactedThinkingBlockParam { Data = data });
                    break;
                case CortexReasoning { Provider: ProviderName, Text: { } thinking, Signature: { } signature }:
                    blocks.Add(new ThinkingBlockParam { Thinking = thinking, Signature = signature });
                    break;
                case CortexToolCall call:
                    blocks.Add(new ToolUseBlockParam
                    {
                        ID = call.Id,
                        Name = call.Name,
                        Input = call.Input.ValueKind == JsonValueKind.Object
                            ? call.Input.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.Clone())
                            : [],
                    });
                    break;
                case CortexToolResult result:
                    blocks.Add(new ToolResultBlockParam { ToolUseID = result.ToolCallId, Content = result.Content, IsError = result.IsError });
                    break;
            }
        }

        return message.Role == CortexRole.User
            ? new UserMessageParam { Content = blocks }
            : new AssistantMessageParam { Content = blocks };
    }

    internal static ToolUnion ToTool(CortexTool tool)
    {
        var schema = JsonSerializer.SerializeToElement(tool.InputSchema);
        var properties = schema.TryGetProperty("properties", out var p) && p.ValueKind == JsonValueKind.Object
            ? p.EnumerateObject().ToDictionary(x => x.Name, x => x.Value.Clone())
            : [];
        var required = schema.TryGetProperty("required", out var r) && r.ValueKind == JsonValueKind.Array
            ? r.EnumerateArray().Select(x => x.GetString()!).ToList()
            : [];
        return new Tool
        {
            Name = tool.Name,
            Description = tool.Description,
            InputSchema = new() { Properties = properties, Required = required },
        };
    }

    private static Effort? EffortOf(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        null or "" => null,
        "low" => global::Anthropic.Models.Messages.Effort.Low,
        "medium" => global::Anthropic.Models.Messages.Effort.Medium,
        "high" => global::Anthropic.Models.Messages.Effort.High,
        "max" => global::Anthropic.Models.Messages.Effort.Max,
        _ => throw new ArgumentException($"Unknown effort '{value}'."),
    };
}
