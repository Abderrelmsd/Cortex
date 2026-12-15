using System.Text.Json;
using System.Text.Json.Nodes;

namespace Cortex;

/// <summary>Who wrote a message: the person (and tool results sent back for them) or the model.</summary>
public enum CortexRole
{
    User,
    Assistant,
}

/// <summary>One piece of a message.</summary>
public abstract record CortexPart;

/// <summary>Text.</summary>
public sealed record CortexText(string Text) : CortexPart;

/// <summary>The model asks for a tool to run, with its input as JSON.</summary>
public sealed record CortexToolCall(string Id, string Name, JsonElement Input) : CortexPart;

/// <summary>What a tool returned (or why it failed), for the call with <paramref name="ToolCallId"/>.</summary>
public sealed record CortexToolResult(string ToolCallId, string Content, bool IsError = false) : CortexPart;

/// <summary>
/// The model's reasoning, opaque to the caller: it is sent back unchanged in the same conversation (some providers require
/// it between tool calls) and never shown or stored as the answer.
/// </summary>
public sealed record CortexReasoning(string Provider, string? Text, string? Signature, string? RedactedData = null) : CortexPart;

/// <summary>A message: its role and parts.</summary>
public sealed record CortexMessage(CortexRole Role, IReadOnlyList<CortexPart> Parts)
{
    public static CortexMessage User(string text) => new(CortexRole.User, [new CortexText(text)]);

    public static CortexMessage Assistant(string text) => new(CortexRole.Assistant, [new CortexText(text)]);
}

/// <summary>A tool the model may call: its name, what it does, and its input as a JSON Schema object.</summary>
public sealed record CortexTool(string Name, string Description, JsonNode InputSchema);

/// <summary>A request: the instructions, the conversation so far and the tools on offer.</summary>
public sealed record CortexRequest(string System, IReadOnlyList<CortexMessage> Messages, IReadOnlyList<CortexTool> Tools, int? MaxTokens = null);

/// <summary>Why the model stopped.</summary>
public enum CortexStopReason
{
    /// <summary>It finished its answer.</summary>
    EndTurn,

    /// <summary>It wants tools to run (see the response's <see cref="CortexToolCall"/> parts).</summary>
    ToolUse,

    /// <summary>It ran out of room for its answer.</summary>
    MaxTokens,

    /// <summary>It declined the request.</summary>
    Refusal,

    Other,
}

/// <summary>Tokens read and written, for metering.</summary>
public sealed record CortexUsage(long InputTokens, long OutputTokens);

/// <summary>The model's turn: its parts, why it stopped, the tokens used and the model that answered.</summary>
public sealed record CortexResponse(IReadOnlyList<CortexPart> Parts, CortexStopReason StopReason, CortexUsage Usage, string Model)
{
    /// <summary>The text parts, joined.</summary>
    public string Text => string.Join("\n\n", Parts.OfType<CortexText>().Select(t => t.Text).Where(t => t.Length > 0));

    public IReadOnlyList<CortexToolCall> ToolCalls => [.. Parts.OfType<CortexToolCall>()];

    /// <summary>The response as the assistant message to append to the conversation (reasoning included).</summary>
    public CortexMessage AsMessage() => new(CortexRole.Assistant, Parts);
}

/// <summary>A model to talk to: one turn per call; the caller runs the tools and loops.</summary>
public interface ICortex
{
    /// <summary>The model this instance talks to, for metering and logs.</summary>
    string Model { get; }

    Task<CortexResponse> CompleteAsync(CortexRequest request, CancellationToken cancellationToken = default);

    /// <summary>
    /// The same turn, with its text handed over piece by piece while the model writes it. The returned response is complete, as
    /// from <see cref="CompleteAsync"/>; a provider that cannot stream hands over the whole text at the end.
    /// </summary>
    async Task<CortexResponse> StreamAsync(CortexRequest request, Func<string, CancellationToken, ValueTask> onText, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onText);
        var response = await CompleteAsync(request, cancellationToken).ConfigureAwait(false);
        if (response.Text.Length > 0)
        {
            await onText(response.Text, cancellationToken).ConfigureAwait(false);
        }

        return response;
    }
}

/// <summary>The provider failed (unreachable, throttled, refused the credentials).</summary>
public sealed class CortexUnavailableException(string message, Exception? inner = null) : Exception(message, inner)
{
    /// <summary>The provider does not accept the key, so trying again will not help.</summary>
    public bool KeyRefused { get; init; }
}

/// <summary>The provider refused the request itself: usually a model name it does not know.</summary>
public sealed class CortexRequestException(string message, Exception? inner = null) : InvalidOperationException(message, inner);
