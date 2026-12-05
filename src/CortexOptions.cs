namespace Cortex;

/// <summary>Which model to talk to and how (bound from the <c>Cortex</c> configuration section).</summary>
public sealed class CortexOptions
{
    public const string Section = "Cortex";

    /// <summary><c>bedrock</c> (Claude in Amazon Bedrock, the default), <c>anthropic</c> (the Claude API) or <c>ollama</c> (local development).</summary>
    public string Provider { get; set; } = CortexProviders.Bedrock;

    /// <summary>The model id; empty means the provider's default (<see cref="CortexProviders"/>).</summary>
    public string? Model { get; set; }

    /// <summary>The AWS region for Bedrock.</summary>
    public string Region { get; set; } = "eu-central-1";

    /// <summary>The Claude API key (provider <c>anthropic</c>); empty reads <c>ANTHROPIC_API_KEY</c>.</summary>
    public string? ApiKey { get; set; }

    /// <summary>How hard Claude thinks: <c>low</c>, <c>medium</c> (the default), <c>high</c> or <c>max</c>.</summary>
    public string? Effort { get; set; }

    /// <summary>The most tokens one answer may take, when the request does not say.</summary>
    public int MaxTokens { get; set; } = 16000;

    /// <summary>Ollama's address (provider <c>ollama</c>).</summary>
    public Uri OllamaEndpoint { get; set; } = new("http://localhost:11434");

    /// <summary>How long one call may take.</summary>
    public TimeSpan Timeout { get; set; } = TimeSpan.FromMinutes(3);
}

public static class CortexProviders
{
    public const string Bedrock = "bedrock";
    public const string Anthropic = "anthropic";
    public const string Ollama = "ollama";

    public static string DefaultModel(string provider) => provider switch
    {
        Bedrock => "anthropic.claude-opus-5-5",
        Anthropic => "claude-opus-5-5",
        Ollama => "qwen3:8b",
        _ => throw new ArgumentException($"Unknown Cortex provider '{provider}'.", nameof(provider)),
    };
}
