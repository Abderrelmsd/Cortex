using Anthropic;
using Anthropic.Bedrock;
using Cortex.Anthropic;
using Cortex.Gemini;
using Cortex.Ollama;
using Cortex.OpenAi;

namespace Cortex;

internal sealed class CortexFactory(IHttpClientFactory clients) : ICortexFactory
{
    public const string HttpClientName = "Cortex";

    public ICortex Create(CortexOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var provider = (options.Provider ?? CortexProviders.Anthropic).Trim().ToLowerInvariant();
        var model = string.IsNullOrWhiteSpace(options.Model) ? CortexProviders.DefaultModel(provider) : options.Model.Trim();
        switch (provider)
        {
            case CortexProviders.Anthropic:
                return new ClaudeCortex(new AnthropicClient { ApiKey = KeyOf(options, "ANTHROPIC_API_KEY"), Timeout = options.Timeout }, model, options);
            case CortexProviders.Bedrock:
                return new ClaudeCortex(new AnthropicBedrockMantleClient(new() { AwsRegion = options.Region }) { Timeout = options.Timeout }, model, options);
            case CortexProviders.OpenAi:
                var openAi = Client(options.OpenAiEndpoint, options);
                openAi.DefaultRequestHeaders.Authorization = new("Bearer", KeyOf(options, "OPENAI_API_KEY"));
                return new OpenAiCortex(openAi, model, options);
            case CortexProviders.Gemini:
                var gemini = Client(options.GeminiEndpoint, options);
                if (KeyOf(options, "GEMINI_API_KEY") is { Length: > 0 } key)
                {
                    gemini.DefaultRequestHeaders.Add("x-goog-api-key", key);
                }

                return new GeminiCortex(gemini, model, options);
            case CortexProviders.Ollama:
                return new OllamaCortex(Client(options.OllamaEndpoint, options), model, options.Timeout);
            default:
                throw new InvalidOperationException($"Unknown Cortex provider '{options.Provider}'.");
        }
    }

    private HttpClient Client(Uri address, CortexOptions options)
    {
        var http = clients.CreateClient(HttpClientName);
        http.BaseAddress = address;
        http.Timeout = options.Timeout;
        return http;
    }

    private static string? KeyOf(CortexOptions options, string variable) =>
        string.IsNullOrWhiteSpace(options.ApiKey) ? Environment.GetEnvironmentVariable(variable) : options.ApiKey;
}
