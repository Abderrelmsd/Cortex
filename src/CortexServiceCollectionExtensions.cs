using Anthropic;
using Anthropic.Bedrock;
using Cortex.Anthropic;
using Cortex.Gemini;
using Cortex.Ollama;
using Cortex.OpenAi;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;

namespace Cortex;

public static class CortexServiceCollectionExtensions
{
    /// <summary>
    /// Registers <see cref="ICortex"/> from the <c>Cortex</c> section: the Claude API by default, Claude in Amazon Bedrock (AWS
    /// credentials from the usual chain), OpenAI (or a compatible endpoint), Google Gemini, or a local Ollama.
    /// </summary>
    public static IServiceCollection AddCortex(this IServiceCollection services, IConfiguration configuration)
    {
        ArgumentNullException.ThrowIfNull(configuration);
        services.AddOptions<CortexOptions>().Bind(configuration.GetSection(CortexOptions.Section));
        services.AddHttpClient(nameof(OllamaCortex), (sp, http) =>
        {
            var options = sp.GetRequiredService<IOptions<CortexOptions>>().Value;
            http.BaseAddress = options.OllamaEndpoint;
            http.Timeout = options.Timeout;
        });
        services.AddHttpClient(nameof(OpenAiCortex), (sp, http) =>
        {
            var options = sp.GetRequiredService<IOptions<CortexOptions>>().Value;
            http.BaseAddress = options.OpenAiEndpoint;
            http.Timeout = options.Timeout;
            http.DefaultRequestHeaders.Authorization = new("Bearer", KeyOf(options, "OPENAI_API_KEY"));
        });
        services.AddHttpClient(nameof(GeminiCortex), (sp, http) =>
        {
            var options = sp.GetRequiredService<IOptions<CortexOptions>>().Value;
            http.BaseAddress = options.GeminiEndpoint;
            http.Timeout = options.Timeout;
            if (KeyOf(options, "GEMINI_API_KEY") is { Length: > 0 } key)
            {
                http.DefaultRequestHeaders.Add("x-goog-api-key", key);
            }
        });
        services.AddSingleton<ICortex>(sp => Create(sp, sp.GetRequiredService<IOptions<CortexOptions>>().Value));
        return services;
    }

    private static ICortex Create(IServiceProvider services, CortexOptions options)
    {
        var provider = (options.Provider ?? CortexProviders.Anthropic).Trim().ToLowerInvariant();
        var model = string.IsNullOrWhiteSpace(options.Model) ? CortexProviders.DefaultModel(provider) : options.Model.Trim();
        return provider switch
        {
            CortexProviders.Ollama => new OllamaCortex(services.GetRequiredService<IHttpClientFactory>().CreateClient(nameof(OllamaCortex)), model),
            CortexProviders.Anthropic => new ClaudeCortex(
                new AnthropicClient { ApiKey = KeyOf(options, "ANTHROPIC_API_KEY"), Timeout = options.Timeout },
                model, options),
            CortexProviders.OpenAi => new OpenAiCortex(services.GetRequiredService<IHttpClientFactory>().CreateClient(nameof(OpenAiCortex)), model, options),
            CortexProviders.Gemini => new GeminiCortex(services.GetRequiredService<IHttpClientFactory>().CreateClient(nameof(GeminiCortex)), model, options),
            CortexProviders.Bedrock => new ClaudeCortex(new AnthropicBedrockMantleClient(new() { AwsRegion = options.Region }) { Timeout = options.Timeout }, model, options),
            _ => throw new InvalidOperationException($"Unknown Cortex provider '{options.Provider}'."),
        };
    }

    private static string? KeyOf(CortexOptions options, string variable) =>
        string.IsNullOrWhiteSpace(options.ApiKey) ? Environment.GetEnvironmentVariable(variable) : options.ApiKey;
}
