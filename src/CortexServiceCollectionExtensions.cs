using Anthropic;
using Anthropic.Bedrock;
using Cortex.Anthropic;
using Cortex.Ollama;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;

namespace Cortex;

public static class CortexServiceCollectionExtensions
{
    /// <summary>
    /// Registers <see cref="ICortex"/> from the <c>Cortex</c> section: Claude in Amazon Bedrock by default (AWS credentials from
    /// the usual chain), the Claude API, or a local Ollama.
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
        services.AddSingleton<ICortex>(sp => Create(sp, sp.GetRequiredService<IOptions<CortexOptions>>().Value));
        return services;
    }

    private static ICortex Create(IServiceProvider services, CortexOptions options)
    {
        var provider = (options.Provider ?? CortexProviders.Bedrock).Trim().ToLowerInvariant();
        var model = string.IsNullOrWhiteSpace(options.Model) ? CortexProviders.DefaultModel(provider) : options.Model.Trim();
        return provider switch
        {
            CortexProviders.Ollama => new OllamaCortex(services.GetRequiredService<IHttpClientFactory>().CreateClient(nameof(OllamaCortex)), model),
            CortexProviders.Anthropic => new ClaudeCortex(
                new AnthropicClient { ApiKey = string.IsNullOrWhiteSpace(options.ApiKey) ? Environment.GetEnvironmentVariable("ANTHROPIC_API_KEY") : options.ApiKey, Timeout = options.Timeout },
                model, options),
            _ => new ClaudeCortex(new AnthropicBedrockMantleClient(new() { AwsRegion = options.Region }) { Timeout = options.Timeout }, model, options),
        };
    }
}
