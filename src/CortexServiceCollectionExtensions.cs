using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;

namespace Cortex;

public static class CortexServiceCollectionExtensions
{
    /// <summary>
    /// Registers <see cref="ICortex"/> from the <c>Cortex</c> section: the Claude API by default, Claude in Amazon Bedrock (AWS
    /// credentials from the usual chain), OpenAI (or a compatible endpoint), Google Gemini, or a local Ollama. Also registers
    /// <see cref="ICortexFactory"/>, for options known only at run time.
    /// </summary>
    public static IServiceCollection AddCortex(this IServiceCollection services, IConfiguration configuration)
    {
        ArgumentNullException.ThrowIfNull(configuration);
        services.AddOptions<CortexOptions>().Bind(configuration.GetSection(CortexOptions.Section));
        services.AddHttpClient(CortexFactory.HttpClientName);
        services.AddSingleton<ICortexFactory, CortexFactory>();
        services.AddSingleton<ICortex>(sp => sp.GetRequiredService<ICortexFactory>().Create(sp.GetRequiredService<IOptions<CortexOptions>>().Value));
        return services;
    }
}
