using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Cortex;

/// <summary>The HTTP side the plain-HTTP providers share: one JSON answer, or an answer read line by line as it is written.</summary>
internal static class ProviderCalls
{
    public static async Task<JsonNode> AnswerAsync(HttpClient http, string path, JsonObject body, string provider, CancellationToken cancellationToken)
    {
        try
        {
            using var response = await http.PostAsJsonAsync(path, body, cancellationToken).ConfigureAwait(false);
            await EnsureAsync(response, provider, cancellationToken).ConfigureAwait(false);
            return await response.Content.ReadFromJsonAsync<JsonNode>(cancellationToken).ConfigureAwait(false)
                ?? throw new CortexUnavailableException($"{provider} sent an empty answer.");
        }
        catch (Exception ex) when (Unavailable(ex, cancellationToken))
        {
            throw new CortexUnavailableException($"{provider} could not be reached.", ex);
        }
    }

    /// <summary>Posts and hands over each JSON document of the answer: server-sent events (<c>data: ...</c>) or one document per line.</summary>
    public static async Task StreamAsync(HttpClient http, string path, JsonObject body, string provider, TimeSpan timeout,
        Func<JsonNode, ValueTask> onChunk, CancellationToken cancellationToken)
    {
        // The client's own timeout ends with the headers; this one covers the whole answer.
        using var whole = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        whole.CancelAfter(timeout);
        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Post, path) { Content = JsonContent.Create(body) };
            using var response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, whole.Token).ConfigureAwait(false);
            await EnsureAsync(response, provider, whole.Token).ConfigureAwait(false);
            await using var stream = await response.Content.ReadAsStreamAsync(whole.Token).ConfigureAwait(false);
            using var reader = new StreamReader(stream);
            while (await reader.ReadLineAsync(whole.Token).ConfigureAwait(false) is { } line)
            {
                var data = line.StartsWith("data:", StringComparison.Ordinal) ? line[5..].Trim() : line.Trim();
                if (data == "[DONE]")
                {
                    break;
                }

                if (data.StartsWith('{') && JsonNode.Parse(data) is { } chunk)
                {
                    if (chunk["error"] is { } error)
                    {
                        throw new CortexUnavailableException($"{provider} stopped while answering: {error.ToJsonString()}");
                    }

                    await onChunk(chunk).ConfigureAwait(false);
                }
            }
        }
        catch (Exception ex) when (Unavailable(ex, cancellationToken))
        {
            throw new CortexUnavailableException($"{provider} could not be reached.", ex);
        }
    }

    private static async Task EnsureAsync(HttpResponseMessage response, string provider, CancellationToken cancellationToken)
    {
        if (response.StatusCode is HttpStatusCode.BadRequest or HttpStatusCode.NotFound)
        {
            // The request itself is wrong (the model's name, or a caller's bug), not the provider: say so rather than "unavailable".
            throw new CortexRequestException($"{provider} refused the request: {await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false)}");
        }

        if (response.StatusCode is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
        {
            throw new CortexUnavailableException($"{provider} refused the key ({(int)response.StatusCode}).") { KeyRefused = true };
        }

        if (!response.IsSuccessStatusCode)
        {
            throw new CortexUnavailableException($"{provider} answered {(int)response.StatusCode}.");
        }
    }

    private static bool Unavailable(Exception ex, CancellationToken cancellationToken) =>
        ex is HttpRequestException or IOException or JsonException || (ex is OperationCanceledException && !cancellationToken.IsCancellationRequested);
}
