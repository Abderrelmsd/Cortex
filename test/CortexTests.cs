using System.Text.Json;
using System.Text.Json.Nodes;
using Anthropic.Models.Messages;
using Cortex.Anthropic;
using Cortex.Gemini;
using Cortex.Ollama;
using Cortex.OpenAi;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

namespace Cortex.Tests;

/// <summary>Mapping to and from Claude and Ollama, and choosing the provider from configuration.</summary>
public class CortexTests
{
    private static readonly CortexTool Lookup = new("find_customer", "Finds a customer by name.", JsonNode.Parse("""
        {"type":"object","properties":{"name":{"type":"string","description":"Part of the name"}},"required":["name"]}
        """)!);

    private static readonly JsonElement Input = JsonDocument.Parse("""{"name":"Baltic"}""").RootElement.Clone();

    private static readonly CortexMessage Picture = CortexMessage.User("What is on it?", new CortexImage(new byte[] { 1, 2, 3 }, "image/PNG"));

    [Fact]
    public void Claude_sees_a_picture_before_the_question()
    {
        var content = JsonDocument.Parse(JsonSerializer.Serialize(ClaudeCortex.ToParam(Picture))).RootElement.GetProperty("content");
        Assert.Equal("image", content[0].GetProperty("type").GetString());
        var source = content[0].GetProperty("source");
        Assert.Equal(("base64", "image/png", "AQID"), (source.GetProperty("type").GetString(), source.GetProperty("media_type").GetString(), source.GetProperty("data").GetString()));
        Assert.Equal("What is on it?", content[1].GetProperty("text").GetString());
    }

    [Fact]
    public void OpenAi_gets_a_picture_as_a_data_address()
    {
        var content = OpenAiCortex.BuildRequest("m", new CortexRequest("", [Picture], []), 100)["messages"]![0]!["content"]!.AsArray();
        Assert.Equal("data:image/png;base64,AQID", (string?)content[0]!["image_url"]!["url"]);
        Assert.Equal("What is on it?", (string?)content[1]!["text"]);
    }

    [Fact]
    public void Gemini_and_Ollama_get_a_picture_in_their_own_way()
    {
        var request = new CortexRequest("", [Picture], []);
        var part = GeminiCortex.BuildRequest(request, 100)["contents"]![0]!["parts"]![0]!["inlineData"]!;
        Assert.Equal(("image/png", "AQID"), ((string?)part["mimeType"], (string?)part["data"]));
        var message = OllamaCortex.BuildRequest("m", request)["messages"]![0]!;
        Assert.Equal(("What is on it?", "AQID"), ((string?)message["content"], (string?)message["images"]![0]));
    }

    [Fact]
    public void A_picture_needs_content_and_a_type_the_models_read()
    {
        Assert.Throws<ArgumentException>(() => new CortexImage(ReadOnlyMemory<byte>.Empty, "image/png"));
        Assert.Throws<ArgumentException>(() => new CortexImage(new byte[] { 1 }, "image/tiff"));
    }

    [Fact]
    public void Claude_tool_keeps_properties_and_required()
    {
        var tool = (Tool)ClaudeCortex.ToTool(Lookup).Value!;
        Assert.Equal("find_customer", tool.Name);
        Assert.Contains("name", tool.InputSchema.Properties!.Keys);
        Assert.Equal(["name"], tool.InputSchema.Required!);
    }

    [Fact]
    public void Claude_assistant_turn_echoes_reasoning_and_tool_calls()
    {
        var message = new CortexMessage(CortexRole.Assistant,
        [
            new CortexReasoning(ClaudeCortex.ProviderName, "thinking", "sig"),
            new CortexReasoning("other", "ignored", "x"),
            new CortexText("Looking it up."),
            new CortexToolCall("toolu_1", "find_customer", Input),
        ]);

        var param = ClaudeCortex.ToParam(message);
        var json = JsonSerializer.Serialize(param);
        Assert.Contains("\"assistant\"", json, StringComparison.Ordinal);
        Assert.Contains("\"signature\":\"sig\"", json, StringComparison.Ordinal);
        Assert.DoesNotContain("ignored", json, StringComparison.Ordinal);
        Assert.Contains("\"toolu_1\"", json, StringComparison.Ordinal);
        Assert.Contains("Baltic", json, StringComparison.Ordinal);
    }

    [Fact]
    public void Claude_tool_results_go_back_in_a_user_turn()
    {
        var param = ClaudeCortex.ToParam(new CortexMessage(CortexRole.User, [new CortexToolResult("toolu_1", "No customer.", IsError: true)]));
        var json = JsonSerializer.Serialize(param);
        Assert.Contains("\"user\"", json, StringComparison.Ordinal);
        Assert.Contains("\"tool_use_id\":\"toolu_1\"", json, StringComparison.Ordinal);
        Assert.Contains("\"is_error\":true", json, StringComparison.Ordinal);
    }

    [Fact]
    public void Ollama_request_has_system_tools_and_named_tool_results()
    {
        var request = new CortexRequest("Be brief.",
        [
            CortexMessage.User("Who is Baltic?"),
            new CortexMessage(CortexRole.Assistant, [new CortexToolCall("ollama_1", "find_customer", Input)]),
            new CortexMessage(CortexRole.User, [new CortexToolResult("ollama_1", "Baltic Freight OÜ")]),
        ], [Lookup], MaxTokens: 500);

        var body = OllamaCortex.BuildRequest("qwen3:8b", request);
        var messages = body["messages"]!.AsArray();
        Assert.Equal("system", messages[0]!["role"]!.GetValue<string>());
        Assert.Equal("find_customer", messages[2]!["tool_calls"]![0]!["function"]!["name"]!.GetValue<string>());
        Assert.Equal("tool", messages[3]!["role"]!.GetValue<string>());
        Assert.Equal("find_customer", messages[3]!["tool_name"]!.GetValue<string>());
        Assert.Equal("function", body["tools"]![0]!["type"]!.GetValue<string>());
        Assert.Equal(500, body["options"]!["num_predict"]!.GetValue<int>());
        Assert.False(body["stream"]!.GetValue<bool>());
    }

    [Fact]
    public void Ollama_answer_with_tool_calls_is_numbered_and_stops_for_tools()
    {
        var answer = JsonNode.Parse("""
            {"model":"qwen3:8b","message":{"role":"assistant","content":"","tool_calls":[
              {"function":{"name":"find_customer","arguments":{"name":"Baltic"}}},
              {"function":{"name":"find_customer","arguments":"{\"name\":\"Nordic\"}"}}]},
             "done_reason":"stop","prompt_eval_count":120,"eval_count":30}
            """)!;

        var response = OllamaCortex.ParseResponse(answer, "qwen3:8b");
        Assert.Equal(CortexStopReason.ToolUse, response.StopReason);
        Assert.Equal(["ollama_1", "ollama_2"], response.ToolCalls.Select(c => c.Id));
        Assert.Equal("Nordic", response.ToolCalls[1].Input.GetProperty("name").GetString());
        Assert.Equal(new CortexUsage(120, 30), response.Usage);
    }

    [Fact]
    public void Ollama_answer_cut_short_reports_max_tokens()
    {
        var response = OllamaCortex.ParseResponse(JsonNode.Parse("""{"message":{"content":"Partial"},"done_reason":"length"}""")!, "m");
        Assert.Equal(CortexStopReason.MaxTokens, response.StopReason);
        Assert.Equal("Partial", response.Text);
    }

    [Theory]
    [InlineData(null, null, "claude-opus-5-5")]
    [InlineData("bedrock", null, "anthropic.claude-opus-5-5")]
    [InlineData("anthropic", null, "claude-opus-5-5")]
    [InlineData("openai", null, "gpt-5")]
    [InlineData("gemini", "gemini-3-pro", "gemini-3-pro")]
    [InlineData("ollama", null, "qwen3:8b")]
    [InlineData("ollama", "llama3.2", "llama3.2")]
    public void Provider_and_model_come_from_configuration(string? provider, string? model, string expected)
    {
        var settings = new Dictionary<string, string?> { ["Cortex:ApiKey"] = "test-key" };
        if (provider is not null)
        {
            settings["Cortex:Provider"] = provider;
        }

        if (model is not null)
        {
            settings["Cortex:Model"] = model;
        }

        var configuration = new ConfigurationBuilder().AddInMemoryCollection(settings).Build();
        using var services = new ServiceCollection().AddCortex(configuration).BuildServiceProvider();
        Assert.Equal(expected, services.GetRequiredService<ICortex>().Model);
    }

    [Fact]
    public void OpenAi_request_carries_tool_calls_and_tool_results_by_id()
    {
        var request = new CortexRequest("Be brief.",
        [
            CortexMessage.User("Find Baltic."),
            new CortexMessage(CortexRole.Assistant, [new CortexToolCall("call_1", "find_customer", Input)]),
            new CortexMessage(CortexRole.User, [new CortexToolResult("call_1", "{\"id\":7}")]),
        ], [Lookup]);

        var body = OpenAiCortex.BuildRequest("gpt-5", request, 500);
        var messages = body["messages"]!.AsArray();
        Assert.Equal("system", messages[0]!["role"]!.GetValue<string>());
        Assert.Equal("call_1", messages[2]!["tool_calls"]![0]!["id"]!.GetValue<string>());
        Assert.Equal("{\"name\":\"Baltic\"}", messages[2]!["tool_calls"]![0]!["function"]!["arguments"]!.GetValue<string>());
        Assert.Equal("tool", messages[3]!["role"]!.GetValue<string>());
        Assert.Equal("call_1", messages[3]!["tool_call_id"]!.GetValue<string>());
        Assert.Equal(500, body["max_completion_tokens"]!.GetValue<int>());
        Assert.Equal("find_customer", body["tools"]![0]!["function"]!["name"]!.GetValue<string>());
    }

    [Fact]
    public void OpenAi_answer_with_tool_calls_stops_for_tools()
    {
        var response = OpenAiCortex.ParseResponse(JsonNode.Parse("""
            {"model":"gpt-5","choices":[{"finish_reason":"tool_calls","message":{"content":null,"tool_calls":[
              {"id":"call_9","type":"function","function":{"name":"find_customer","arguments":"{\"name\":\"Baltic\"}"}}]}}],
             "usage":{"prompt_tokens":12,"completion_tokens":5}}
            """)!, "m");
        Assert.Equal(CortexStopReason.ToolUse, response.StopReason);
        Assert.Equal("call_9", response.ToolCalls.Single().Id);
        Assert.Equal("Baltic", response.ToolCalls.Single().Input.GetProperty("name").GetString());
        Assert.Equal(new CortexUsage(12, 5), response.Usage);
    }

    [Fact]
    public void OpenAi_refusal_is_reported_as_a_refusal()
    {
        var response = OpenAiCortex.ParseResponse(JsonNode.Parse("""
            {"choices":[{"finish_reason":"stop","message":{"content":null,"refusal":"I can't help with that."}}]}
            """)!, "m");
        Assert.Equal(CortexStopReason.Refusal, response.StopReason);
        Assert.Equal("I can't help with that.", response.Text);
    }

    [Fact]
    public void Gemini_request_returns_thought_signatures_on_their_part_and_names_function_results()
    {
        var request = new CortexRequest("Be brief.",
        [
            CortexMessage.User("Find Baltic."),
            new CortexMessage(CortexRole.Assistant,
            [
                new CortexReasoning(GeminiCortex.ProviderName, null, "sig-1"),
                new CortexToolCall("g_1", "find_customer", Input),
                new CortexReasoning("claude", "ignored", "x"),
            ]),
            new CortexMessage(CortexRole.User, [new CortexToolResult("g_1", "{\"id\":7}")]),
        ], [Lookup]);

        var body = GeminiCortex.BuildRequest(request, 500);
        var contents = body["contents"]!.AsArray();
        var call = contents[1]!["parts"]![0]!;
        Assert.Equal("model", contents[1]!["role"]!.GetValue<string>());
        Assert.Equal("sig-1", call["thoughtSignature"]!.GetValue<string>());
        Assert.Equal("find_customer", call["functionCall"]!["name"]!.GetValue<string>());
        Assert.Single(contents[1]!["parts"]!.AsArray());
        var result = contents[2]!["parts"]![0]!["functionResponse"]!;
        Assert.Equal("find_customer", result["name"]!.GetValue<string>());
        Assert.Equal(7, result["response"]!["result"]!["id"]!.GetValue<int>());
        Assert.Equal("Be brief.", body["systemInstruction"]!["parts"]![0]!["text"]!.GetValue<string>());
        Assert.NotNull(body["tools"]![0]!["functionDeclarations"]![0]!["parametersJsonSchema"]);
    }

    [Fact]
    public void Gemini_answer_keeps_the_signature_before_its_call_and_skips_thoughts()
    {
        var response = GeminiCortex.ParseResponse(JsonNode.Parse("""
            {"modelVersion":"gemini-x","candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[
              {"text":"thinking out loud","thought":true},
              {"functionCall":{"name":"find_customer","args":{"name":"Baltic"}},"thoughtSignature":"sig-2"}]}}],
             "usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":4,"thoughtsTokenCount":6}}
            """)!, "m");
        Assert.Equal(CortexStopReason.ToolUse, response.StopReason);
        Assert.IsType<CortexReasoning>(response.Parts[0]);
        Assert.Equal("find_customer", response.ToolCalls.Single().Name);
        Assert.DoesNotContain("thinking", response.Text, StringComparison.Ordinal);
        Assert.Equal(new CortexUsage(10, 10), response.Usage);
        Assert.Equal("gemini-x", response.Model);
    }

    [Fact]
    public async Task OpenAi_streams_text_and_puts_tool_calls_together()
    {
        var sent = new Canned("""
            data: {"model":"glm","choices":[{"delta":{"role":"assistant","content":"Let me "}}]}

            data: {"model":"glm","choices":[{"delta":{"content":"look."}}]}
            data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"find_customer","arguments":"{\"na"}}]}}]}
            data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"me\":\"Baltic\"}"}}]},"finish_reason":"tool_calls"}]}
            data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5}}
            data: [DONE]
            """);
        var (pieces, response) = await StreamAsync(sent, new CortexOptions { Provider = "openai", Model = "glm", ApiKey = "k" });
        Assert.Equal(["Let me ", "look."], pieces);
        Assert.Equal("Let me look.", response.Text);
        Assert.Equal(CortexStopReason.ToolUse, response.StopReason);
        Assert.Equal("Baltic", response.ToolCalls.Single().Input.GetProperty("name").GetString());
        Assert.Equal(new CortexUsage(12, 5), response.Usage);
        Assert.Contains("\"stream\":true", sent.Body, StringComparison.Ordinal);
        Assert.Equal("Bearer k", sent.Authorization);
    }

    [Fact]
    public async Task Gemini_streams_text_and_joins_its_pieces()
    {
        var (pieces, response) = await StreamAsync(new Canned("""
            data: {"candidates":[{"content":{"parts":[{"text":"hmm","thought":true}]}}]}
            data: {"candidates":[{"content":{"parts":[{"text":"Good "}]}}]}
            data: {"candidates":[{"content":{"parts":[{"text":"day."}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2}}
            """), new CortexOptions { Provider = "gemini", Model = "g", ApiKey = "k" });
        Assert.Equal(["Good ", "day."], pieces);
        Assert.Equal("Good day.", response.Text);
        Assert.Equal(CortexStopReason.EndTurn, response.StopReason);
        Assert.Equal(new CortexUsage(3, 2), response.Usage);
    }

    [Fact]
    public async Task Ollama_streams_one_document_per_line()
    {
        var (pieces, response) = await StreamAsync(new Canned("""
            {"model":"q","message":{"role":"assistant","content":"Good "},"done":false}
            {"model":"q","message":{"role":"assistant","content":"day."},"done":false}
            {"model":"q","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","prompt_eval_count":3,"eval_count":2}
            """), new CortexOptions { Provider = "ollama", Model = "q" });
        Assert.Equal(["Good ", "day."], pieces);
        Assert.Equal("Good day.", response.Text);
        Assert.Equal(new CortexUsage(3, 2), response.Usage);
    }

    [Fact]
    public async Task Claude_streams_text_and_keeps_its_tool_calls()
    {
        var sent = new Canned("""
            event: message_start
            data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":9,"output_tokens":1}}}

            event: content_block_start
            data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

            event: content_block_delta
            data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Let me "}}

            event: content_block_delta
            data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"look."}}

            event: content_block_stop
            data: {"type":"content_block_stop","index":0}

            event: content_block_start
            data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"find_customer","input":{}}}

            event: content_block_delta
            data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"name\":\"Baltic\"}"}}

            event: content_block_stop
            data: {"type":"content_block_stop","index":1}

            event: message_delta
            data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":20}}

            event: message_stop
            data: {"type":"message_stop"}


            """);
        var options = new CortexOptions { Model = "claude-opus-5-5" };
        var claude = new ClaudeCortex(new global::Anthropic.AnthropicClient { ApiKey = "k", HttpClient = new HttpClient(sent) }, "claude-opus-5-5", options);
        var pieces = new List<string>();
        var response = await claude.StreamAsync(new CortexRequest("Be brief.", [CortexMessage.User("Hi")], [Lookup]), (t, _) => { pieces.Add(t); return ValueTask.CompletedTask; });
        Assert.Equal(["Let me ", "look."], pieces);
        Assert.Equal("Let me look.", response.Text);
        Assert.Equal(CortexStopReason.ToolUse, response.StopReason);
        Assert.Equal("Baltic", response.ToolCalls.Single().Input.GetProperty("name").GetString());
        Assert.Equal(20, response.Usage.OutputTokens);
    }

    [Fact]
    public async Task A_refused_key_an_unknown_model_and_a_cut_answer_are_told_apart()
    {
        var options = new CortexOptions { Provider = "openai", Model = "m", ApiKey = "k" };
        Assert.True((await Assert.ThrowsAsync<CortexUnavailableException>(() => StreamAsync(new Canned("{}", System.Net.HttpStatusCode.Unauthorized), options))).KeyRefused);
        await Assert.ThrowsAsync<CortexRequestException>(() => StreamAsync(new Canned("no such model", System.Net.HttpStatusCode.NotFound), options));
        Assert.False((await Assert.ThrowsAsync<CortexUnavailableException>(() => StreamAsync(new Canned("""data: {"choices":[{"delta":{"content":"Half"}}]}"""), options))).KeyRefused);
    }

    private static async Task<(List<string> Pieces, CortexResponse Response)> StreamAsync(Canned answer, CortexOptions options)
    {
        var services = new ServiceCollection().AddCortex(new ConfigurationBuilder().Build());
        services.AddHttpClient(CortexFactory.HttpClientName).ConfigurePrimaryHttpMessageHandler(() => answer);
        await using var provider = services.BuildServiceProvider();
        var pieces = new List<string>();
        var response = await provider.GetRequiredService<ICortexFactory>().Create(options)
            .StreamAsync(new CortexRequest("Be brief.", [CortexMessage.User("Hi")], [Lookup]), (t, _) => { pieces.Add(t); return ValueTask.CompletedTask; });
        return (pieces, response);
    }

    private sealed class Canned(string content, System.Net.HttpStatusCode status = System.Net.HttpStatusCode.OK) : HttpMessageHandler
    {
        public string Body { get; private set; } = "";

        public string? Authorization { get; private set; }

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Body = await request.Content!.ReadAsStringAsync(cancellationToken);
            Authorization = request.Headers.Authorization?.ToString();
            return new HttpResponseMessage(status) { Content = new StringContent(content, System.Text.Encoding.UTF8, "text/event-stream") };
        }
    }
}
