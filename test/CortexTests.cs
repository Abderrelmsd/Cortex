using System.Text.Json;
using System.Text.Json.Nodes;
using Anthropic.Models.Messages;
using Cortex.Anthropic;
using Cortex.Ollama;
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
    [InlineData(null, null, "anthropic.claude-opus-5-5")]
    [InlineData("anthropic", null, "claude-opus-5-5")]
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
}
