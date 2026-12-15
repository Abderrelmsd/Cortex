namespace Cortex;

/// <summary>Builds a model to talk to from options known only at run time, for example a customer's own provider and key.</summary>
public interface ICortexFactory
{
    /// <summary>Keep the result and reuse it: it holds connections.</summary>
    ICortex Create(CortexOptions options);
}
