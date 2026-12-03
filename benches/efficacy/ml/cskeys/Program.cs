// CsKeys: the compiler side of the C# keys (step 6c of .context/MULTI_LANGUAGE_PLAN.md).
// Roslyn reads each project's own MSBuild inputs (sources, references, defines, the
// signing key, the corpus's source generators): never Reflex's grammar.
//
//   defs  TREE LIB TEST   every method declared in LIB's sources: one JSON object per line
//   uses  TREE LIB TEST   one JSON object: "file:line" of each method -> {uses, dispatch}
//   tests TREE LIB TEST   every xUnit test method (a [Fact] or a [Theory]): one per line
//
// LIB and TEST are project files relative to TREE. A use is a name the compiler binds
// to the method (a call, a method group); `dispatch` are the names bound to an
// interface member or a base method that the method implements or overrides (a call
// on the interface may run it: don't-care for a scorer, as Java's `dispatch_sites`).
// Uses inside other methods of the list count: a compiler key, not an [Obsolete] trick
// (C# reports no obsolete use inside an obsolete member).
using System.Diagnostics;
using System.Reflection;
using System.Runtime.Loader;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Text;

if (args.Length != 4)
{
    Console.Error.WriteLine("usage: CsKeys defs|uses|tests TREE LIB TEST");
    return 2;
}
var (cmd, tree) = (args[0], Path.GetFullPath(args[1]));
var lib = Project.Load(tree, args[2]);
var test = Project.Load(tree, args[3]);
var libComp = lib.Compilation(tree, []);
var testComp = test.Compilation(tree, [libComp.ToMetadataReference()]);
var outw = new StreamWriter(Console.OpenStandardOutput(), new UTF8Encoding(false)) { AutoFlush = false };

bool Ours(SyntaxTree t) =>
    t.FilePath.StartsWith(tree + "/") && !t.FilePath.Contains("/obj/") && !t.FilePath.Contains("/bin/");
string Rel(string p) => Path.GetRelativePath(tree, p);
int Line(SyntaxToken tok) => tok.GetLocation().GetLineSpan().StartLinePosition.Line + 1;

var defs = new List<(IMethodSymbol sym, MethodDeclarationSyntax node, string key)>();
foreach (var t in libComp.SyntaxTrees.Where(Ours))
{
    var model = libComp.GetSemanticModel(t);
    foreach (var m in t.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>())
    {
        if (model.GetDeclaredSymbol(m) is not IMethodSymbol s)
            continue;
        defs.Add((s, m, $"{Rel(t.FilePath)}:{Line(m.Identifier)}"));
    }
}

switch (cmd)
{
    case "defs":
        foreach (var (s, m, key) in defs)
        {
            var mods = m.Modifiers.Select(x => x.Text).ToList();
            if (m.ExplicitInterfaceSpecifier != null)
                mods.Add("explicit");
            if (Bases(s).Any(b => b.ContainingType.TypeKind == TypeKind.Interface))
                mods.Add("iface");
            if (s.IsExtensionMethod)
                mods.Add("extension");
            var o = new JsonObject
            {
                ["name"] = s.Name,
                ["file"] = Rel(m.SyntaxTree.FilePath),
                ["line"] = Line(m.Identifier),
                ["recv"] = s.ContainingType.Name,
                ["type"] = MetadataName(s.ContainingType),
                ["type_kind"] = s.ContainingType.TypeKind.ToString(),
                ["mods"] = new JsonArray(mods.Select(x => (JsonNode)x!).ToArray()),
                ["arity"] = s.Arity,
                ["params"] = s.Parameters.Length,
                ["obsolete"] = s.GetAttributes().Any(a => a.AttributeClass?.Name == "ObsoleteAttribute"),
                // The marker goes after the body's `{`, or replaces `=> expr;` with a block.
                ["body"] = m.Body?.OpenBraceToken.Span.End ?? -1,
                ["arrow"] = m.ExpressionBody is { } eb ? new JsonArray(eb.SpanStart, m.SemicolonToken.Span.End) : null,
                ["expr"] = m.ExpressionBody is { } e2 ? new JsonArray(e2.Expression.SpanStart, e2.Expression.Span.End) : null,
                ["value"] = ReturnsValue(s),
                ["docid"] = s.GetDocumentationCommentId(),
            };
            outw.WriteLine(o.ToJsonString());
        }
        break;
    case "uses":
    {
        var byId = new Dictionary<string, string>();
        var byBase = new Dictionary<string, List<string>>();
        foreach (var (s, _, key) in defs)
        {
            if (s.GetDocumentationCommentId() is { } id)
                byId[id] = key;
            foreach (var b in Bases(s))
                if (b.GetDocumentationCommentId() is { } bid)
                {
                    if (!byBase.TryGetValue(bid, out var l))
                        byBase[bid] = l = [];
                    l.Add(key);
                }
        }
        var res = new JsonObject();
        JsonArray Slot(string key, string which)
        {
            if (res[key] is not JsonObject o)
                res[key] = o = new JsonObject { ["uses"] = new JsonArray(), ["dispatch"] = new JsonArray() };
            return (JsonArray)o[which]!;
        }
        foreach (var comp in new[] { libComp, testComp })
            foreach (var t in comp.SyntaxTrees.Where(Ours))
            {
                var model = comp.GetSemanticModel(t);
                foreach (var n in t.GetRoot().DescendantNodes().OfType<SimpleNameSyntax>())
                {
                    var info = model.GetSymbolInfo(n);
                    var sym = info.Symbol;
                    if (sym == null && info.CandidateReason == CandidateReason.Inaccessible && info.CandidateSymbols.Length == 1)
                        sym = info.CandidateSymbols[0];
                    if (sym is not IMethodSymbol ms)
                        continue;
                    ms = (ms.ReducedFrom ?? ms).OriginalDefinition;
                    if (ms.GetDocumentationCommentId() is not { } id)
                        continue;
                    var row = new JsonObject
                    {
                        ["file"] = Rel(t.FilePath),
                        ["line"] = Line(n.Identifier),
                        ["caller"] = Caller(n),
                    };
                    if (byId.TryGetValue(id, out var key))
                        Slot(key, "uses").Add(row);
                    if (byBase.TryGetValue(id, out var keys))
                        foreach (var k in keys)
                            Slot(k, "dispatch").Add(row.DeepClone());
                }
            }
        outw.WriteLine(res.ToJsonString());
        break;
    }
    case "tests":
        foreach (var t in testComp.SyntaxTrees.Where(Ours))
        {
            var model = testComp.GetSemanticModel(t);
            foreach (var m in t.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>())
            {
                if (model.GetDeclaredSymbol(m) is not IMethodSymbol s || !s.GetAttributes().Any(a => IsFact(a.AttributeClass)))
                    continue;
                var o = new JsonObject
                {
                    ["id"] = MetadataName(s.ContainingType) + "#" + s.Name,
                    ["file"] = Rel(t.FilePath),
                    ["line"] = Line(m.Identifier),
                };
                outw.WriteLine(o.ToJsonString());
            }
        }
        break;
    default:
        Console.Error.WriteLine($"unknown command {cmd}");
        return 2;
}
outw.Flush();
return 0;

// The interface members and base methods `s` implements or overrides.
static IEnumerable<IMethodSymbol> Bases(IMethodSymbol s)
{
    for (var o = s.OverriddenMethod; o != null; o = o.OverriddenMethod)
        yield return o.OriginalDefinition;
    foreach (var e in s.ExplicitInterfaceImplementations)
        yield return e.OriginalDefinition;
    var ty = s.ContainingType;
    foreach (var i in ty.AllInterfaces)
        foreach (var im in i.GetMembers(s.Name).OfType<IMethodSymbol>())
            if (SymbolEqualityComparer.Default.Equals(ty.FindImplementationForInterfaceMember(im)?.OriginalDefinition, s))
                yield return im.OriginalDefinition;
}

// A body block may `return expr;`: not void, and not `async Task` / `async ValueTask`.
static bool ReturnsValue(IMethodSymbol s)
{
    if (s.ReturnsVoid)
        return false;
    if (s.IsAsync && s.ReturnType is INamedTypeSymbol { Arity: 0 } r
        && r.Name is "Task" or "ValueTask" && r.ContainingNamespace.ToDisplayString() == "System.Threading.Tasks")
        return false;
    return true;
}

static bool IsFact(INamedTypeSymbol? a)
{
    for (; a != null; a = a.BaseType)
        if (a.Name == "FactAttribute" && a.ContainingNamespace.ToDisplayString() == "Xunit")
            return true;
    return false;
}

// Reflection's name: `Ns.Outer+Inner`, generic arity as `1.
static string MetadataName(INamedTypeSymbol t)
{
    var parts = new List<string>();
    for (var c = t; c != null; c = c.ContainingType)
        parts.Insert(0, c.MetadataName);
    var ns = t.ContainingNamespace.IsGlobalNamespace ? "" : t.ContainingNamespace.ToDisplayString() + ".";
    return ns + string.Join("+", parts);
}

// The named function around a use: a method, local function, constructor (its type's
// name), property / indexer / event accessor (its member's name), operator; else the
// named type (a field initializer).
static string? Caller(SyntaxNode n)
{
    for (var a = n.Parent; a != null; a = a.Parent)
        switch (a)
        {
            case LocalFunctionStatementSyntax l: return l.Identifier.Text;
            case MethodDeclarationSyntax m: return m.Identifier.Text;
            case ConstructorDeclarationSyntax c: return c.Identifier.Text;
            case DestructorDeclarationSyntax d: return d.Identifier.Text;
            case PropertyDeclarationSyntax p: return p.Identifier.Text;
            case EventDeclarationSyntax e: return e.Identifier.Text;
            case IndexerDeclarationSyntax: return "this";
            case OperatorDeclarationSyntax o: return "operator " + o.OperatorToken.Text;
            case ConversionOperatorDeclarationSyntax cv: return "operator " + cv.Type;
            case BaseTypeDeclarationSyntax bt: return bt.Identifier.Text;
        }
    return null;
}

sealed record Project(string Dir, string[] Compile, string[] Refs, string[] ProjectRefs, string[] Analyzers,
                      string[] Defines, string LangVersion, bool Nullable, bool Unsafe, string? KeyFile, string Name)
{
    public static Project Load(string tree, string rel)
    {
        var path = Path.Combine(tree, rel);
        var dotnet = Environment.GetEnvironmentVariable("DOTNET") ?? "dotnet";
        var psi = new ProcessStartInfo(dotnet, [
            "msbuild", path, "-p:TargetFramework=net10.0", "-t:Build", "-nologo",
            "-getItem:Compile", "-getItem:ReferencePath", "-getItem:Analyzer",
            "-getProperty:DefineConstants", "-getProperty:LangVersion", "-getProperty:Nullable",
            "-getProperty:AllowUnsafeBlocks", "-getProperty:SignAssembly", "-getProperty:AssemblyOriginatorKeyFile",
            "-getProperty:AssemblyName"])
        { RedirectStandardOutput = true, RedirectStandardError = true };
        using var p = Process.Start(psi)!;
        var text = p.StandardOutput.ReadToEnd();
        p.WaitForExit();
        if (p.ExitCode != 0)
            throw new Exception($"msbuild {rel} failed:\n{text[^Math.Min(4000, text.Length)..]}");
        var j = JsonNode.Parse(text[text.IndexOf('{')..])!;
        var dir = Path.GetDirectoryName(path)!;
        string Full(string x) => Path.GetFullPath(Path.Combine(dir, x));
        IEnumerable<JsonNode> Items(string k) => j["Items"]![k]!.AsArray().Select(x => x!);
        string Prop(string k) => j["Properties"]![k]?.GetValue<string>() ?? "";
        var refs = Items("ReferencePath").ToList();
        bool IsProj(JsonNode x) => x["ReferenceSourceTarget"]?.GetValue<string>() == "ProjectReference";
        var key = Prop("SignAssembly").Equals("true", StringComparison.OrdinalIgnoreCase) && Prop("AssemblyOriginatorKeyFile") != ""
            ? Full(Prop("AssemblyOriginatorKeyFile")) : null;
        return new Project(dir,
            Items("Compile").Select(x => Full(x["Identity"]!.GetValue<string>())).ToArray(),
            refs.Where(x => !IsProj(x)).Select(x => x["FullPath"]!.GetValue<string>()).ToArray(),
            refs.Where(IsProj).Select(x => x["FullPath"]!.GetValue<string>()).ToArray(),
            Items("Analyzer").Select(x => x["FullPath"]!.GetValue<string>()).ToArray(),
            Prop("DefineConstants").Split(';', StringSplitOptions.RemoveEmptyEntries),
            Prop("LangVersion"), Prop("Nullable") == "enable", Prop("AllowUnsafeBlocks") == "true", key, Prop("AssemblyName"));
    }

    // `extra`: the compilations of the project references (their source symbols, so that
    // a use in the tests binds to the very method the library declares).
    public CSharpCompilation Compilation(string tree, MetadataReference[] extra)
    {
        LanguageVersionFacts.TryParse(LangVersion, out var lv);
        var po = new CSharpParseOptions(lv == LanguageVersion.Default ? LanguageVersion.Latest : lv,
                                        preprocessorSymbols: Defines);
        var trees = Compile.Select(f =>
        {
            using var s = File.OpenRead(f);
            return CSharpSyntaxTree.ParseText(SourceText.From(s), po, f);
        }).ToList();
        var refs = Refs.Select(r => (MetadataReference)MetadataReference.CreateFromFile(r)).ToList();
        if (extra.Length == 0)
            refs.AddRange(ProjectRefs.Select(r => MetadataReference.CreateFromFile(r)));
        refs.AddRange(extra);
        var opts = new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary,
            nullableContextOptions: Nullable ? NullableContextOptions.Enable : NullableContextOptions.Disable,
            allowUnsafe: Unsafe, cryptoKeyFile: KeyFile,
            strongNameProvider: KeyFile != null ? new DesktopStrongNameProvider() : null);
        CSharpCompilation comp = CSharpCompilation.Create(Name, trees, refs, opts);
        // The corpus's own generators only (`YamlDotNet.Analyzers.StaticGenerator`): the
        // SDK's generators are built for its compiler, not this one.
        var gens = Analyzers.Where(a => a.StartsWith(tree + "/"))
            .SelectMany(a => new AnalyzerFileReference(a, new Loader()).GetGenerators(LanguageNames.CSharp))
            .ToList();
        if (gens.Count > 0)
        {
            CSharpGeneratorDriver.Create(gens.ToArray()).WithUpdatedParseOptions(po)
                .RunGeneratorsAndUpdateCompilation(comp, out var c2, out _);
            comp = (CSharpCompilation)c2;
        }
        var errs = comp.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error).ToList();
        if (errs.Count > 0)
        {
            Console.Error.WriteLine($"{Name}: {errs.Count} compile errors; first: {string.Join("\n", errs.Take(5))}");
        }
        return comp;
    }
}

sealed class Loader : IAnalyzerAssemblyLoader
{
    public void AddDependencyLocation(string fullPath) { }
    public Assembly LoadFromPath(string fullPath) => AssemblyLoadContext.Default.LoadFromAssemblyPath(fullPath);
}
