// Java definitions and their uses, from javac (MULTI_LANGUAGE_PLAN.md step 6), for
// ml_keys.py. Run as a source file: `java ml/JavaUses.java MODE ...`.
//
//   defs ROOT SCOPE                 one JSON line per method with a body in SCOPE:
//                                   {file, name, recv, line, end, body}; `line` is the
//                                   line of its name, `body` the char offset after `{`.
//   uses ROOT SCOPE CLASSPATH DIR.. one JSON line per method of SCOPE: {file, line, uses,
//                                   dispatch_uses}. `uses` are the calls and method
//                                   references javac resolves to it; `dispatch_uses` the
//                                   ones resolved to a method it overrides (a call on a
//                                   base type, which may run it). Each use is {file,
//                                   line, caller}: the line of the method's name at the
//                                   call, the method (or class, in an initializer) around.
//
// Constructors, methods of anonymous classes and methods without a body are left out.
import com.sun.source.tree.*;
import com.sun.source.util.*;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import java.util.stream.*;
import javax.lang.model.element.*;
import javax.lang.model.util.Elements;
import javax.tools.*;

public class JavaUses {
    record Def(String file, String name, String recv, long line, long end, long body, ExecutableElement el) {}

    static String q(String s) {
        StringBuilder b = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"' -> b.append("\\\"");
                case '\\' -> b.append("\\\\");
                case '\n' -> b.append("\\n");
                default -> {
                    if (c < 0x20) b.append(String.format("\\u%04x", (int) c));
                    else b.append(c);
                }
            }
        }
        return b.append('"').toString();
    }

    static List<Path> javaFiles(Path dir) throws IOException {
        try (Stream<Path> s = Files.walk(dir)) {
            return s.filter(p -> p.toString().endsWith(".java") && !p.getFileName().toString().equals("module-info.java"))
                    .sorted().collect(Collectors.toList());
        }
    }

    public static void main(String[] a) throws Exception {
        String mode = a[0];
        Path root = Paths.get(a[1]).toAbsolutePath().normalize();
        Path scope = root.resolve(a[2]).normalize();
        String cp = mode.equals("uses") ? a[3] : "";
        List<Path> files = new ArrayList<>(javaFiles(scope));
        if (mode.equals("uses")) {
            for (int i = 4; i < a.length; i++) {
                Path d = root.resolve(a[i]).normalize();
                if (!d.equals(scope)) files.addAll(javaFiles(d));
            }
        }
        JavaCompiler jc = ToolProvider.getSystemJavaCompiler();
        StandardJavaFileManager fm = jc.getStandardFileManager(null, null, null);
        List<String> opts = new ArrayList<>(List.of("-proc:none", "-Xlint:none", "-nowarn"));
        if (!cp.isEmpty()) opts.addAll(List.of("-cp", cp));
        DiagnosticCollector<JavaFileObject> diags = new DiagnosticCollector<>();
        JavacTask task = (JavacTask) jc.getTask(null, fm, diags, opts, null, fm.getJavaFileObjectsFromPaths(files));
        List<CompilationUnitTree> units = new ArrayList<>();
        task.parse().forEach(units::add);
        if (mode.equals("uses")) task.analyze();
        Trees trees = Trees.instance(task);
        SourcePositions pos = trees.getSourcePositions();
        Elements elements = task.getElements();

        // Definitions in the scope.
        List<Def> defs = new ArrayList<>();
        Map<Element, Def> byEl = new HashMap<>();
        for (CompilationUnitTree cu : units) {
            Path p = Paths.get(cu.getSourceFile().toUri()).normalize();
            if (!p.startsWith(scope)) continue;
            String rel = root.relativize(p).toString();
            String src = cu.getSourceFile().getCharContent(true).toString();
            LineMap lm = cu.getLineMap();
            new TreePathScanner<Void, Void>() {
                @Override
                public Void visitMethod(MethodTree m, Void v) {
                    TreePath path = getCurrentPath();
                    Tree parent = path.getParentPath().getLeaf();
                    String name = m.getName().toString();
                    boolean named = parent instanceof ClassTree c && !c.getSimpleName().isEmpty();
                    if (m.getBody() != null && named && !name.equals("<init>")) {
                        long start = pos.getStartPosition(cu, m);
                        long nameAt = start;
                        // The name: the first `name(` after the return type.
                        long from = m.getReturnType() != null ? pos.getEndPosition(cu, m.getReturnType()) : start;
                        java.util.regex.Matcher mt = java.util.regex.Pattern
                                .compile("\\b" + java.util.regex.Pattern.quote(name) + "\\s*\\(").matcher(src);
                        if (mt.find((int) Math.max(from, start))) nameAt = mt.start();
                        long bodyAt = pos.getStartPosition(cu, m.getBody()) + 1;
                        Element el = trees.getElement(path);
                        Def d = new Def(rel, name, ((ClassTree) parent).getSimpleName().toString(),
                                lm.getLineNumber(nameAt), lm.getLineNumber(pos.getEndPosition(cu, m)), bodyAt,
                                el instanceof ExecutableElement e ? e : null);
                        defs.add(d);
                        if (d.el() != null) byEl.put(d.el(), d);
                    }
                    return super.visitMethod(m, v);
                }
            }.scan(cu, null);
        }
        if (mode.equals("defs")) {
            for (Def d : defs) {
                System.out.println("{\"file\":" + q(d.file()) + ",\"name\":" + q(d.name()) + ",\"recv\":" + q(d.recv())
                        + ",\"line\":" + d.line() + ",\"end\":" + d.end() + ",\"body\":" + d.body() + "}");
            }
            return;
        }

        // What each definition overrides (all the way up), for `dispatch_uses`.
        Map<Def, Set<Element>> overridden = new HashMap<>();
        for (Def d : defs) {
            Set<Element> up = new HashSet<>();
            if (d.el() != null) {
                TypeElement owner = (TypeElement) d.el().getEnclosingElement();
                Deque<TypeElement> todo = new ArrayDeque<>();
                Set<TypeElement> seen = new HashSet<>();
                todo.add(owner);
                while (!todo.isEmpty()) {
                    TypeElement t = todo.pop();
                    if (!seen.add(t)) continue;
                    List<javax.lang.model.type.TypeMirror> sup = new ArrayList<>(t.getInterfaces());
                    sup.add(t.getSuperclass());
                    for (var tm : sup) {
                        if (task.getTypes().asElement(tm) instanceof TypeElement st) {
                            todo.add(st);
                            for (Element e : st.getEnclosedElements()) {
                                if (e instanceof ExecutableElement ee && elements.overrides(d.el(), ee, owner)) up.add(ee);
                            }
                        }
                    }
                }
            }
            overridden.put(d, up);
        }
        Map<Element, List<Def>> overriders = new HashMap<>();
        overridden.forEach((d, ups) -> ups.forEach(u -> overriders.computeIfAbsent(u, k -> new ArrayList<>()).add(d)));

        Map<Def, List<String>> uses = new LinkedHashMap<>();
        Map<Def, List<String>> dispatch = new LinkedHashMap<>();
        for (Def d : defs) {
            uses.put(d, new ArrayList<>());
            dispatch.put(d, new ArrayList<>());
        }
        for (CompilationUnitTree cu : units) {
            Path p = Paths.get(cu.getSourceFile().toUri()).normalize();
            String rel = root.relativize(p).toString();
            LineMap lm = cu.getLineMap();
            new TreePathScanner<Void, Void>() {
                String caller() {
                    for (TreePath t = getCurrentPath(); t != null; t = t.getParentPath()) {
                        if (t.getLeaf() instanceof MethodTree m) {
                            String n = m.getName().toString();
                            if (n.equals("<init>")) {
                                Tree up = t.getParentPath().getLeaf();
                                return up instanceof ClassTree c ? c.getSimpleName().toString() : null;
                            }
                            return n;
                        }
                        if (t.getLeaf() instanceof ClassTree c && !c.getSimpleName().isEmpty()) {
                            return c.getSimpleName().toString();
                        }
                    }
                    return null;
                }

                void use(Element el, Tree at, String name) {
                    if (el == null) return;
                    long end = pos.getEndPosition(cu, at);
                    long line = lm.getLineNumber(Math.max(pos.getStartPosition(cu, at), end - name.length()));
                    String c = caller();
                    String row = "{\"file\":" + q(rel) + ",\"line\":" + line + ",\"caller\":" + (c == null ? "null" : q(c)) + "}";
                    Def d = byEl.get(el);
                    if (d != null) uses.get(d).add(row);
                    for (Def o : overriders.getOrDefault(el, List.of())) dispatch.get(o).add(row);
                }

                @Override
                public Void visitMethodInvocation(MethodInvocationTree t, Void v) {
                    ExpressionTree sel = t.getMethodSelect();
                    String name = sel instanceof MemberSelectTree ms ? ms.getIdentifier().toString()
                            : sel instanceof IdentifierTree id ? id.getName().toString() : "";
                    use(trees.getElement(new TreePath(getCurrentPath(), sel)), sel, name);
                    return super.visitMethodInvocation(t, v);
                }

                @Override
                public Void visitMemberReference(MemberReferenceTree t, Void v) {
                    use(trees.getElement(getCurrentPath()), t, t.getName().toString());
                    return super.visitMemberReference(t, v);
                }
            }.scan(cu, null);
        }
        for (Def d : defs) {
            System.out.println("{\"file\":" + q(d.file()) + ",\"line\":" + d.line() + ",\"uses\":["
                    + String.join(",", uses.get(d)) + "],\"dispatch_uses\":[" + String.join(",", dispatch.get(d)) + "]}");
        }
        long errors = diags.getDiagnostics().stream().filter(x -> x.getKind() == Diagnostic.Kind.ERROR).count();
        if (errors > 0) System.err.println(errors + " javac errors; first: " + diags.getDiagnostics().get(0));
    }
}
