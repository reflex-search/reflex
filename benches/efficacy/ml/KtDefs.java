// Kotlin definitions, from the Kotlin compiler's own parser (PSI), for ml_keys.py
// (MULTI_LANGUAGE_PLAN.md step 6b). Run as a source file with the compiler on the class
// path: `java -cp KOTLIN_COMPILER_JARS ml/KtDefs.java MODE ...`.
//
//   defs ROOT DIR..      one JSON line per named function with a body under the DIRs:
//                        {file, name, recv, line, end, body, expr_end, mods, annos,
//                        fun_kw, local}.
//                        `line` is the line of its name; `body` the char offset after
//                        `{`, or of the expression of an `= expr` body (then `expr_end`
//                        is the offset after it); `recv` the class or object around it,
//                        else the extension receiver; `mods` its modifier keywords;
//                        `annos` its annotation names; `fun_kw` the offset of `fun`.
//   callers ROOT         stdin: `file<TAB>line<TAB>col` (1-based, as the compiler
//                        prints a warning); stdout: the same with `<TAB>caller` added.
//                        The caller is the named function around the position, or the
//                        named class or object around it (a property initializer, an
//                        `init` block, a constructor), else empty: the rule of
//                        JavaUses.java.
import java.nio.file.*;
import java.util.*;
import java.util.stream.*;
import org.jetbrains.kotlin.cli.jvm.compiler.EnvironmentConfigFiles;
import org.jetbrains.kotlin.cli.jvm.compiler.KotlinCoreEnvironment;
import org.jetbrains.kotlin.com.intellij.openapi.util.Disposer;
import org.jetbrains.kotlin.com.intellij.psi.PsiElement;
import org.jetbrains.kotlin.config.CommonConfigurationKeys;
import org.jetbrains.kotlin.config.CompilerConfiguration;
import org.jetbrains.kotlin.lexer.KtTokens;
import org.jetbrains.kotlin.psi.*;

public class KtDefs {
    static String q(String s) {
        StringBuilder b = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            if (c == '"' || c == '\\') b.append('\\').append(c);
            else if (c < 0x20) b.append(String.format("\\u%04x", (int) c));
            else b.append(c);
        }
        return b.append('"').toString();
    }

    static KtPsiFactory factory;

    static KtFile parse(Path p) throws Exception {
        return factory.createFile(p.getFileName().toString(), Files.readString(p));
    }

    static int lineOf(String text, int offset) {
        int n = 1;
        for (int i = 0; i < offset && i < text.length(); i++) if (text.charAt(i) == '\n') n++;
        return n;
    }

    static String caller(PsiElement e) {
        for (PsiElement p = e; p != null; p = p.getParent()) {
            if (p instanceof KtNamedFunction f && f.getName() != null) return f.getName();
            if (p instanceof KtObjectDeclaration o && o.isObjectLiteral()) continue;
            if (p instanceof KtClassOrObject c && c.getName() != null) return c.getName();
        }
        return null;
    }

    static String recv(KtNamedFunction f) {
        for (PsiElement p = f.getParent(); p != null; p = p.getParent()) {
            if (p instanceof KtNamedFunction) break;
            if (p instanceof KtObjectDeclaration o && o.isObjectLiteral()) break;
            if (p instanceof KtClassOrObject c && c.getName() != null) return c.getName();
        }
        KtTypeReference r = f.getReceiverTypeReference();
        if (r == null) return null;
        String t = r.getText().replaceAll("<.*", "").replace("?", "");
        return t.substring(t.lastIndexOf('.') + 1);
    }

    public static void main(String[] args) throws Exception {
        var disp = Disposer.newDisposable();
        var cfg = new CompilerConfiguration();
        cfg.put(CommonConfigurationKeys.MODULE_NAME, "ktdefs");
        org.jetbrains.kotlin.cli.FrontendConfigurationKeysKt.setExtensionsStorage(
            cfg, new org.jetbrains.kotlin.compiler.plugin.CompilerPluginRegistrar.ExtensionStorage());
        var env = KotlinCoreEnvironment.createForProduction(disp, cfg, EnvironmentConfigFiles.JVM_CONFIG_FILES);
        factory = new KtPsiFactory(env.getProject(), false);
        Path root = Paths.get(args[1]).toAbsolutePath().normalize();
        if (args[0].equals("defs")) {
            List<Path> files = new ArrayList<>();
            for (int i = 2; i < args.length; i++) {
                try (Stream<Path> s = Files.walk(root.resolve(args[i]))) {
                    s.filter(p -> p.toString().endsWith(".kt")).sorted().forEach(files::add);
                }
            }
            for (Path p : files) {
                KtFile kf = parse(p);
                String text = kf.getText();
                String rel = root.relativize(p).toString();
                kf.accept(new KtTreeVisitorVoid() {
                    @Override
                    public void visitNamedFunction(KtNamedFunction f) {
                        super.visitNamedFunction(f);
                        if (f.getName() == null || f.getNameIdentifier() == null || !f.hasBody()) return;
                        KtExpression body = f.getBodyExpression();
                        if (body == null) return;
                        long body0, exprEnd = -1;
                        if (f.hasBlockBody()) {
                            body0 = body.getTextRange().getStartOffset() + 1;
                        } else {
                            body0 = body.getTextRange().getStartOffset();
                            exprEnd = body.getTextRange().getEndOffset();
                        }
                        List<String> mods = new ArrayList<>();
                        KtModifierList ml = f.getModifierList();
                        if (ml != null) {
                            for (var t : KtTokens.MODIFIER_KEYWORDS_ARRAY) {
                                if (ml.hasModifier(t)) mods.add(t.getValue());
                            }
                        }
                        boolean local = f.isLocal();
                        String r = recv(f);
                        String annos = f.getAnnotationEntries().stream()
                            .map(a -> a.getShortName() == null ? "?" : a.getShortName().asString())
                            .map(KtDefs::q).collect(Collectors.joining(","));
                        System.out.println("{\"file\":" + q(rel) + ",\"name\":" + q(f.getName())
                            + ",\"recv\":" + (r == null ? "null" : q(r))
                            + ",\"line\":" + lineOf(text, f.getNameIdentifier().getTextOffset())
                            + ",\"end\":" + lineOf(text, f.getTextRange().getEndOffset())
                            + ",\"body\":" + body0 + ",\"expr_end\":" + exprEnd
                            + ",\"mods\":[" + mods.stream().map(KtDefs::q).collect(Collectors.joining(",")) + "]"
                            + ",\"annos\":[" + annos + "]"
                            + ",\"fun_kw\":" + f.getFunKeyword().getTextOffset()
                            + ",\"local\":" + local + "}");
                    }
                });
            }
        } else if (args[0].equals("callers")) {
            Map<String, KtFile> cache = new HashMap<>();
            Map<String, int[]> starts = new HashMap<>();
            Scanner in = new Scanner(System.in);
            while (in.hasNextLine()) {
                String line = in.nextLine();
                if (line.isEmpty()) continue;
                String[] f = line.split("\t");
                KtFile kf = cache.get(f[0]);
                if (kf == null) {
                    kf = parse(root.resolve(f[0]));
                    cache.put(f[0], kf);
                    String t = kf.getText();
                    List<Integer> ls = new ArrayList<>(List.of(0));
                    for (int i = 0; i < t.length(); i++) if (t.charAt(i) == '\n') ls.add(i + 1);
                    starts.put(f[0], ls.stream().mapToInt(Integer::intValue).toArray());
                }
                int off = starts.get(f[0])[Integer.parseInt(f[1]) - 1] + Integer.parseInt(f[2]) - 1;
                PsiElement e = kf.findElementAt(off);
                String c = e == null ? null : caller(e);
                System.out.println(line + "\t" + (c == null ? "" : c));
            }
        }
        Disposer.dispose(disp);
    }
}
