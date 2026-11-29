<?php
// PHP definitions, tests and uses (MULTI_LANGUAGE_PLAN.md step 6d), for ml_keys.py.
// Run with the corpus' own Composer packages (nikic/php-parser 5, phpstan 2):
//
//   php ml/phpkeys.php defs ROOT DIR..   one JSON line per function or method with a
//                                        body in DIR: {file, name, recv, fqcn, line, end,
//                                        body, mods, overrides, deprecated}. `line` is
//                                        the line of its name, `body` the byte offset
//                                        after `{`; `overrides`: a parent class (not an
//                                        interface) declares the name too.
//   php ml/phpkeys.php tests ROOT DIR..  one JSON line per method of a test class
//                                        (inherited ones too): {id: Class::method, file,
//                                        line} of the class that declares it.
//   php ml/phpkeys.php uses ROOT DIR..   one JSON object: "Class::method" or "fn" ->
//                                        {uses, dispatch}. PHPStan resolves each call
//                                        (ml/php/RfxCallsRule.php); `dispatch` are the
//                                        calls resolved to an interface or parent method
//                                        of that name (a call that may run it). A use is
//                                        {file, line, caller}: the line of the called
//                                        name, the named function around (a closure is
//                                        part of it; none outside a function).
//
// Constructors are left out of `defs`, as in the Java key.
declare(strict_types=1);

[$self, $mode, $root] = [$argv[0], $argv[1], rtrim(realpath($argv[2]), '/')];
$dirs = array_slice($argv, 3);
require $root . '/vendor/autoload.php';

use PhpParser\Node;
use PhpParser\NodeTraverser;
use PhpParser\NodeVisitor\NameResolver;
use PhpParser\ParserFactory;

function rel(string $p): string
{
    global $root;
    return substr(realpath($p), strlen($root) + 1);
}

function php_files(array $dirs): array
{
    global $root;
    $out = [];
    foreach ($dirs as $d) {
        $it = new RecursiveIteratorIterator(new RecursiveDirectoryIterator("$root/$d", FilesystemIterator::SKIP_DOTS));
        foreach ($it as $f) {
            if ($f->isFile() && str_ends_with($f->getFilename(), '.php')) {
                $out[] = $f->getPathname();
            }
        }
    }
    sort($out);
    return $out;
}

/** [file, ClassLike|null, ClassMethod|Function_] for every function in the files. */
function functions(array $files): Generator
{
    $parser = (new ParserFactory())->createForHostVersion();
    foreach ($files as $f) {
        $ast = $parser->parse(file_get_contents($f));
        $t = new NodeTraverser(new NameResolver());
        $ast = $t->traverse($ast);
        $stack = [[null, $ast]];
        while ($stack) {
            [$cls, $nodes] = array_pop($stack);
            foreach ($nodes as $n) {
                if (!$n instanceof Node) {
                    continue;
                }
                if ($n instanceof Node\Stmt\ClassLike && $n->name !== null) {
                    foreach ($n->getMethods() as $m) {
                        yield [$f, $n, $m];
                    }
                    continue;
                }
                if ($n instanceof Node\Stmt\Function_) {
                    yield [$f, null, $n];
                }
                if ($n instanceof Node\Stmt\Namespace_ || $n instanceof Node\Stmt\Declare_ || $n instanceof Node\Stmt\If_) {
                    $stack[] = [$cls, $n->stmts ?? []];
                }
            }
        }
    }
}

function out(array $row): void
{
    echo json_encode($row, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE), "\n";
}

switch ($mode) {
    case 'defs':
        foreach (functions(php_files($dirs)) as [$f, $cls, $fn]) {
            $name = $fn->name->toString();
            if ($fn->stmts === null || strtolower($name) === '__construct') {
                continue;
            }
            $fqcn = $cls ? $cls->namespacedName->toString() : null;
            $mods = [];
            if ($fn instanceof Node\Stmt\ClassMethod) {
                foreach (['static' => $fn->isStatic(), 'abstract' => $fn->isAbstract(), 'private' => $fn->isPrivate(),
                          'protected' => $fn->isProtected(), 'final' => $fn->isFinal()] as $k => $v) {
                    if ($v) {
                        $mods[] = $k;
                    }
                }
            }
            $overrides = false;
            if ($cls instanceof Node\Stmt\Class_ || $cls instanceof Node\Stmt\Enum_) {
                $rc = new ReflectionClass($fqcn);
                for ($p = $rc->getParentClass(); $p; $p = $p->getParentClass()) {
                    if ($p->hasMethod($name) && $p->getMethod($name)->getDeclaringClass()->getName() === $p->getName()) {
                        $overrides = true;
                    }
                }
            }
            $doc = $fn->getDocComment()?->getText() ?? '';
            $dep = str_contains($doc, '@deprecated');
            foreach ($fn->attrGroups as $g) {
                foreach ($g->attrs as $a) {
                    $dep = $dep || in_array($a->name->toString(), ['Deprecated'], true);
                }
            }
            // The byte after the body's `{`: the first `{` after the signature.
            $src = file_get_contents($f);
            $from = ($fn->returnType ?? (end($fn->params) ?: $fn->name))->getEndFilePos() + 1;
            $body = strpos($src, '{', $from) + 1;
            out(['file' => rel($f), 'name' => $name, 'recv' => $cls?->name?->toString(), 'fqcn' => $fqcn,
                 'kind' => $cls ? 'method' : 'function', 'line' => $fn->name->getStartLine(),
                 'end' => $fn->getEndLine(), 'body' => $body, 'mods' => $mods, 'overrides' => $overrides,
                 'deprecated' => $dep]);
        }
        break;

    case 'tests':
        $declared = [];
        $classes = [];
        foreach (functions(php_files($dirs)) as [$f, $cls, $fn]) {
            if ($cls === null) {
                continue;
            }
            $c = $cls->namespacedName->toString();
            $declared["$c::" . $fn->name->toString()] = [rel($f), $fn->name->getStartLine()];
            $classes[$c] = true;
        }
        foreach (array_keys($classes) as $c) {
            if (!class_exists($c)) {
                continue;
            }
            $rc = new ReflectionClass($c);
            if ($rc->isAbstract() || !$rc->isSubclassOf(\PHPUnit\Framework\TestCase::class)) {
                continue;
            }
            foreach ($rc->getMethods(ReflectionMethod::IS_PUBLIC) as $m) {
                $d = $m->getDeclaringClass()->getName() . '::' . $m->getName();
                if (isset($declared[$d])) {
                    out(['id' => "$c::" . $m->getName(), 'file' => $declared[$d][0], 'line' => $declared[$d][1]]);
                }
            }
        }
        break;

    case 'uses':
        $tmp = sys_get_temp_dir() . '/rfx-phpstan-' . getmypid();
        @mkdir($tmp);
        $paths = implode("\n", array_map(fn ($d) => "    - $root/$d", $dirs));
        $rule = __DIR__ . '/php/RfxCallsRule.php';
        file_put_contents("$tmp/rfx.neon", <<<NEON
            parameters:
              level: 0
              tmpDir: $tmp/cache
              paths:
            $paths
            rules:
              - RfxKeys\\RfxCallsRule

            NEON);
        $cmd = [PHP_BINARY, "$root/vendor/bin/phpstan", 'analyse', '-c', "$tmp/rfx.neon", '--no-progress',
                '--error-format=json', '--memory-limit=6G', '--no-interaction', "--autoload-file=$rule"];
        $p = proc_open($cmd, [1 => ['pipe', 'w'], 2 => ['file', "$tmp/stderr", 'w']], $pipes, $root);
        $json = stream_get_contents($pipes[1]);
        proc_close($p);
        $res = json_decode($json, true);
        if (!is_array($res)) {
            fwrite(STDERR, "phpstan gave no JSON:\n" . substr($json, 0, 2000) . file_get_contents("$tmp/stderr"));
            exit(1);
        }
        // Each class's proper ancestors (parents and interfaces), for `dispatch`.
        $ancestors = function (string $c): array {
            if (!class_exists($c) && !interface_exists($c) && !enum_exists($c)) {
                return [];
            }
            return array_values(array_unique([...class_parents($c), ...class_implements($c)]));
        };
        $calls = [];
        foreach ($res['files'] ?? [] as $file => $f) {
            foreach ($f['messages'] as $m) {
                if (($m['identifier'] ?? '') !== 'rfx.call') {
                    continue;
                }
                $row = json_decode($m['message'], true);
                foreach ($row['targets'] as $t) {
                    $calls[strtolower($t)][] = ['file' => rel($file), 'line' => $m['line'], 'caller' => $row['caller']];
                }
            }
        }
        $outp = [];
        foreach (functions(php_files($dirs)) as [$f, $cls, $fn]) {
            $name = $fn->name->toString();
            $key = $cls ? $cls->namespacedName->toString() . '::' . $name : $fn->namespacedName->toString();
            $uses = $calls[strtolower($key)] ?? [];
            $dispatch = [];
            if ($cls) {
                foreach ($ancestors($cls->namespacedName->toString()) as $a) {
                    array_push($dispatch, ...($calls[strtolower("$a::$name")] ?? []));
                }
            }
            $outp[rel($f) . ':' . $fn->name->getStartLine()] = ['key' => $key, 'uses' => $uses, 'dispatch' => $dispatch];
        }
        if (!empty($res['errors'])) {
            fwrite(STDERR, 'phpstan errors: ' . json_encode(array_slice($res['errors'], 0, 5)) . "\n");
        }
        echo json_encode($outp, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE), "\n";
        break;

    default:
        fwrite(STDERR, "usage: $self defs|tests|uses ROOT DIR..\n");
        exit(2);
}
