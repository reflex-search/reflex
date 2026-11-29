<?php
// A PHPStan rule for ml/phpkeys.php: one `rfx.call` error per call PHPStan resolves,
// carrying {targets: ["Class::method" | "fn"], caller} as JSON. `targets` names the
// class that declares each method the receiver type can mean (a union names several).
declare(strict_types=1);

namespace RfxKeys;

use PhpParser\Node;
use PHPStan\Analyser\Scope;
use PHPStan\Reflection\ReflectionProvider;
use PHPStan\Rules\Rule;
use PHPStan\Rules\RuleErrorBuilder;
use PHPStan\Type\ObjectType;
use PHPStan\Type\Type;
use PHPStan\Type\TypeCombinator;
use PHPStan\Type\UnionType;

/** @implements Rule<Node\Expr> */
final class RfxCallsRule implements Rule
{
    public function __construct(private ReflectionProvider $rp)
    {
    }

    public function getNodeType(): string
    {
        return Node\Expr::class;
    }

    public function processNode(Node $node, Scope $scope): array
    {
        $targets = [];
        if (($node instanceof Node\Expr\MethodCall || $node instanceof Node\Expr\NullsafeMethodCall)
            && $node->name instanceof Node\Identifier) {
            $targets = $this->methods($scope->getType($node->var), $node->name->toString(), $scope);
        } elseif ($node instanceof Node\Expr\StaticCall && $node->name instanceof Node\Identifier) {
            $type = $node->class instanceof Node\Name
                ? new ObjectType($scope->resolveName($node->class))
                : $scope->getType($node->class)->getObjectTypeOrClassStringObjectType();
            $targets = $this->methods($type, $node->name->toString(), $scope);
        } elseif ($node instanceof Node\Expr\FuncCall && $node->name instanceof Node\Name) {
            if ($this->rp->hasFunction($node->name, $scope)) {
                $f = $this->rp->getFunction($node->name, $scope);
                if (!$f->isBuiltin()) {
                    $targets = [$f->getName()];
                }
            }
        } else {
            return [];
        }
        if (!$targets) {
            return [];
        }
        $fn = $scope->getFunction();
        $msg = json_encode(['targets' => array_values(array_unique($targets)), 'caller' => $fn?->getName()]);
        return [RuleErrorBuilder::message($msg)->identifier('rfx.call')->line($node->name->getStartLine())->build()];
    }

    /** @return list<string> */
    private function methods(Type $type, string $name, Scope $scope): array
    {
        // `?Foo` and `Foo|Bar|false`: each object member (a union with a non-object
        // member gives no class reflections as a whole).
        $type = TypeCombinator::removeNull($type);
        $crs = [];
        foreach ($type instanceof UnionType ? $type->getTypes() : [$type] as $t) {
            array_push($crs, ...$t->getObjectClassReflections());
        }
        $out = [];
        foreach ($crs as $cr) {
            if (!$cr->hasNativeMethod($name)) {
                continue;
            }
            $m = $cr->getNativeMethod($name);
            $out[] = $m->getDeclaringClass()->getName() . '::' . $m->getName();
        }
        return $out;
    }
}
