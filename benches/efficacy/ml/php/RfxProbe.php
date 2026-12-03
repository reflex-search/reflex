<?php
// A PHPUnit 10+ extension for ml_keys.py (step 6d): it puts the running test's
// `Class::method` in $GLOBALS['__rfx_test'] from the start of its preparation (its
// setUp counts for it) to its end. A data set counts as its method. Code that runs
// outside a test (a data provider, setUpBeforeClass) names no test.
declare(strict_types=1);

namespace RfxKeys;

use PHPUnit\Event\Code\TestMethod;
use PHPUnit\Event\Test\Finished;
use PHPUnit\Event\Test\FinishedSubscriber;
use PHPUnit\Event\Test\PreparationStarted;
use PHPUnit\Event\Test\PreparationStartedSubscriber;
use PHPUnit\Runner\Extension\Extension;
use PHPUnit\Runner\Extension\Facade;
use PHPUnit\Runner\Extension\ParameterCollection;
use PHPUnit\TextUI\Configuration\Configuration;

final class RfxProbeExtension implements Extension
{
    public function bootstrap(Configuration $configuration, Facade $facade, ParameterCollection $parameters): void
    {
        $facade->registerSubscribers(
            new class implements PreparationStartedSubscriber {
                public function notify(PreparationStarted $event): void
                {
                    $t = $event->test();
                    $GLOBALS['__rfx_test'] = $t instanceof TestMethod ? $t->className() . '::' . $t->methodName() : null;
                }
            },
            new class implements FinishedSubscriber {
                public function notify(Finished $event): void
                {
                    $GLOBALS['__rfx_test'] = null;
                }
            },
        );
    }
}
