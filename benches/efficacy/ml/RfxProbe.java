// Names the running JUnit 5 test for ml_keys.py's Java marker: `Class#method` of the
// method that declares the test, in the system property `rfx.test`, from before the
// test's `@BeforeEach` methods to after its `@AfterEach` ones. Auto-detected (the key
// work copy's junit-platform.properties and META-INF/services name it).
package rfxprobe;

import org.junit.jupiter.api.extension.AfterEachCallback;
import org.junit.jupiter.api.extension.BeforeEachCallback;
import org.junit.jupiter.api.extension.ExtensionContext;

public class RfxProbe implements BeforeEachCallback, AfterEachCallback {
    @Override
    public void beforeEach(ExtensionContext c) {
        java.lang.reflect.Method m = c.getRequiredTestMethod();
        System.setProperty("rfx.test", m.getDeclaringClass().getName() + "#" + m.getName());
    }

    @Override
    public void afterEach(ExtensionContext c) {
        System.clearProperty("rfx.test");
    }
}
