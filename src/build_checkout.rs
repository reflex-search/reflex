//! The build being tested came from this checkout.
//!
//! Checkouts that share one cargo target folder (one `CARGO_TARGET_DIR` for every
//! worktree) share its outputs. Cargo rebuilds a unit only when a file it watches is
//! newer than the unit's last build, so a checkout whose files are older than another
//! checkout's last build reuses that build: its compiled code, its `build.rs` values
//! (`CACHE_SCHEMA_HASH`, `REFLEX_GIT_SHA`) and the embedded `pulse-template/`. Nothing
//! warns. An edit dated in the past was not compiled (cargo 1.100.1, 2026-12-13), and
//! cargo tracks neither `rerun-if-env-changed=CARGO_MANIFEST_DIR` nor
//! `env!("CARGO_MANIFEST_DIR")`, so the repo cannot force the rebuild. This test makes
//! the reuse fail loudly instead.

#[cfg(test)]
mod tests {
    /// What to do when a build came from another checkout.
    const FIX: &str = "cargo reused another checkout's build, because this checkout's \
                       files are older. Run `touch build.rs src/lib.rs` and test again, \
                       or give each checkout its own CARGO_TARGET_DIR";

    #[test]
    fn the_build_comes_from_the_checkout_that_runs_it() {
        // Cargo sets it for the test run: the checkout `cargo test` runs in.
        #[expect(
            clippy::disallowed_methods,
            reason = "the test harness reads the checkout Cargo runs it in"
        )]
        let Some(here) = std::env::var_os("CARGO_MANIFEST_DIR") else {
            return; // Not run by cargo: nothing to compare.
        };
        let here = here.to_string_lossy();
        assert_eq!(
            env!("CARGO_MANIFEST_DIR"),
            here,
            "the code was compiled in another checkout: {FIX}"
        );
        assert_eq!(
            env!("REFLEX_BUILD_SCRIPT_ROOT"),
            here,
            "build.rs ran in another checkout: {FIX}"
        );
    }
}
