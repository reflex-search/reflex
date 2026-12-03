//! The test runner of the Zig tests key (ml_keys.py, step 6h of
//! .context/MULTI_LANGUAGE_PLAN.md). ml_keys.py writes
//! `if (!@inComptime()) @import("root").rfx_hit(@src());` right after the `{` of every
//! function and test body in a copy of the corpus (no line moves), and builds its tests
//! with this file as the runner (the root, so `@import("root")` is this file).
//!
//! It runs the tests one at a time, as Zig's own runner does (lib/compiler/test_runner.zig,
//! terminal mode). Each probe site is its own instantiation of `rfx_hit` (`src` is
//! comptime), with its own `last`: the first time a test reaches it, one line goes to
//! `rfx-marks.txt` in the working directory:
//!
//!   T <index> <test name>        before each test
//!   H <index> <file>:<line> <fn> a body that test entered (`file` relative to the module root)
//!
//! A test's own body is a hit too: its line names the test. Code run at compile time is
//! not a hit (`@inComptime()`).
const builtin = @import("builtin");
const std = @import("std");
const testing = std.testing;

pub const std_options: std.Options = .{ .logFn = log };

/// 1 + the running test's index; 0 between tests.
var current: u32 = 0;
var marks: std.ArrayList(u8) = .empty;
var log_err_count: usize = 0;

pub fn rfx_hit(comptime src: std.builtin.SourceLocation) void {
    @disableInstrumentation();
    // A type that captures no comptime value is one type for every instantiation:
    // `at` makes each site's `last` its own.
    const Site = struct {
        const at = src;
        var last: u32 = 0;
    };
    if (current == 0 or Site.last == current) return;
    Site.last = current;
    marks.print(std.heap.page_allocator, "H {d} {s}:{d} {s}\n", .{ current - 1, src.file, src.line, src.fn_name }) catch @panic("out of memory");
}

pub fn main(init: std.process.Init.Minimal) void {
    @disableInstrumentation();
    const io = std.Io.Threaded.global_single_threaded.io();
    var ok: usize = 0;
    var skip: usize = 0;
    var fail: usize = 0;
    for (builtin.test_functions, 0..) |test_fn, i| {
        testing.allocator_instance = .init(std.heap.page_allocator, .{
            .canary = 0xc3a701ba,
            .check_write_after_free = true,
        });
        testing.io_instance = .init(testing.allocator, .{
            .argv0 = .init(init.args),
            .environ = init.environ,
        });
        testing.log_level = .warn;
        testing.environ = init.environ;
        marks.print(std.heap.page_allocator, "T {d} {s}\n", .{ i, test_fn.name }) catch @panic("out of memory");
        current = @intCast(i + 1);
        const result = test_fn.func();
        current = 0;
        testing.io_instance.deinit();
        _ = testing.allocator_instance.deinit();
        if (result) |_| {
            ok += 1;
        } else |err| switch (err) {
            error.SkipZigTest => skip += 1,
            else => {
                fail += 1;
                std.debug.print("FAIL {s}: {t}\n", .{ test_fn.name, err });
            },
        }
    }
    const f = std.Io.Dir.cwd().createFile(io, "rfx-marks.txt", .{}) catch |e| std.debug.panic("rfx-marks.txt: {t}", .{e});
    f.writeStreamingAll(io, marks.items) catch |e| std.debug.panic("rfx-marks.txt: {t}", .{e});
    f.close(io);
    std.debug.print("{d} passed; {d} skipped; {d} failed.\n", .{ ok, skip, fail });
    if (fail != 0) std.process.exit(1);
}

pub fn log(
    comptime message_level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    args: anytype,
) void {
    @disableInstrumentation();
    if (@backingInt(message_level) <= @backingInt(std.log.Level.err)) log_err_count +|= 1;
    if (@backingInt(message_level) <= @backingInt(testing.log_level)) {
        std.debug.print("[" ++ @tagName(scope) ++ "] (" ++ @tagName(message_level) ++ "): " ++ format ++ "\n", args);
    }
}
