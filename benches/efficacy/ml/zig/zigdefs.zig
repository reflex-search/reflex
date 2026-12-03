//! The declarations of each Zig file, from the compiler's own parser (`std.zig.Ast`),
//! for ml/zigkeys.py (step 6h of .context/MULTI_LANGUAGE_PLAN.md). One JSON line each:
//!
//!   {"k":"fn", ...}    a function with a body: its name, lines, byte range, where its
//!                      body opens, where a probe call can go, and its prototype's text
//!   {"k":"test", ...}  a `test` declaration: its name token, line, range, body brace
//!   {"k":"cont", ...}  a container (struct, enum, union, opaque): its byte range
//!   {"k":"var", ...}   a `const` / `var` declaration: its name and its value's range
//!   {"k":"file", ...}  the file: whether it has top-level fields (a file struct)
//!
//! Byte ranges are [start, end) of the node's first and last tokens. Python finds the
//! container around each function by range.
//!
//!   zig build-exe -O ReleaseSafe zigdefs.zig
//!   zigdefs ROOT FILE...   (FILE relative to ROOT)
const std = @import("std");
const Ast = std.zig.Ast;

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);
    var root = try std.Io.Dir.cwd().openDir(io, args[1], .{});
    defer root.close(io);
    var buf: [1 << 16]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &buf);
    const out = &w.interface;
    for (args[2..]) |path| {
        const src = try root.readFileAllocOptions(io, path, arena, .unlimited, .@"1", 0);
        var tree = try Ast.parse(arena, src, .{});
        try dump(out, &tree, path);
    }
    try out.flush();
}

fn line(tree: *const Ast, tok: Ast.TokenIndex) usize {
    return tree.tokenLocation(0, tok).line + 1;
}

fn tokEnd(tree: *const Ast, tok: Ast.TokenIndex) usize {
    return tree.tokenStart(tok) + tree.tokenSlice(tok).len;
}

fn str(s: []const u8) std.json.Formatter([]const u8) {
    return std.json.fmt(s, .{});
}

fn dump(out: *std.Io.Writer, tree: *const Ast, path: []const u8) !void {
    var fields: usize = 0;
    for (tree.rootDecls()) |d| switch (tree.nodeTag(d)) {
        .container_field, .container_field_init, .container_field_align => fields += 1,
        else => {},
    };
    try out.print("{{\"k\":\"file\",\"f\":{f},\"errors\":{d},\"fields\":{d}}}\n", .{ str(path), tree.errors.len, fields });
    var i: u32 = 1;
    while (i < tree.nodes.len) : (i += 1) {
        const n: Ast.Node.Index = @fromBackingInt(i);
        const first = tree.firstToken(n);
        const last = tree.lastToken(n);
        const start = tree.tokenStart(first);
        const end = tokEnd(tree, last);
        switch (tree.nodeTag(n)) {
            .fn_decl => {
                const proto_node, const body = tree.nodeData(n).node_and_node;
                var pbuf: [1]Ast.Node.Index = undefined;
                const p = tree.fullFnProto(&pbuf, proto_node).?;
                const name_tok = p.name_token orelse continue;
                const lbrace = tree.nodeMainToken(body);
                // A probe goes right after the `{`, on its line (no line moves), or after
                // a leading `@branchHint(...);`, which must stay the first statement.
                var insert = tokEnd(tree, lbrace);
                var bbuf: [2]Ast.Node.Index = undefined;
                if (tree.blockStatements(&bbuf, body)) |stmts| if (stmts.len > 0) {
                    const s0 = stmts[0];
                    const t = tree.nodeMainToken(s0);
                    if (tree.tokenTag(t) == .builtin and std.mem.eql(u8, tree.tokenSlice(t), "@branchHint")) {
                        insert = tokEnd(tree, tree.lastToken(s0) + 1);
                    }
                };
                const qual = if (p.extern_export_inline_token) |t| tree.tokenSlice(t) else "";
                const cc = if (p.ast.callconv_expr.unwrap()) |c| tree.getNodeSource(c) else "";
                const ret = if (p.ast.return_type.unwrap()) |r| tree.getNodeSource(r) else "";
                try out.print("{{\"k\":\"fn\",\"name\":{f},\"line\":{d},\"fn_line\":{d},\"start\":{d},\"end\":{d}," ++
                    "\"end_line\":{d},\"body\":{d},\"body_line\":{d},\"insert\":{d},\"pub\":{},\"qual\":{f}," ++
                    "\"callconv\":{f},\"ret\":{f},\"params\":[", .{
                    str(tree.tokenSlice(name_tok)), line(tree, name_tok), line(tree, p.ast.fn_token),
                    start,                          end,                  line(tree, last),
                    tree.tokenStart(lbrace),        line(tree, lbrace),   insert,
                    p.visib_token != null,          str(qual),            str(cc),
                    str(ret),
                });
                var it = p.iterate(tree);
                var k: usize = 0;
                while (it.next()) |param| : (k += 1) {
                    const pname = if (param.name_token) |t| tree.tokenSlice(t) else "";
                    const ptype = if (param.type_expr) |t| tree.getNodeSource(t) else if (param.anytype_ellipsis3) |t| tree.tokenSlice(t) else "";
                    const ct = if (param.comptime_noalias) |t| tree.tokenSlice(t) else "";
                    try out.print("{s}[{f},{f},{f}]", .{ if (k > 0) "," else "", str(pname), str(ptype), str(ct) });
                }
                try out.writeAll("]}\n");
            },
            .test_decl => {
                const name_tok, const body = tree.nodeData(n).opt_token_and_node;
                const lbrace = tree.nodeMainToken(body);
                const name = if (name_tok.unwrap()) |t| tree.tokenSlice(t) else "";
                try out.print("{{\"k\":\"test\",\"name\":{f},\"line\":{d},\"start\":{d},\"end\":{d},\"end_line\":{d},\"body\":{d}}}\n", .{
                    str(name), line(tree, first), start, end, line(tree, last), tree.tokenStart(lbrace),
                });
            },
            else => {
                var cbuf: [2]Ast.Node.Index = undefined;
                if (tree.fullContainerDecl(&cbuf, n)) |c| {
                    try out.print("{{\"k\":\"cont\",\"kind\":{f},\"line\":{d},\"start\":{d},\"end\":{d}}}\n", .{
                        str(tree.tokenSlice(c.ast.main_token)), line(tree, first), start, end,
                    });
                } else if (tree.fullVarDecl(n)) |v| {
                    const init_node = v.ast.init_node.unwrap() orelse continue;
                    const name_tok = v.ast.mut_token + 1;
                    try out.print("{{\"k\":\"var\",\"name\":{f},\"line\":{d},\"start\":{d},\"end\":{d},\"init_start\":{d},\"init_end\":{d}}}\n", .{
                        str(tree.tokenSlice(name_tok)),                   line(tree, name_tok),                               start, end,
                        tree.tokenStart(tree.firstToken(init_node)), tokEnd(tree, tree.lastToken(init_node)),
                    });
                }
            },
        }
    }
}
