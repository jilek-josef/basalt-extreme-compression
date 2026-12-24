const std = @import("std");
const format = @import("sushi_trellis").format;
const pair_search = @import("pair_search.zig");
const encode_common = @import("encode_common.zig");

const Encoder = struct {
    search: pair_search.Search,
    rate: format.Rate,
    perm: [pair_search.tile_len]usize,

    fn init(allocator: std.mem.Allocator, rate: format.Rate) !Encoder {
        var perm: [pair_search.tile_len]usize = undefined;
        format.tensorCorePerm(&perm);
        return .{ .search = try pair_search.Search.init(allocator, rate), .rate = rate, .perm = perm };
    }

    fn deinit(self: *Encoder, allocator: std.mem.Allocator) void {
        self.search.deinit(allocator);
    }

    fn encodeTile(self: *Encoder, tile: *const [pair_search.tile_len]f32, packed_out_out: []u16, recon: ?*[pair_search.tile_len]f32) !void {
        if (packed_out_out.len != self.rate.n) return error.ShapeMismatch;
        var x: [pair_search.tile_len]f32 = undefined;
        for (&x, self.perm) |*v, p| v.* = tile[p];
        var cws: [pair_search.pairs]u16 = undefined;
        var wide: [pair_search.pairs]u32 = undefined;
        self.search.runWide(&x, pair_search.full_pin_pass / 2, &wide);
        for (&cws, wide) |*dst, cw| dst.* = @truncate(cw);
        var states: [pair_search.tile_len]u16 = undefined;
        var ks: [pair_search.tile_len]u8 = undefined;
        pair_search.expandScalar(self.rate, &cws, &states, &ks);
        encode_common.packStates(self.rate, &ks, &states, packed_out_out);
        if (recon) |out| {
            for (wide, 0..) |cw, j| {
                out[self.perm[2 * j]] = self.search.w0[cw];
                out[self.perm[2 * j + 1]] = self.search.w1[cw];
            }
        }
    }
};

const Worker = struct {
    encoder: Encoder,
    tiles: []const f32,
    packed_out: []u16,
    recon: ?[]f32,
    next: *std.atomic.Value(usize),
    failed: *std.atomic.Value(bool),

    fn run(self: *Worker) void {
        while (!self.failed.load(.monotonic)) {
            const i = self.next.fetchAdd(1, .monotonic);
            if (i >= self.tiles.len / pair_search.tile_len) return;
            const tile = self.tiles[i * pair_search.tile_len ..][0..pair_search.tile_len];
            const packed_out = self.packed_out[i * self.encoder.rate.n ..][0..self.encoder.rate.n];
            const recon: ?*[pair_search.tile_len]f32 = if (self.recon) |r| r[i * pair_search.tile_len ..][0..pair_search.tile_len] else null;
            self.encoder.encodeTile(tile, packed_out, recon) catch self.failed.store(true, .monotonic);
        }
    }
};

export fn stq_encode_tiles(rate_n: u32, input: [*]const f32, n_tiles: usize, output: [*]u16, recon: ?[*]f32, workers: usize) c_int {
    if (rate_n % 2 != 0 or rate_n < 24 or rate_n > 64 or workers == 0) return 1;
    const count = if (workers < n_tiles) workers else n_tiles;
    if (count == 0) return 0;
    const allocator = std.heap.smp_allocator;
    const jobs = allocator.alloc(Worker, count) catch return 2;
    defer allocator.free(jobs);
    var initialized: usize = 0;
    defer for (jobs[0..initialized]) |*job| job.encoder.deinit(allocator);
    var next: std.atomic.Value(usize) = .init(0);
    var failed: std.atomic.Value(bool) = .init(false);
    for (jobs) |*job| {
        job.* = .{
            .encoder = Encoder.init(allocator, .{ .n = rate_n }) catch return 3,
            .tiles = input[0 .. n_tiles * pair_search.tile_len],
            .packed_out = output[0 .. n_tiles * rate_n],
            .recon = if (recon) |r| r[0 .. n_tiles * pair_search.tile_len] else null,
            .next = &next,
            .failed = &failed,
        };
        initialized += 1;
    }
    const threads = allocator.alloc(std.Thread, count) catch return 4;
    defer allocator.free(threads);
    var spawned: usize = 0;
    for (1..count) |i| {
        threads[i] = std.Thread.spawn(.{}, Worker.run, .{&jobs[i]}) catch {
            failed.store(true, .monotonic);
            break;
        };
        spawned += 1;
    }
    Worker.run(&jobs[0]);
    for (threads[1 .. spawned + 1]) |thread| thread.join();
    return if (failed.load(.monotonic)) 5 else 0;
}
