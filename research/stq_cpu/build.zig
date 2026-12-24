const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });
    const spec = b.addModule("sushi_trellis_spec", .{
        .root_source_file = b.path("trellis_spec.zig"),
        .target = target,
        .optimize = optimize,
    });
    const trellis = b.addModule("sushi_trellis", .{
        .root_source_file = b.path("trellis.zig"),
        .target = target,
        .optimize = optimize,
    });
    trellis.addImport("sushi_trellis_spec", spec);
    const root = b.createModule(.{
        .root_source_file = b.path("main.zig"),
        .target = target,
        .optimize = optimize,
    });
    root.addImport("sushi_trellis", trellis);
    const library = b.addLibrary(.{ .name = "stqcpu", .root_module = root, .linkage = .dynamic });
    b.installArtifact(library);
    const cuda = b.addSystemCommand(&.{
        "nvcc", "-O3", "-std=c++17", "--shared", "-Xcompiler=-fPIC",
        "-gencode", "arch=compute_120,code=sm_120",
    });
    cuda.addFileArg(b.path("pair1_encoder.cu"));
    cuda.addArg("-o");
    const cuda_output = cuda.addOutputFileArg("libstqpair1.so");
    cuda.addArg("-lcudart");
    const install_cuda = b.addInstallFileWithDir(cuda_output, .lib, "libstqpair1.so");
    b.getInstallStep().dependOn(&install_cuda.step);
}
