"""Bazel macro for compiling Slang (.slang) shaders to SPIR-V via slangc."""

def slang_spirv_shader(name, src, entry, stage, deps = [], out = None, visibility = ["//visibility:public"]):
    """Compiles a single entry point of a `.slang` shader into a SPIR-V `.spv` binary.

    Locates `slangc` via `SLANGC`, `VULKAN_SDK`, or `PATH` (pass `--action_env=SLANGC`
    and `--action_env=VULKAN_SDK` via `.bazelrc`).
    """
    out_file = out if out else "{}.spv".format(name)
    flags = "-I shaders -target spirv -profile spirv_1_5 -matrix-layout-column-major -fvk-use-entrypoint-name -stage {} -entry {}".format(
        stage,
        entry,
    )

    cmd_posix = (
        "SLANGC_BIN=\"$${SLANGC:-}\"; " +
        "if [ -z \"$$SLANGC_BIN\" ] && [ -n \"$${VULKAN_SDK:-}\" ] && [ -x \"$$VULKAN_SDK/bin/slangc\" ]; then " +
        "  SLANGC_BIN=\"$$VULKAN_SDK/bin/slangc\"; " +
        "elif [ -z \"$$SLANGC_BIN\" ]; then " +
        "  SLANGC_BIN=\"slangc\"; " +
        "fi; " +
        "\"$$SLANGC_BIN\" $(location " + src + ") " + flags + " -o $@"
    )

    # Bazel executes `cmd_bat` with `cmd.exe /S /E:ON /V:ON /D /c`, so delayed expansion (`!VAR!`)
    # is enabled and all commands must stay on a single line chained with `&`.
    cmd_bat = (
        "set \"SLANGC_BIN=slangc.exe\" & " +
        "(if defined VULKAN_SDK if exist \"!VULKAN_SDK!\\Bin\\slangc.exe\" set \"SLANGC_BIN=!VULKAN_SDK!\\Bin\\slangc.exe\") & " +
        "(if defined SLANGC set \"SLANGC_BIN=!SLANGC!\") & " +
        "\"!SLANGC_BIN!\" $(location " + src + ") " + flags + " -o $@"
    )

    native.genrule(
        name = name,
        srcs = [src] + deps,
        outs = [out_file],
        cmd = cmd_posix,
        cmd_bat = cmd_bat,
        visibility = visibility,
    )
