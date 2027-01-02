{
  description = "Development and release build shell for memtest_vulkan";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { nixpkgs, rust-overlay, ... }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
    in
    {
      devShells = nixpkgs.lib.genAttrs systems (system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ rust-overlay.overlays.default ];
          };
          # Match the Rust version used by run-build.sh in CI. The Win7 target
          # has no prebuilt standard library; the script builds it from rust-src.
          rust = pkgs.rust-bin.stable."1.91.0".default.override {
            extensions = [ "rust-src" ];
            targets = [
              "x86_64-unknown-linux-gnu"
              "aarch64-unknown-linux-gnu"
              "x86_64-pc-windows-gnu"
            ];
          };
          windows = pkgs.pkgsCross.mingw-msvcrt-x86_64;
          mingw = windows.stdenv.cc;
          gcc = cc: "${cc}/bin/${cc.targetPrefix}gcc";
          windowsLinker = pkgs.writeShellScript "memtest-vulkan-mingw-gcc" ''
            # build-std does not install these startup objects for the Win7
            # target. Reuse the x86_64 MinGW objects from the same Rust release.
            args=()
            for arg in "$@"; do
              case "$arg" in
                rsbegin.o|rsend.o)
                  arg="${rust}/lib/rustlib/x86_64-pc-windows-gnu/lib/$arg" ;;
              esac
              args+=("$arg")
            done
            # Both Windows targets expect MinGW's static libpthread.a.
            exec ${gcc mingw} -L${nixpkgs.lib.getLib windows.windows.pthreads}/lib "''${args[@]}"
          '';
          linuxLinker = targetSystem: cross:
            if system == targetSystem then "cc" else gcc cross.stdenv.cc;
        in
        {
          default = pkgs.mkShell {
            packages = [
              rust
              pkgs.rust-analyzer
              mingw.bintools
              pkgs.git
              pkgs.gnutar
              pkgs.xz
            ];

            RUST_SRC_PATH = "${rust}/lib/rustlib/src/rust/library";
            CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER = linuxLinker "x86_64-linux" pkgs.pkgsCross.gnu64;
            CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER = linuxLinker "aarch64-linux" pkgs.pkgsCross.aarch64-multiplatform;
            CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER = windowsLinker;
            CARGO_TARGET_X86_64_WIN7_WINDOWS_GNU_LINKER = windowsLinker;
          };
        });
    };
}
