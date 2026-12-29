{
  description = "Tools for sim/ on the cluster: compiler, Python with MuJoCo and CMA-ES";
  inputs.nixpkgs.url = "nixpkgs";
  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [ pkgs.uv pkgs.gcc pkgs.python313 pkgs.stdenv.cc.cc.lib pkgs.zlib ];
        passthru.ccJobEnv = {
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
          UV_CACHE_DIR = "/w/.uvcache";
          UV_PYTHON_DOWNLOADS = "never";
          UV_LINK_MODE = "copy";
        };
      };
    };
}
