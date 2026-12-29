# Source this: a project-local Lean toolchain (elan from nixpkgs), nothing installed on the host.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export ELAN_HOME="$here/.tools/elan" MATHLIB_CACHE_DIR="$here/.tools/mathlib-cache"
[ -e "$here/.tools/elan-nix/bin/lake" ] || nix build --out-link "$here/.tools/elan-nix" nixpkgs#elan
export PATH="$here/.tools/elan-nix/bin:$PATH"
