{ pkgs, lib, ... }:

{
  packages = [ pkgs.uv ];

  languages.python = {
    enable = true;
    package = pkgs.python314;
    # Home Assistant's test dependencies include binary wheels.
    libraries = [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
  };

  languages.javascript = {
    enable = true;
    package = pkgs.nodejs_24;
  };

  scripts.roommind-dev-setup.exec = ''
    set -e
    cd "$DEVENV_ROOT"
    uv venv --allow-existing --python ${lib.getExe pkgs.python314} .venv
    uv pip install --python .venv/bin/python -r requirements-dev.txt
    npm --prefix frontend ci
  '';
}
