"""Use an existing OpenCode provider with the 128K or 1M inference profile.

Run without a subcommand for an interactive session. Use --d4 only with a
server implementing the local-head selector and isolated prefix reuse in
benchmarks/tool-rounds-20261217.md. Each launch starts a new cache scope.
OpenCode retains its own permissions, provider settings and history rules.
"""
import argparse
import json
import os
import re
import secrets
import subprocess


VERSION = "2.5.1"
OVERLAY = "OPENCODE_CONFIG_CONTENT"


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # Unrecognized arguments may contain caller data.
        self.exit(2, "Invalid arguments. See --help for supported options.\n")


def parse(args):
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show profile parameters without running OpenCode.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--d4", action="store_true",
                       help="Opt in to the measured server's D4 extensions.")
    modes.add_argument("--session", action="store_true",
                       help="Select 1M, medium reasoning and same-session prefix edits.")
    parser.add_argument("--benchmark", action="store_true",
                        help="Disable reasoning for benchmark replay. Daily use defaults to "
                             "medium reasoning effort, including with --d4.")
    parser.add_argument("provider", help="Configured provider alias")
    parser.add_argument("model", help="Configured model alias")
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser("run", allow_abbrev=False, help="Start a fresh scripted run.")
    run.add_argument("--archived", action="store_true")
    run.add_argument("--format", choices=("default", "json"))
    run.add_argument("message", nargs="?")
    options = parser.parse_args(args)
    if options.session and options.benchmark:
        parser.error("the session profile uses medium reasoning")
    for part in [options.provider, *options.model.split("/")]:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", part):
            parser.error("invalid alias")
    if options.command == "run" and options.message and options.message.startswith("-"):
        parser.error("invalid message")
    return options


def profile(*, benchmark=False, session=False):
    return {
        "limit": {"context": 1048576 if session else 131072, "output": 16384},
        "body": {"temperature": 0, "seed": 31,
                 "reasoning_effort": "none" if benchmark else "medium"},
    }


def overlay(options):
    model = profile(benchmark=options.benchmark, session=options.session)
    if options.d4 or options.session:
        from experiments.edit_history import EDIT
        model["body"].update(extra_key=EDIT if options.session else "trial/both6",
                             cache_salt="c16-" + secrets.token_hex(16))
    return {
        "model": {"providerID": options.provider, "model": options.model},
        "providers": {options.provider: {"models": {options.model: model}}},
    }


def command(options):
    if options.command is None:
        return ["opencode", "--standalone"]
    args = ["opencode", "run", "--standalone", "-m", f"{options.provider}/{options.model}"]
    if options.archived:
        args.append("--archived")
    if options.format:
        args.extend(["--format", options.format])
    if options.message is not None:
        args.append(options.message)
    return args


def check_session_config(options, overlay_config, env):
    """Validate the private process overlay without printing provider settings."""
    from measure import SERVE_ID
    raw = subprocess.run(["opencode", "debug", "config", "--standalone"], env=env,
                         stdin=subprocess.DEVNULL, capture_output=True, timeout=20, check=True)
    try:
        parts = [item["info"] for item in json.loads(raw.stdout) if "info" in item]
        layers = [item["providers"][options.provider]["models"][options.model]
                  for item in parts if options.model in
                  item.get("providers", {}).get(options.provider, {}).get("models", {})]
        expected = overlay_config["providers"][options.provider]["models"][options.model]
        models = [item["model"] for item in parts if "model" in item]
        if (layers[-1] == expected and models[-1] == overlay_config["model"]
                and [row["modelID"] for row in layers if "modelID" in row][-1] == SERVE_ID):
            return
    except (KeyError, IndexError, ValueError, TypeError, AttributeError):
        pass
    raise SystemExit("Cannot verify the 1M model and process overlay.")


def main(args=None):
    options = parse(args)
    if options.dry_run:
        summary = profile(benchmark=options.benchmark, session=options.session)
        summary.update(opencode=VERSION, d4=options.d4, session=options.session,
                       benchmark=options.benchmark)
        print(json.dumps(summary))
        return
    if OVERLAY in os.environ:
        raise SystemExit("An OpenCode configuration overlay is already active.")
    try:
        version = subprocess.run(["opencode", "--version"], capture_output=True,
                                 stdin=subprocess.DEVNULL, check=True, timeout=10)
        if version.stdout.strip() not in {f"{prefix}{VERSION}".encode()
                                          for prefix in ("", "v", "opencode v")}:
            raise SystemExit(f"Expected OpenCode CLI {VERSION}.")
        env = os.environ.copy()
        config = overlay(options)
        env[OVERLAY] = json.dumps(config)
        if options.session:
            check_session_config(options, config, env)
        argv = command(options)
        os.execvpe(argv[0], argv, env)
    except (OSError, subprocess.SubprocessError):
        raise SystemExit(f"Cannot start OpenCode CLI {VERSION}.") from None


if __name__ == "__main__":
    main()
