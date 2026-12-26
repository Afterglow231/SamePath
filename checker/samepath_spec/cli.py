"""The command `samepath-check`. Every subcommand prints a report and returns 0 only if there is no error."""
import argparse
import contextlib
import importlib
import io
import sys
import time
from pathlib import Path

import samepath_spec

DATA = Path(__file__).resolve().parent / "data"
COMMANDS = {   # name: (module with a main(argv), what it does)
    "plan": ("samepath_spec.plan", "print, hash or validate the numerics plan"),
    "graph": ("samepath_spec.check.graph", "L0  a model's exported graph: every floating-point operation has a plan operator (needs torch)"),
    "source": ("samepath_spec.check.source", "L1a the engine's source: every kernel launch and float operation is in the registry"),
    "early-launch": ("samepath_spec.check.early_launch", "L1a check PDL settings on both GPU presets"),
    "binary": ("samepath_spec.check.binary", "L1b compiled kernels: no instruction that the plan forbids"),
    "bits": ("samepath_spec.check.bits", "L2  outputs: 32-bit patterns of operators, layers or answers"),
    "runtime": ("samepath_spec.check.runtime", "L3  launch logs of a running engine against the registry"),
    "replay": ("samepath_spec.ref.run", "compute stored answers of an engine again with the CPU reference"),
    "archive": ("samepath_spec.check.archive", "build or verify a small archive of expected answers"),
    "faults": ("samepath_spec.check.faults", "run the stored faults through the checks"),
}


def run(name, argv):
    module, _ = COMMANDS[name]
    try:
        return importlib.import_module(module).main(argv)
    except ModuleNotFoundError as e:
        if e.name not in ("torch", "transformers"):
            raise
        print(f"error: samepath-check {name} needs {e.name}: pip install -e '.[graph]' in the repository", file=sys.stderr)
        return 1


def quietly(name, argv):
    """(exit code, output). A command that stops with an error message counts as failed, whatever the reason."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            code = run(name, argv)
        except SystemExit as e:
            code = e.code or 0
        except Exception as e:
            print(f"{type(e).__name__}: {e}")
            code = 1
    return code, out.getvalue()


def every_check(argv):
    p = argparse.ArgumentParser(prog="samepath-check all", description="Run every check for which there is input. A check without input is listed as "
                                "NOT RUN: the last line says what the result does not cover.")
    p.add_argument("--tier", choices=["xv", "family"], default="xv")
    p.add_argument("--config", nargs="+", metavar="DIR", help="models for the graph check: folders with a config.json")
    p.add_argument("--engine", metavar="DIR", help="checkout of the engine for the source check")
    p.add_argument("--gpus", metavar="N", help="GPUs that share one model: for the source check, and as many logs must hold kernel launches")
    p.add_argument("--env", nargs="+", metavar="NAME=VALUE", help="settings of the server that differ from the preset, for the source check")
    p.add_argument("--binaries", nargs="+", metavar="PATH", help="compiled kernels for the binary check")
    p.add_argument("--logs", nargs="+", metavar="LOG", help="launch logs for the runtime check")
    p.add_argument("--answers", nargs=2, metavar=("A", "B"), help="two result files whose bits must be equal")
    p.add_argument("--require", nargs="+", choices=["plan", "archive", "faults", "source", "early-launch", "graph", "runtime", "binary", "bits"], default=[], help="fail if a required check has no input")
    p.add_argument("--out", type=Path, metavar="DIR", help="keep the full reports in this folder")
    a = p.parse_args(argv)
    tier, gpus = ["--tier", a.tier], ["--gpus", a.gpus] if a.gpus else []
    from .check import binary
    listings = []
    if a.binaries:
        paths = []
        for value in a.binaries:
            if value.startswith("@"):
                paths.extend(Path(value[1:]).read_text().splitlines())
            else:
                paths.append(value)
        files, _ = binary.find_files(paths)
        listings = [str(f) for f in files if str(f).endswith((".ptx", ".sass"))]
    steps = [("plan", ["--validate"])] + [("archive", ["verify", str(f)]) for f in sorted(DATA.glob("*.npz"))]
    steps += [("faults", []), ("graph", a.config), ("source", a.engine and [a.engine, *tier, *gpus, *(["--env", *a.env] if a.env else [])]),
              ("early-launch", a.engine and [a.engine, *(["--env", *a.env] if a.env else []), *(["--binaries", *listings] if listings else [])]),
              ("binary", a.binaries and [*a.binaries, *tier]), ("runtime", a.logs and [*a.logs, *tier, *(["--engine", a.engine] if a.engine else []), *gpus]),
              ("bits", a.answers and ["response", *a.answers, "--require-all"])]
    failed, skipped = [], []
    for i, (name, args) in enumerate(steps):
        if args is None:
            skipped.append(name)
            continue
        t0 = time.time()
        code, text = quietly(name, args)
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / f"{i:02d}-{name}.txt").write_text(text)
        if code:
            failed.append(name)
        print(f"{'FAILED' if code else 'ok':7s}{name:13s}{time.time() - t0:7.1f} s  {' '.join(args)[:150]}", flush=True)
        if code and not a.out:
            print("\n".join("        " + line for line in text.splitlines()[-40:]))
    failed.extend(sorted(set(a.require) - {name for name, args in steps if args is not None}))
    for name in skipped:
        print(f"NOT RUN {name}")
    print(f"{'FAILED: ' + ', '.join(failed) if failed else 'ok'}; not run: {', '.join(skipped) or 'none'}")
    return 1 if failed else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in COMMANDS:
        return run(argv[0], argv[1:])
    if argv and argv[0] == "all":
        return every_check(argv[1:])
    if argv == ["--version"]:
        print(f"samepath-spec {samepath_spec.__version__}")
        return run("plan", ["--hash"])
    width = max(map(len, COMMANDS))
    print("usage: samepath-check COMMAND ...    (samepath-check COMMAND --help)\n")
    print("\n".join(f"  {name:{width}s}  {text}" for name, (_, text) in COMMANDS.items()))
    print(f"  {'all':{width}s}  every check for which there is input")
    if argv and argv[0] not in ("-h", "--help"):
        print(f"\nerror: unknown command {argv[0]!r}", file=sys.stderr)
    return 0 if argv and argv[0] in ("-h", "--help") else 2


if __name__ == "__main__":
    sys.exit(main())
