#!/usr/bin/env python3
"""Start the SGLang server with the launch recorder.

    export SAMEPATH_RECORD=/path/run.json
    python tools/record_server.py --model-path MODEL ...          the arguments of sglang.launch_server
    samepath-check runtime /path/run.json --tier xv --gpus 1

SGLang starts its scheduler with multiprocessing spawn. The new process first runs the main script again, up to the __main__ guard, and only then
imports the engine. The main script is this file, so the import below reaches every process before any module of the engine. Without
SAMEPATH_RECORD the server runs as usual."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import samepath_spec.check.runtime  # noqa: E402,F401

if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
