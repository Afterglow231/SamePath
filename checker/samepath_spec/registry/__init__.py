"""Load operator classifications and matching source fingerprints for an engine.
The registry stores decisions in <engine>.json and code identities in <engine>.code.json.
See DESIGN.md for the schema."""
import json
import os


def path(engine="sglang"):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), engine + ".json")


def code_path(file):
    """the code table that belongs to a registry file"""
    return os.path.splitext(str(file))[0] + ".code.json"


def load(engine="sglang"):
    """The registry of an engine, by name or by path of its file. A registry that is loaded already comes back as it is."""
    if isinstance(engine, dict):
        return engine
    file = engine if os.sep in str(engine) or str(engine).endswith(".json") else path(engine)
    with open(file, encoding="utf-8") as f:
        registry = json.load(f)
    if os.path.isfile(code_path(file)):
        with open(code_path(file), encoding="utf-8") as f:
            registry["code"] = json.load(f)
    return registry
