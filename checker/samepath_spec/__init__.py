"""samepath-spec: what SamePath computes (plan, ref), what an engine runs (registry), and checks that hold the two together (check).

    plan      the numerics of every operator as data
    ref       the same operators on a CPU, bit for bit
    registry  every GPU kernel and every torch operation of one engine version, and the plan operator it stands for
    check     graph, source, binary, bits, runtime: see DESIGN.md and `samepath-check --help`"""
__version__ = "0.1.0"
