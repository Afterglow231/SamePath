from sglang.kernels.ops.moe.router import router_gate_matvec


class MoEGate:
    def forward(self, hidden_states):
        return router_gate_matvec(hidden_states, self.weight)
