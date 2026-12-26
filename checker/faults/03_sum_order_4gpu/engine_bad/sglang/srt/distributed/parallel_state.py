import os

import torch

_DET_CANON_AR = os.environ.get("SGLANG_DET_CANON_AR", "0") == "1"


class GroupCoordinator:
    def all_gather(self, x):
        parts = torch.empty((self.world_size, *x.shape), dtype=x.dtype, device=x.device)
        torch.distributed.all_gather_into_tensor(parts, x, group=self.device_group)
        return parts

    def all_reduce(self, input_):
        if _DET_CANON_AR:
            from sglang.srt.batch_invariant_ops.kgrid_ops import tree_all_reduce

            return tree_all_reduce(self, input_)
        torch.distributed.all_reduce(input_, group=self.device_group)
        return input_
