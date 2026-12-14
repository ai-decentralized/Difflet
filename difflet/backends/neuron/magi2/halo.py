"""Row halo exchange for MAGI-2's row-parallel decoders (neuron backend).

A rank holding rows ``[a, b)`` of a frame (along ``dim``) needs one row of each neighbour before
a 3 x 3 conv: ``RowHalo(x, dim)`` returns ``x`` with the previous strip's last row above and the
next strip's first row below, zeros at the frame's edges (the convs' zero padding). Two
``permute_tensor`` calls (functional collectives, so the exchange works eagerly and inside a
compiled region) over ``group``, whose ``index``-th rank holds the ``index``-th strip.
"""

from __future__ import annotations

import torch


def _shift(tensor: torch.Tensor, group, parts: int, step: int) -> torch.Tensor:
    """Send ``tensor`` to the rank ``step`` places on (cyclically) and return the one received."""
    import torch.distributed._functional_collectives as fc

    destinations = [(i + step) % parts for i in range(parts)]
    out = fc.permute_tensor(tensor.contiguous().reshape(-1), destinations, group)
    if isinstance(out, fc.AsyncCollectiveTensor):
        out = out.wait()
    return out.reshape(tensor.shape)


class RowHalo:
    """``halo(x, dim) -> x`` with one neighbour row on each side of ``dim`` (see the module doc).

    A plain callable (not a module): it is shared by every conv of a decoder and holds no
    weights; ``has_prev`` / ``has_next`` are tensors so that every rank traces the same graph."""

    def __init__(self, group, parts: int, index: int, device) -> None:
        self.group, self.parts, self.index = group, int(parts), int(index)
        self.has_prev = torch.tensor(self.index > 0, device=device)
        self.has_next = torch.tensor(self.index < self.parts - 1, device=device)

    def __call__(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        rows = x.shape[dim]
        top, bottom = x.narrow(dim, 0, 1), x.narrow(dim, rows - 1, 1)
        if self.parts == 1:
            above, below = torch.zeros_like(top), torch.zeros_like(bottom)
        else:
            above = _shift(bottom, self.group, self.parts, 1)  # the previous strip's last row
            below = _shift(top, self.group, self.parts, -1)  # the next strip's first row
            above = torch.where(self.has_prev, above, torch.zeros_like(above))
            below = torch.where(self.has_next, below, torch.zeros_like(below))
        return torch.cat([above, x, below], dim)


__all__ = ["RowHalo"]
