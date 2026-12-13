from unittest.mock import patch

from .pipeline import LayerPipeline


class ContextPrefill(LayerPipeline):
    def __init__(self, model, method):
        from .allocator import donor_allocator

        with donor_allocator() as overflow, patch.object(model, "capacity", min(4096, model.capacity)):
            super().__init__(model, method, guarded=True)
        self.donor_fallback = overflow
        self.capture_short = False
        self.long_active = False
        self.long_buffers = None

    def attention(self, x, i, layer, start):
        return super().attention(x, i, layer, start)

    def first(self, ids, fixed):
        return super().first(ids, fixed)
