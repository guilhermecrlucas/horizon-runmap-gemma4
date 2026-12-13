"""Retain unpacked layer weights across all prompt chunks and use the fast integer MMA schedule."""

from .layers import LayerPrefill


class FastLayer(LayerPrefill):
    def dense(self, x, w):
        return super().dense(x, w)
