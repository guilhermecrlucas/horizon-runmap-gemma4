"""Borrow adjacent expert cache planes for a contiguous standard ggml weight tensor."""

from math import prod


def take(bank, shape, dtype):
    size = prod(shape) * dtype.itemsize
    rounded = (size + 511) // 512 * 512
    spans = sorted(bank.free, key=lambda s: s[1].data_ptr())
    for start, (layer, first, used) in enumerate(spans):
        if used >= first.numel():
            continue
        remaining = rounded
        origin = first.data_ptr() + used
        address = origin
        consumed = []
        for span in spans[start:]:
            idx, view, offset = span
            if (
                view.untyped_storage().data_ptr() != first.untyped_storage().data_ptr()
                or view.data_ptr() + offset != address
            ):
                break
            available = view.numel() - offset
            if available <= 0:
                break
            chunk = min(remaining, available)
            consumed.append((span, chunk))
            address += chunk
            remaining -= chunk
            if not remaining:
                result = (
                    first.as_strided((size,), (1,), first.storage_offset() + used)
                    .view(dtype)
                    .view(shape)
                )
                for part, length in consumed:
                    bank.borrowed.add(part[0])
                    part[2] += length
                return result
    raise RuntimeError(f"contiguous expert-cache reservation {size} bytes")
