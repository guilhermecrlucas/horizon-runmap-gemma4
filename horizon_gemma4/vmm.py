"""Own a contiguous CUDA VA reservation, releasing only entire inactive mappings."""

import ctypes as C

import torch

U64 = C.c_uint64
SIZE = C.c_size_t


class Location(C.Structure):
    _fields_ = [("type", C.c_int), ("id", C.c_int)]


class Allocation(C.Structure):
    _fields_ = [
        ("type", C.c_int),
        ("handles", C.c_int),
        ("location", Location),
        ("win32", C.c_void_p),
        ("flags", C.c_ubyte * 8),
    ]


class Access(C.Structure):
    _fields_ = [("location", Location), ("flags", C.c_int)]


def check(code, name):
    if code:
        raise RuntimeError(f"{name}: CUDA driver {code}")


class Reservation:
    def __init__(self, size):
        torch.cuda.init()
        cuda = self.cuda = C.WinDLL("nvcuda.dll")
        for name, types in {
            "cuMemGetAllocationGranularity": [C.POINTER(SIZE), C.POINTER(Allocation), C.c_int],
            "cuMemAddressReserve": [C.POINTER(U64), SIZE, SIZE, U64, U64],
            "cuMemCreate": [C.POINTER(U64), SIZE, C.POINTER(Allocation), U64],
            "cuMemMap": [U64, SIZE, SIZE, U64, U64],
            "cuMemRelease": [U64],
            "cuMemSetAccess": [U64, SIZE, C.POINTER(Access), SIZE],
            "cuMemUnmap": [U64, SIZE],
            "cuMemAddressFree": [U64, SIZE],
        }.items():
            getattr(cuda, name).argtypes = types
        self.prop = Allocation(type=1, location=Location(1, torch.cuda.current_device()))
        self.access = Access(self.prop.location, 3)
        gran = SIZE()
        check(cuda.cuMemGetAllocationGranularity(C.byref(gran), C.byref(self.prop), 0), "granularity")
        self.page = gran.value
        self.size = self.up(size)
        address = U64()
        check(cuda.cuMemAddressReserve(C.byref(address), self.size, 0, 0, 0), "reserve")
        self.base = address.value
        self.mapped = {}
        self.closed = False

    def up(self, n):
        return (n + self.page - 1) // self.page * self.page

    def map(self, offset, length):
        if not length:
            return
        if (
            offset in self.mapped
            or offset % self.page
            or length % self.page
            or (not 0 <= offset < offset + length <= self.size)
        ):
            raise ValueError("invalid physical mapping")
        handle = U64()
        check(self.cuda.cuMemCreate(C.byref(handle), length, C.byref(self.prop), 0), "create")
        try:
            check(self.cuda.cuMemMap(self.base + offset, length, 0, handle, 0), "map")
            self.mapped[offset] = length
            check(
                self.cuda.cuMemSetAccess(self.base + offset, length, C.byref(self.access), 1), "access"
            )
        finally:
            check(self.cuda.cuMemRelease(handle), "release handle")

    def unmap(self, offset):
        check(self.cuda.cuMemUnmap(self.base + offset, self.mapped[offset]), "unmap")
        del self.mapped[offset]

    def close(self):
        if self.closed:
            return
        errors = []
        try:
            torch.cuda.synchronize()
        except RuntimeError as exc:
            errors.append(exc)
        for offset in list(self.mapped):
            try:
                self.unmap(offset)
            except RuntimeError as exc:
                errors.append(exc)
        if not self.mapped:
            check(self.cuda.cuMemAddressFree(self.base, self.size), "free address")
            self.closed = True
        if errors:
            raise RuntimeError("Failed to release the CUDA reservation") from errors[0]


def slot_ceiling(available, reserve, unit, maximum, reserve_slots):
    """Apply the extra headroom to the capacity D would actually select."""
    return min(maximum, (available - reserve) // unit) - reserve_slots


class CacheBank:
    """Map fixed tensors first and choose S once from the remaining board budget."""

    def __init__(self, layout, workspace, monitor, maximum, minimum, margin, *, reserve_slots=0):
        self.layout = layout
        self.unit = sum(layout.strides)
        self.fixed = workspace + layout.static_bytes
        free = monitor.read()["nvml_free"]
        required = self.fixed + (minimum + reserve_slots) * self.unit + (640 + 500) * 2**20
        if free < required:
            raise MemoryError(
                f"Insufficient free VRAM for S={minimum}: {free / 2**20:.0f} MiB available, at least {required / 2**20:.0f} MiB required"
            )
        self.vm = Reservation(self.fixed + maximum * self.unit)
        self.variable = {}
        try:
            vm = self.vm
            cut = vm.up(self.fixed)
            vm.map(0, cut)
            storage = torch._C._construct_storage_from_data_pointer(
                vm.base, torch.device("cuda", torch.cuda.current_device()), vm.size
            )
            self.bytes = torch.empty(0, device="cuda", dtype=torch.uint8).set_(
                storage, 0, (vm.size,), (1,)
            )
            self.bytes[:cut].zero_()
            torch.cuda.synchronize()
            self.after_fixed = monitor.read()
            reserve = 640 * 2**20
            available = min(
                self.after_fixed["nvml_free"] - 500 * 2**20,
                self.after_fixed["local_budget"] - self.after_fixed["local_usage"] - margin,
            )
            self.ceiling = slot_ceiling(available, reserve, self.unit, maximum, reserve_slots)
            if self.ceiling < minimum:
                raise MemoryError(
                    f"Insufficient free VRAM after fixed arena allocation: NVML {self.after_fixed['nvml_free'] / 2**20:.0f} MiB, required {(reserve + (minimum + reserve_slots) * self.unit) / 2**20 + 500:.0f} MiB, usable budget {available / 2**20:.0f} MiB, S={self.ceiling} < 17"
                )
            self.active = self.ceiling
            end = vm.up(self.fixed + self.unit * self.ceiling)
            cuts = {cut, end}
            pos = self.fixed
            for stride in layout.strides:
                for s in range(max(minimum, self.ceiling - 24), self.ceiling + 1, 2):
                    cuts.add(vm.up(pos + s * stride))
                cuts.add(vm.up(pos + self.ceiling * stride))
                pos += self.ceiling * stride
            cuts = sorted((i for i in cuts if cut <= i <= end))
            for a, b in zip(cuts, cuts[1:]):
                vm.map(a, b - a)
                self.variable[a] = b - a
            self.workspace = self.bytes[:workspace]
            self.packed = self.bytes[workspace : self.fixed + self.ceiling * self.unit]
        except BaseException:
            self.vm.close()
            raise

    def configure(self, pre):
        vm = self.vm
        self.planes = []
        self.hole_table = {}
        for li, p in enumerate(pre.model.pools):
            for plane in p.gpu:
                start = plane.data_ptr() - vm.base
                stride = plane[0].nbytes
                if (
                    plane.size(0) != self.ceiling
                    or not self.fixed
                    <= start
                    < start + plane.nbytes
                    <= self.packed.data_ptr() - vm.base + self.packed.numel()
                ):
                    raise ValueError("expert plane outside physical bank")
                if li not in pre.borrowed and id(p) not in pre.donors:
                    self.planes.append((start, stride))

    def holes(self, slots):
        if slots not in self.hole_table:
            tails = [(a + slots * d, a + self.ceiling * d) for a, d in self.planes]
            self.hole_table[slots] = {
                a for a, n in self.variable.items() if any((lo <= a and a + n <= hi for lo, hi in tails))
            }
        return self.hole_table[slots]

    def unmapped_bytes(self, slots):
        return sum((self.variable[a] for a in self.holes(slots)))

    def resize(self, slots):
        old = self.holes(self.active)
        new = self.holes(slots)
        for offset in sorted(old - new):
            self.vm.map(offset, self.variable[offset])
            self.bytes.narrow(0, offset, self.variable[offset]).zero_()
        for offset in sorted(new - old):
            self.vm.unmap(offset)
        self.active = slots

    def close(self):
        self.vm.close()
