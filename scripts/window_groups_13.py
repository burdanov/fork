"""Optional device check for window groups. Importing the module uses no GPU."""
import ctypes as ct

import check_free_13 as base
from check_free_13_windows import hole


HEADER = base.ROOT/"src/cuda/window_groups_13.cuh"
TAIL = base.PIVOT_SMALL + base.WIDE
SLOTS = 96


def phase_table(window, domains):
    """Match the slot order in fork_cuda.search_partition, before dominance."""
    origin = hole(window.i)+1
    groups = window.groups
    if not 1 <= len(groups) <= 2 or any(not 2 <= len(g) <= 4 for g in groups):
        raise ValueError("invalid boundary groups")
    table = bytearray(len(TAIL)*SLOTS)
    for k, points in enumerate(groups):
        # Repeat the last bit to fill the nibble. A complete group therefore
        # has the same code (15) regardless of its size.
        for b in range(4):
            x = points[min(b, len(points)-1)] - origin
            bit = 1 << (4*k+b)
            for j in base.PIVOT:
                q = base.PERIODS[j]
                if (x-domains[j][0]) % q in (0, base.GAPS[j]):
                    raise ValueError("boundary is not a hole of the fixed passes")
            for lane, j in enumerate(TAIL):
                q = base.PERIODS[j]
                for slot, a in enumerate(domains[j]):
                    if (x-a) % q in (0, base.GAPS[j]):
                        table[lane*SLOTS+slot] |= bit
    return bytes(table)


class GroupKernel(base.Kernel):
    name = "window_groups_13.cu"

    def read_bytes(self):
        src = super().read_bytes().decode()
        function = 'extern "C" __global__ void advance('
        start = '    if (!__any_sync(0xffffffff, holes != 0)) {'
        if src.count(function) != 1 or src.count(start) != 1:
            raise RuntimeError("CUDA window insertion point changed")
        src = src.replace(function, HEADER.read_text(encoding="utf-8")+"\n"+function)
        return src.replace(start, "    if (earlier_window(mask, lane, own)) return;\n"+start).encode()


class GroupDevice(base.cuda.Cuda):
    def __init__(self, nvrtc):
        super().__init__(3, len(TAIL), 192, nvrtc, len(base.WIDE), True, kernel_path=GroupKernel())
        self.address = base.cuda.WORD()
        size = base.cuda.SIZE()
        try:
            base.cuda.checked(self.driver.cuModuleGetGlobal_v2, ct.byref(self.address),
                              ct.byref(size), self.module, b"boundary_table")
            if size.value != len(TAIL)*SLOTS:
                raise RuntimeError("unexpected boundary table size")
        except BaseException:
            self.close()
            raise

    def prepare(self, window, domains):
        table = phase_table(window, domains)
        base.cuda.checked(self.driver.cuMemcpyHtoD_v2, self.address,
                          ct.c_char_p(table), base.cuda.SIZE(len(table)))
