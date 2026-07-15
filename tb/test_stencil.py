import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


def build_dummy_mesh(ni: int, nj: int, nk: int) -> np.ndarray:
    """Create a deterministic FP64 test field for the first prototype."""
    x = np.linspace(0.0, 1.0, ni, dtype=np.float64)
    y = np.linspace(0.0, 1.0, nj, dtype=np.float64)
    z = np.linspace(0.0, 1.0, nk, dtype=np.float64)
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    return (xx + 2.0 * yy + 3.0 * zz).astype(np.float64)


def pack_stencil_stream(field: np.ndarray):
    """Flatten the host-side stencil schedule into a cycle-ordered stream."""
    # TODO: Define the exact packet format for center/east/west/north/south/top/bottom.
    raise NotImplementedError


def numpy_reference_step(field: np.ndarray) -> np.ndarray:
    """Golden model for the first derivative kernel."""
    # TODO: Replace this with the exact NumPy operation that matches the RTL kernel.
    raise NotImplementedError


@cocotb.test()
async def test_stencil_pipeline(dut):
    """Smoke test for the phase-locked streaming tile engine."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.out_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1

    # TODO: Drive a single stencil packet and compare the output against NumPy.
    # The first full implementation should also record exact cycle count here.
    for _ in range(8):
        await RisingEdge(dut.clk)

    assert int(dut.out_valid.value) in (0, 1)