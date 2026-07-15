import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


STENCIL_FIELDS = ("center", "east", "west", "north", "south", "top", "bottom")


def _fp64_to_u64(value: np.float64) -> int:
    return int(np.asarray(value, dtype=np.float64).view(np.uint64))


def build_dummy_mesh(ni: int, nj: int, nk: int) -> np.ndarray:
    """Create a deterministic FP64 test field for the first prototype."""
    x = np.linspace(0.0, 1.0, ni, dtype=np.float64)
    y = np.linspace(0.0, 1.0, nj, dtype=np.float64)
    z = np.linspace(0.0, 1.0, nk, dtype=np.float64)
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    return (xx + 2.0 * yy + 3.0 * zz).astype(np.float64)


def pack_stencil_stream(field: np.ndarray):
    """Flatten the host-side stencil schedule into a cycle-ordered stream."""
    ni, nj, nk = field.shape
    packets = []
    for i in range(ni):
        for j in range(nj):
            for k in range(nk):
                center = field[i, j, k]
                east = field[min(i + 1, ni - 1), j, k]
                west = field[max(i - 1, 0), j, k]
                north = field[i, min(j + 1, nj - 1), k]
                south = field[i, max(j - 1, 0), k]
                top = field[i, j, min(k + 1, nk - 1)]
                bottom = field[i, j, max(k - 1, 0)]
                packets.append({
                    "center": np.float64(center),
                    "east": np.float64(east),
                    "west": np.float64(west),
                    "north": np.float64(north),
                    "south": np.float64(south),
                    "top": np.float64(top),
                    "bottom": np.float64(bottom),
                })
    return packets


def numpy_reference_step(field: np.ndarray) -> np.ndarray:
    """Golden model for the first derivative kernel."""
    result = np.zeros_like(field, dtype=np.float64)
    for i in range(field.shape[0]):
        for j in range(field.shape[1]):
            for k in range(field.shape[2]):
                east = field[min(i + 1, field.shape[0] - 1), j, k]
                west = field[max(i - 1, 0), j, k]
                north = field[i, min(j + 1, field.shape[1] - 1), k]
                south = field[i, max(j - 1, 0), k]
                top = field[i, j, min(k + 1, field.shape[2] - 1)]
                bottom = field[i, j, max(k - 1, 0)]
                result[i, j, k] = (east - west) + (north - south) + (top - bottom)
    return result


@cocotb.test()
async def test_stencil_pipeline(dut):
    """Smoke test for the phase-locked streaming tile engine."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    latency = 4

    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.out_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1

    field = build_dummy_mesh(4, 4, 4)
    packets = [
        tuple(_fp64_to_u64(packet[field_name]) for field_name in STENCIL_FIELDS)
        for packet in pack_stencil_stream(field)
    ]
    expected = numpy_reference_step(field).reshape(-1).view(np.uint64)

    issued = 0
    observed = 0
    total_cycles = 0
    flight = []

    for packet in packets:
        for field_name, value in zip(STENCIL_FIELDS, packet):
            getattr(dut, field_name).value = value
        dut.in_valid.value = 1
        flight.append(expected[issued])
        issued += 1

        await RisingEdge(dut.clk)
        total_cycles += 1

        if int(dut.out_valid.value):
            assert flight, "output arrived before any packet could be queued"
            assert int(dut.result.value) == int(flight.pop(0))
            observed += 1

    dut.in_valid.value = 0
    for _ in range(latency - 1):
        await RisingEdge(dut.clk)
        total_cycles += 1
        if int(dut.out_valid.value):
            assert flight, "output arrived during drain with empty flight queue"
            assert int(dut.result.value) == int(flight.pop(0))
            observed += 1

    assert issued == expected.size
    assert observed == expected.size
    assert not flight
    assert total_cycles == len(packets) + latency - 1
    assert int(dut.out_valid.value) in (0, 1)
