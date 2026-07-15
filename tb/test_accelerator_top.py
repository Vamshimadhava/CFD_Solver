import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


def _fp64_to_u64(value: np.float64) -> int:
    return int(np.asarray(value, dtype=np.float64).view(np.uint64))


def _make_packet(center: float) -> dict:
    center = np.float64(center)
    return {
        "center": center,
        "east": np.float64(center + 1.0),
        "west": np.float64(center - 1.0),
        "north": np.float64(center + 2.0),
        "south": np.float64(center - 2.0),
        "top": np.float64(center + 3.0),
        "bottom": np.float64(center - 3.0),
    }


def _reference_result(packet: dict) -> np.uint64:
    result = (
        (packet["east"] - packet["west"])
        + (packet["north"] - packet["south"])
        + (packet["top"] - packet["bottom"])
    )
    return np.asarray(np.float64(result), dtype=np.float64).view(np.uint64)


@cocotb.test()
async def test_accelerator_top_phase_sequence(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    dut.rst_n.value = 0
    dut.start.value = 0
    dut.in_valid.value = 0
    dut.out_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1

    packet = _make_packet(4.0)
    expected = _reference_result(packet)

    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    seen_phase_ids = []
    saw_barrier = 0
    saw_phase_done = 0

    # Wait until the controller enters compute phase, then issue one packet.
    for _ in range(3):
        await RisingEdge(dut.clk)
        seen_phase_ids.append(int(dut.phase_id.value))

    for field_name, value in packet.items():
        getattr(dut, field_name).value = _fp64_to_u64(value)
    dut.in_valid.value = 1

    out_seen = False
    for _ in range(12):
        await RisingEdge(dut.clk)
        seen_phase_ids.append(int(dut.phase_id.value))
        saw_barrier += int(dut.barrier_hit.value)
        saw_phase_done += int(dut.phase_done.value)

        if int(dut.out_valid.value):
            assert int(dut.result.value) == int(expected)
            out_seen = True

        if int(dut.phase_id.value) == 0 and out_seen:
            break

    dut.in_valid.value = 0

    assert 1 in seen_phase_ids
    assert 2 in seen_phase_ids
    assert 3 in seen_phase_ids
    assert saw_barrier >= 1
    assert saw_phase_done >= 1
    assert out_seen