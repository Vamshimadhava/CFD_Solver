import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


@cocotb.test()
async def test_superstep_controller(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    dut.rst_n.value = 0
    dut.start.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1

    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    seen_phase_ids = []
    seen_barriers = 0
    seen_phase_done = 0

    for _ in range(12):
        await RisingEdge(dut.clk)
        seen_phase_ids.append(int(dut.phase_id.value))
        seen_barriers += int(dut.barrier_hit.value)
        seen_phase_done += int(dut.phase_done.value)

    assert int(dut.busy.value) in (0, 1)
    assert 1 in seen_phase_ids
    assert 2 in seen_phase_ids
    assert 3 in seen_phase_ids
    assert seen_barriers >= 1
    assert seen_phase_done >= 1