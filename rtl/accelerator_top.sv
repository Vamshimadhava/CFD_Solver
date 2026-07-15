module accelerator_top #(
    parameter int PIPE_DEPTH = 4,
    parameter int CYCLE_BUDGET = 8
) (
    input  logic        clk,
    input  logic        rst_n,

    input  logic        start,
    input  logic        in_valid,
    input  logic        out_ready,

    input  logic [63:0] center,
    input  logic [63:0] east,
    input  logic [63:0] west,
    input  logic [63:0] north,
    input  logic [63:0] south,
    input  logic [63:0] top,
    input  logic [63:0] bottom,

    output logic        busy,
    output logic        phase_done,
    output logic        barrier_hit,
    output logic [1:0]  phase_id,
    output logic        out_valid,
    output logic [63:0] result
);

    logic [31:0] cycle_count;
    logic        tile_in_ready;
    logic        tile_out_valid;
    logic [63:0] tile_result;
    logic        compute_phase;

    superstep_controller #(
        .CYCLE_BUDGET(CYCLE_BUDGET)
    ) u_controller (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .busy(busy),
        .phase_done(phase_done),
        .barrier_hit(barrier_hit),
        .cycle_count(cycle_count),
        .phase_id(phase_id)
    );

    assign compute_phase = (phase_id == 2'd1);

    phase_locked_tile_engine #(
        .PIPE_DEPTH(PIPE_DEPTH)
    ) u_tile_engine (
        .clk(clk),
        .rst_n(rst_n),
        .in_valid(in_valid && compute_phase),
        .in_ready(tile_in_ready),
        .center(center),
        .east(east),
        .west(west),
        .north(north),
        .south(south),
        .top(top),
        .bottom(bottom),
        .out_valid(tile_out_valid),
        .out_ready(out_ready),
        .result(tile_result)
    );

    assign out_valid = tile_out_valid;
    assign result = tile_result;

    // The wrapper is intentionally thin: it exposes a single compute phase
    // controlled by the superstep state machine. Later we can add explicit
    // exchange/buffer management here without changing the kernel contract.

endmodule