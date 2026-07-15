module phase_locked_tile_engine #(
    parameter int PIPE_DEPTH = 4
) (
    input  logic        clk,
    input  logic        rst_n,

    input  logic        in_valid,
    output logic        in_ready,

    input  logic [63:0] center,
    input  logic [63:0] east,
    input  logic [63:0] west,
    input  logic [63:0] north,
    input  logic [63:0] south,
    input  logic [63:0] top,
    input  logic [63:0] bottom,

    output logic        out_valid,
    input  logic        out_ready,
    output logic [63:0] result
);

    typedef struct packed {
        logic [63:0] center;
        logic [63:0] east;
        logic [63:0] west;
        logic [63:0] north;
        logic [63:0] south;
        logic [63:0] top;
        logic [63:0] bottom;
    } stencil_packet_t;

    logic [PIPE_DEPTH-1:0] valid_pipe;
    logic [63:0]            result_pipe [PIPE_DEPTH];
    stencil_packet_t        packet_pipe [PIPE_DEPTH];
    logic [31:0]            cycle_count;
    logic [31:0]            phase_tag_pipe [PIPE_DEPTH];

    assign in_ready = 1'b1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_pipe <= '0;
            result     <= '0;
            cycle_count <= '0;
        end else begin
            real center_r;
            real east_r;
            real west_r;
            real north_r;
            real south_r;
            real top_r;
            real bottom_r;
            real result_r;

            // Stage 0 captures the 7-lane stencil packet.
            valid_pipe[0]   <= in_valid;
            packet_pipe[0]  <= '{center, east, west, north, south, top, bottom};
            phase_tag_pipe[0] <= cycle_count;

            center_r  = $bitstoreal(center);
            east_r    = $bitstoreal(east);
            west_r    = $bitstoreal(west);
            north_r   = $bitstoreal(north);
            south_r   = $bitstoreal(south);
            top_r     = $bitstoreal(top);
            bottom_r  = $bitstoreal(bottom);
            result_r  = (east_r - west_r) + (north_r - south_r) + (top_r - bottom_r);
            result_pipe[0] <= $realtobits(result_r);

            for (int stage = 1; stage < PIPE_DEPTH; stage++) begin
                valid_pipe[stage]  <= valid_pipe[stage - 1];
                packet_pipe[stage] <= packet_pipe[stage - 1];
                result_pipe[stage] <= result_pipe[stage - 1];
                phase_tag_pipe[stage] <= phase_tag_pipe[stage - 1];
            end

            if (out_ready || !out_valid) begin
                result <= result_pipe[PIPE_DEPTH - 1];
            end

            cycle_count <= cycle_count + 32'd1;
        end
    end

    assign out_valid = valid_pipe[PIPE_DEPTH - 1];

endmodule
