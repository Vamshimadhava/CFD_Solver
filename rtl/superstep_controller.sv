module superstep_controller #(
    parameter int CYCLE_BUDGET = 1024
) (
    input  logic clk,
    input  logic rst_n,

    input  logic start,
    output logic busy,
    output logic phase_done,
    output logic barrier_hit,

    output logic [31:0] cycle_count,
    output logic [1:0]   phase_id
);

    typedef enum logic [1:0] {
        PHASE_IDLE   = 2'd0,
        PHASE_COMPUTE= 2'd1,
        PHASE_EXCHANGE=2'd2,
        PHASE_BARRIER= 2'd3
    } phase_state_t;

    phase_state_t state;
    logic [31:0]  local_cycle_count;

    assign busy = (state != PHASE_IDLE);
    assign cycle_count = local_cycle_count;
    assign phase_id = state;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= PHASE_IDLE;
            local_cycle_count <= '0;
            phase_done <= 1'b0;
            barrier_hit <= 1'b0;
        end else begin
            phase_done <= 1'b0;
            barrier_hit <= 1'b0;

            case (state)
                PHASE_IDLE: begin
                    local_cycle_count <= '0;
                    if (start) begin
                        state <= PHASE_COMPUTE;
                    end
                end

                PHASE_COMPUTE: begin
                    if (local_cycle_count == CYCLE_BUDGET - 1) begin
                        state <= PHASE_EXCHANGE;
                        local_cycle_count <= '0;
                        phase_done <= 1'b1;
                    end else begin
                        local_cycle_count <= local_cycle_count + 32'd1;
                    end
                end

                PHASE_EXCHANGE: begin
                    barrier_hit <= 1'b1;
                    state <= PHASE_BARRIER;
                end

                PHASE_BARRIER: begin
                    phase_done <= 1'b1;
                    state <= PHASE_IDLE;
                end

                default: state <= PHASE_IDLE;
            endcase
        end
    end

endmodule