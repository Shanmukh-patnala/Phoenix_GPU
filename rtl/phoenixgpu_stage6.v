`timescale 1ns/1ps
// ============================================================================
//  PHOENIXGPU - STAGE 4: complete geometry pipeline + completed raster features
//
//  Pipeline (per 3D triangle, command 0x5C):
//
//   model matrix (3x4, Q8.8) -> view matrix (3x4, Q8.8) -> near/far classify
//     -> face normal (world space) -> Lambert lighting (flat)
//     -> NEAR-PLANE CLIP (Sutherland-Hodgman, 3 -> 3 or 4 verts, UV interpolated)
//     -> fan-triangulate -> perspective projection (per-axis focal, viewport centre)
//     -> screen-side trivial reject -> back-face cull -> rasterizer
//     -> perspective-correct Z/U/V -> Z-test -> texture * colour -> framebuffer
//
//  What is new vs Stage 3 (same top-level ports, same legacy register map):
//   * gpu_mat_xform: real 3x4 matrix unit, used twice (Model, then View).
//     Legacy 0x60/0x64/0x68 (Y-rotation + translation) now just load the
//     MODEL matrix, so old command streams behave identically.
//   * gpu_3d_transform: perspective projection with programmable focal_x /
//     focal_y / centre / near (was hard-wired 256 / 320,240 / 64).
//   * Near-plane clipping replaces "reject the whole triangle if any vertex
//     is behind the camera". Far-plane trivial reject. Off-screen trivial reject.
//   * Render-state register (0x94): depth-test / texture / lighting enables.
//   * Perspective-correct interpolation (already in Stage 3 raster) is now
//     validated against a floating-point reference in the testbench.
//
//  Register map additions (host_addr is 8 bits):
//     0x80  focal        [15:0]=focal_x  [31:16]=focal_y     (default 256,256)
//     0x84  centre       [15:0]=cx       [31:16]=cy          (default 320,240)
//     0x88  near/far     [15:0]=near_z   [31:16]=far_z       (default 64,32000)
//     0x94  render state bit0=Z-test  bit1=texture  bit2=lighting (default 111)
//     0x9C  load identity bit0=model matrix, bit1=view matrix
//     0xA0..0xCC  model matrix, 12 words, [15:0] signed Q8.8, row-major 3x4
//                 (m00 m01 m02 tx | m10 m11 m12 ty | m20 m21 m22 tz)
//     0xD0..0xFC  view  matrix, same layout
//     (tx,ty,tz are integer units, added after the >>8, exactly like the
//      legacy translate.)
// ============================================================================

// ---------------------------------------------------------------- VGA timing
module vga_timing_controller (
    input  wire clk_25mhz, input wire rst_n,
    output reg hsync, output reg vsync, output wire video_active,
    output reg [9:0] pixel_x, output reg [9:0] pixel_y);
    localparam H_VISIBLE=640, H_FRONT=16, H_SYNC=96, H_TOTAL=800;
    localparam V_VISIBLE=480, V_FRONT=10, V_SYNC=2,  V_TOTAL=525;
    reg [9:0] h_count, v_count;
    always @(posedge clk_25mhz or negedge rst_n) begin
        if (!rst_n) begin h_count<=0; v_count<=0; end
        else if (h_count == H_TOTAL-1) begin
            h_count <= 0;
            v_count <= (v_count == V_TOTAL-1) ? 10'd0 : v_count + 10'd1;
        end else h_count <= h_count + 10'd1;
    end
    always @(*) begin
        pixel_x = (h_count < H_VISIBLE) ? h_count : 10'd0;
        pixel_y = (v_count < V_VISIBLE) ? v_count : 10'd0;
    end
    assign video_active = (h_count < H_VISIBLE) && (v_count < V_VISIBLE);
    always @(*) hsync = ~((h_count >= H_VISIBLE+H_FRONT) && (h_count < H_VISIBLE+H_FRONT+H_SYNC));
    always @(*) vsync = ~((v_count >= V_VISIBLE+V_FRONT) && (v_count < V_VISIBLE+V_FRONT+V_SYNC));
endmodule

// ------------------------------------------------------------ 3x4 matrix unit
// out = ((m_r0*x + m_r1*y + m_r2*z + 128) >>> 8) + t_r, saturated to +-32767.
// mat[16*k +: 16], k = row*4 + col, col 3 = translation.
module gpu_mat_xform (
    input wire clk, input wire rst_n,
    input wire signed [15:0] x, y, z, input wire valid,
    input wire [191:0] mat,
    output reg signed [15:0] ox, oy, oz, output reg output_valid);

    function signed [15:0] row;
        input signed [15:0] a, b, c, t;
        input signed [15:0] px, py, pz;
        reg signed [34:0] acc;   // F5 fix: was 32 bits; the sum of three 16x16 products can reach 3*2^30 and wrapped BEFORE the +-32767 saturation
        begin
            acc = a*px + b*py + c*pz + 35'sd128;
            acc = (acc >>> 8) + t;
            if (acc > 35'sd32767)       row = 16'sd32767;
            else if (acc < -35'sd32767) row = -16'sd32767;
            else                        row = acc[15:0];
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin ox<=0; oy<=0; oz<=0; output_valid<=0; end
        else begin
            output_valid <= valid;
            if (valid) begin
                ox <= row(mat[15:0],   mat[31:16],  mat[47:32],  mat[63:48],  x, y, z);
                oy <= row(mat[79:64],  mat[95:80],  mat[111:96], mat[127:112], x, y, z);
                oz <= row(mat[143:128],mat[159:144],mat[175:160],mat[191:176], x, y, z);
            end
        end
    end
endmodule

// Legacy Y-rotation module (kept so old testbenches that instantiate it still
// elaborate; the command processor now uses gpu_mat_xform for both stages).
module gpu_3d_rotate_y_v2 (
    input wire clk, input wire rst_n,
    input wire signed [15:0] cos_val, sin_val,
    input wire signed [15:0] world_x, world_y, world_z, input wire valid,
    output reg signed [15:0] rotated_x, rotated_y, rotated_z, output reg output_valid);
    wire signed [31:0] new_x = world_x*cos_val + world_z*sin_val + 32'sd128;
    wire signed [31:0] new_z = world_z*cos_val - world_x*sin_val + 32'sd128;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin rotated_x<=0; rotated_y<=0; rotated_z<=0; output_valid<=0; end
        else begin
            output_valid <= valid;
            if (valid) begin
                rotated_x <= new_x >>> 8; rotated_y <= world_y; rotated_z <= new_z >>> 8;
            end
        end
    end
endmodule

// ------------------------------------------------------------ Perspective projection
// screen = centre + eye*focal/z  (rounded to nearest, ties away from zero),
// +Y is down. Vertices with z < near_z are flagged vertex_ok=0.
module gpu_3d_transform (
    input wire clk, input wire rst_n,
    input wire signed [15:0] world_x, world_y, world_z, input wire valid,
    input wire signed [15:0] focal_x, focal_y, center_x, center_y, near_z,
    output reg signed [15:0] screen_x, output reg signed [15:0] screen_y,
    output reg [15:0] screen_z,
    output reg vertex_ok,
    output reg output_valid);
    localparam signed [31:0] SAT = 30000;
    function signed [15:0] sat16; input signed [31:0] v;
        begin
            if (v > SAT) sat16 = 16'sd30000;
            else if (v < -SAT) sat16 = -16'sd30000;
            else sat16 = v[15:0];
        end
    endfunction

    reg               div_start;
    reg  signed [31:0] div_dividend, div_divisor;
    wire              div_busy, div_done;
    wire signed [31:0] div_quotient;
    div_signed_seq #(.WIDTH(32)) u_persp_div (
        .clk(clk), .rst_n(rst_n), .start(div_start),
        .dividend(div_dividend), .divisor(div_divisor),
        .busy(div_busy), .done(div_done), .quotient(div_quotient)
    );

    localparam T_IDLE=0, T_DIVX_ISSUE=1, T_DIVX_WAIT=2, T_DIVY_ISSUE=3, T_DIVY_WAIT=4, T_PUBLISH=5;
    reg [2:0] state;
    reg signed [31:0] zz, ex_r, ey_r;
    reg signed [15:0] fx_r, fy_r, cx_r, cy_r;
    reg [15:0] z_r;
    reg signed [31:0] rx_result, ry_result;

    wire signed [31:0] numx = ex_r * fx_r;
    wire signed [31:0] numy = ey_r * fy_r;
    wire signed [31:0] biased_numx = (numx>=0) ? (numx + (zz>>>1)) : -((-numx) + (zz>>>1));
    wire signed [31:0] biased_numy = (numy>=0) ? (numy + (zz>>>1)) : -((-numy) + (zz>>>1));

    always @(*) begin
        case (state)
            T_DIVX_ISSUE: begin div_dividend = biased_numx; div_divisor = zz; end
            T_DIVY_ISSUE: begin div_dividend = biased_numy; div_divisor = zz; end
            default:      begin div_dividend = 32'sd0;      div_divisor = 32'sd1; end
        endcase
        div_start = (state==T_DIVX_ISSUE) || (state==T_DIVY_ISSUE);
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            screen_x<=0; screen_y<=0; screen_z<=0; vertex_ok<=0; output_valid<=0;
            state<=T_IDLE; zz<=0; ex_r<=0; ey_r<=0; z_r<=0;
            fx_r<=0; fy_r<=0; cx_r<=0; cy_r<=0; rx_result<=0; ry_result<=0;
        end else begin
            output_valid <= 1'b0;
            case (state)
            T_IDLE: if (valid) begin
                if (world_z < near_z) begin
                    screen_x<=0; screen_y<=0; screen_z<=0; vertex_ok<=0;
                    output_valid<=1'b1;
                end else begin
                    zz<=world_z; ex_r<=world_x; ey_r<=world_y; z_r<=world_z;
                    fx_r<=focal_x; fy_r<=focal_y; cx_r<=center_x; cy_r<=center_y;
                    state<=T_DIVX_ISSUE;
                end
            end
            T_DIVX_ISSUE: state <= T_DIVX_WAIT;
            T_DIVX_WAIT:  if (div_done) begin rx_result<=div_quotient; state<=T_DIVY_ISSUE; end
            T_DIVY_ISSUE: state <= T_DIVY_WAIT;
            T_DIVY_WAIT:  if (div_done) begin ry_result<=div_quotient; state<=T_PUBLISH; end
            T_PUBLISH: begin
                screen_x <= sat16(cx_r + rx_result);
                screen_y <= sat16(cy_r + ry_result);      // +Y is down
                screen_z <= z_r;
                vertex_ok <= 1'b1;
                output_valid <= 1'b1;
                state <= T_IDLE;
            end
            default: state <= T_IDLE;
            endcase
        end
    end
endmodule

// ------------------------------------------------------------ Back-face cull
module gpu_3d_backface_cull (
    input wire signed [15:0] x0, y0, x1, y1, x2, y2,
    output wire front_facing, output wire back_facing,
    output wire signed [34:0] signed_area);
    wire signed [34:0] dx01 = x1-x0, dy01 = y1-y0, dx02 = x2-x0, dy02 = y2-y0;
    assign signed_area  = dx01*dy02 - dy01*dx02;
    assign front_facing = (signed_area < 0);
    assign back_facing  = (signed_area > 0);
endmodule

// ------------------------------------------------------------ Lambert lighting
module gpu_lighting_unit (
    input  wire clk, input wire rst_n, input wire valid,
    input  wire signed [7:0] normal_x, normal_y, normal_z,
    input  wire signed [7:0] light_x, light_y, light_z,
    input  wire [7:0] color_r, color_g, color_b,
    input  wire [7:0] ambient,
    output reg [7:0] shaded_r, shaded_g, shaded_b,
    output reg [7:0] intensity,
    output reg output_valid);
    reg signed [17:0] dot_product, diffuse, light_level;
    reg [15:0] rgb_r_mult, rgb_g_mult, rgb_b_mult;
    integer r_temp, g_temp, b_temp;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            shaded_r<=0; shaded_g<=0; shaded_b<=0; intensity<=0; output_valid<=0;
        end else begin
            output_valid <= 1'b0;
            if (valid) begin
                dot_product = normal_x*light_x + normal_y*light_y + normal_z*light_z;
                diffuse = dot_product >>> 7;
                if (diffuse < 0) diffuse = 0;
                light_level = diffuse + ambient;
                if (light_level > 255) light_level = 255;
                if (light_level < 0)   light_level = 0;
                intensity <= light_level[7:0];
                rgb_r_mult = color_r * light_level[7:0];
                rgb_g_mult = color_g * light_level[7:0];
                rgb_b_mult = color_b * light_level[7:0];
                r_temp = ((rgb_r_mult + 127) + 1 + ((rgb_r_mult + 127) >> 8)) >> 8;
                g_temp = ((rgb_g_mult + 127) + 1 + ((rgb_g_mult + 127) >> 8)) >> 8;
                b_temp = ((rgb_b_mult + 127) + 1 + ((rgb_b_mult + 127) >> 8)) >> 8;
                if (r_temp > 255) r_temp = 255;
                if (g_temp > 255) g_temp = 255;
                if (b_temp > 255) b_temp = 255;
                shaded_r <= r_temp[7:0]; shaded_g <= g_temp[7:0]; shaded_b <= b_temp[7:0];
                output_valid <= 1'b1;
            end
        end
    end
endmodule

// ============================================================================
// PROGRAMMABLE SHADER CORE (Stage 6)
//   A tiny scalar microcoded ALU, shared design instantiated twice: once as
//   the vertex shader (in gpu_command_processor_lit, operating once per
//   vertex on eye-space position) and once as the fragment shader (in
//   advanced_gpu_pipeline, operating once per surviving pixel on the
//   texture-modulated colour). 8 x 16-bit signed registers, a 32-word
//   host-loadable program store, single-cycle fetch+execute (the 32-entry
//   program store is combinationally read, same design rationale as
//   texture_mem was at 64 words in Stage 2/3: too small to be a BRAM-
//   inference concern). A fixed 48-step safety cap guarantees the core
//   can never hang the pipeline on a runaway/missing-HALT program.
//
//   Instruction word (32 bits):  [31:28]=op [27:25]=rd [24:22]=rs1
//                                 [21:19]=rs2 [18:0]=imm (signed)
//   imm is reused as: a 16-bit immediate (MOVI), a 4-bit shift amount
//   (SHL/SHR, imm[3:0]), or a 5-bit program address (BLT/JMP, imm[4:0]).
//
//   0 NOP    1 MOV rd,rs1        2 MOVI rd,#imm      3 ADD rd,rs1,rs2
//   4 SUB    5 MUL (Q8.8: (rs1*rs2)>>>8)              6 AND   7 OR   8 XOR
//   9 SHL rd,rs1,#imm[3:0]      10 SHR (arithmetic)   11 MIN  12 MAX
//   13 BLT rs1,rs2,#imm[4:0] (PC<-imm if rs1<rs2)     14 JMP #imm[4:0]
//   15 HALT
// ============================================================================
module gpu_shader_core #(parameter PROG_WORDS = 32) (
    input wire clk, input wire rst_n,
    input wire prog_we, input wire [4:0] prog_waddr, input wire [31:0] prog_wdata,
    input wire start,
    input wire signed [15:0] in0, in1, in2, in3, in4, in5, in6, in7,
    output wire busy, output reg done,
    output wire signed [15:0] out0, out1, out2, out3, out4, out5, out6, out7
);
    reg [31:0] prog [0:PROG_WORDS-1];
    always @(posedge clk) if (prog_we) prog[prog_waddr] <= prog_wdata;

    reg signed [15:0] regs [0:7];
    reg [4:0] pc;
    reg [5:0] step_count;
    localparam S_IDLE = 1'b0, S_RUN = 1'b1;
    reg state;
    assign busy = (state == S_RUN);
    assign {out0,out1,out2,out3,out4,out5,out6,out7} =
           {regs[0],regs[1],regs[2],regs[3],regs[4],regs[5],regs[6],regs[7]};

    wire [31:0] instr = prog[pc];
    wire [3:0]  op  = instr[31:28];
    wire [2:0]  rd  = instr[27:25];
    wire [2:0]  rs1 = instr[24:22];
    wire [2:0]  rs2 = instr[21:19];
    wire signed [18:0] imm = instr[18:0];
    wire signed [15:0] va = regs[rs1];
    wire signed [15:0] vb = regs[rs2];
    localparam OP_NOP=4'd0, OP_MOV=4'd1, OP_MOVI=4'd2, OP_ADD=4'd3, OP_SUB=4'd4,
               OP_MUL=4'd5, OP_AND=4'd6, OP_OR=4'd7, OP_XOR=4'd8, OP_SHL=4'd9,
               OP_SHR=4'd10, OP_MIN=4'd11, OP_MAX=4'd12, OP_BLT=4'd13, OP_JMP=4'd14, OP_HALT=4'd15;

    wire signed [31:0] mul_full = va * vb;
    reg signed [15:0] alu_r;
    reg is_branch, is_writeback;
    always @(*) begin
        alu_r = 16'sd0; is_branch = 1'b0; is_writeback = 1'b0;
        case (op)
            OP_MOV:  begin alu_r = va;              is_writeback = 1'b1; end
            OP_MOVI: begin alu_r = imm[15:0];        is_writeback = 1'b1; end
            OP_ADD:  begin alu_r = va + vb;          is_writeback = 1'b1; end
            OP_SUB:  begin alu_r = va - vb;          is_writeback = 1'b1; end
            OP_MUL:  begin alu_r = mul_full >>> 8;  is_writeback = 1'b1; end   // F6 fix: full-precision product (was truncated to 16 bits before the shift: 1.0*1.0 gave 0)
            OP_AND:  begin alu_r = va & vb;          is_writeback = 1'b1; end
            OP_OR:   begin alu_r = va | vb;          is_writeback = 1'b1; end
            OP_XOR:  begin alu_r = va ^ vb;          is_writeback = 1'b1; end
            OP_SHL:  begin alu_r = va <<< imm[3:0];  is_writeback = 1'b1; end
            OP_SHR:  begin alu_r = va >>> imm[3:0];  is_writeback = 1'b1; end
            OP_MIN:  begin alu_r = (va<vb) ? va:vb;  is_writeback = 1'b1; end
            OP_MAX:  begin alu_r = (va>vb) ? va:vb;  is_writeback = 1'b1; end
            OP_BLT:  begin is_branch = (va < vb); end
            OP_JMP:  begin is_branch = 1'b1; end
            default: ;
        endcase
    end

    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; pc<=0; done<=0; step_count<=0;
            for (k=0;k<8;k=k+1) regs[k]<=0;
        end else begin
            done <= 1'b0;
            case (state)
            S_IDLE: if (start) begin
                regs[0]<=in0; regs[1]<=in1; regs[2]<=in2; regs[3]<=in3;
                regs[4]<=in4; regs[5]<=in5; regs[6]<=in6; regs[7]<=in7;
                pc<=0; step_count<=0; state<=S_RUN;
            end
            S_RUN: begin
                if (op==OP_HALT || step_count==6'd48) begin
                    state<=S_IDLE; done<=1'b1;
                end else begin
                    if (is_writeback) regs[rd] <= alu_r;
                    pc <= is_branch ? imm[4:0] : (pc + 5'd1);
                    step_count <= step_count + 6'd1;
                end
            end
            default: state<=S_IDLE;
            endcase
        end
    end
endmodule

// ============================================================================
// RASTER + Z-BUFFER + FRAMEBUFFER + CLEAR + TEXTURE
//   Stage 6 changes: texture memory expanded 64->256 texels (16x16) and
//   converted to a registered (BRAM-style) read port; per-triangle-setup
//   and per-pixel Z/U/V divisions parallelized across 3 divider instances
//   each (was 1 shared divider, sequential -- see the performance-notes
//   comment above the divider instances below); a programmable fragment
//   shader stage; POINT and LINE primitives.
// ============================================================================
module advanced_gpu_pipeline (
    input wire clk, input wire rst_n,
    input wire start,
    input wire [1:0] prim_type,           // 0=triangle 1=point 2=line
    input wire signed [15:0] x0, y0, input wire [15:0] z0, input wire [7:0] u0, v0,
    input wire signed [15:0] x1, y1, input wire [15:0] z1, input wire [7:0] u1, v1,
    input wire signed [15:0] x2, y2, input wire [15:0] z2, input wire [7:0] u2, v2,
    input wire [31:0] vertex_color,
    input wire clear_start,
    input wire [31:0] clear_color,
    input wire tex_we,
    input wire [7:0] tex_waddr,
    input wire [31:0] tex_wdata,
    input wire z_enable,
    input wire tex_enable,
    input wire fshader_enable,
    input wire fs_prog_we, input wire [4:0] fs_prog_waddr, input wire [31:0] fs_prog_wdata,
    input wire [18:0] fb_raddr,
    output reg [31:0] fb_rdata,
    output wire busy, output reg done,
    output reg [31:0] stat_pix_written, output reg [31:0] stat_pix_zfail,
    output reg [31:0] stat_tri_raster);
    localparam integer FB_W=640, FB_H=480, FB_SIZE=640*480;

    reg [31:0] framebuffer [0:FB_SIZE-1];
    reg [15:0] zbuffer     [0:FB_SIZE-1];
    // Stage 6: texture memory 64 -> 256 texels (16x16, {v[7:4],u[7:4]}).
    // At 256 entries a combinational read is a real BRAM-inference risk on
    // real hardware (the header comments for texture_mem at 64 words in
    // earlier stages explicitly reasoned the opposite way), so this is now
    // a genuine registered (synchronous) read port, same two-always-block
    // template as the framebuffer/zbuffer: address sampled one cycle, data
    // available the next. That costs one extra pixel-pipeline drain cycle
    // (RS_PX_TEXFETCH below), negligible next to the ~66-cycle divider.
    reg [31:0] texture_mem [0:255];

    integer i;
    initial for (i=0;i<256;i=i+1) texture_mem[i]=32'hFFFFFFFF;

    reg signed [15:0] rx0, ry0, rx1, ry1, rx2, ry2;
    reg [7:0] ru0, rv0, ru1, rv1, ru2, rv2;
    reg [31:0] rcolor;
    reg signed [63:0] area_r, iz0, iz1, iz2, uz0, uz1, uz2, vz0, vz1, vz2;
    reg [15:0] zz0_r, zz1_r, zz2_r;
    reg signed [15:0] min_x, max_x, min_y, max_y, cur_x, cur_y;

    // ---- performance: 3 parallel dividers instead of 1 shared/sequential --
    // div_signed_seq has FIXED latency (a WIDTH-iteration shift-subtract
    // restoring divider -- no early exit), so 3 divisions issued together
    // always finish on the exact same cycle. Stage 5 ran the 3 per-triangle
    // "1/z" setup divisions, and the 3 per-pixel Z/U/V divisions, one at a
    // time on a single shared divider (~3x67=~201 cycles each phase). Here
    // each phase uses 3 divider instances in parallel (one shared trio,
    // reused for both the setup phase and the per-pixel phase, since the
    // two phases never overlap in time) -- ~67 cycles each phase, a ~3x cut
    // in exactly the two costs that dominate render time, with IDENTICAL
    // per-division math (same restoring-divider algorithm, just replicated
    // hardware), so it is bit-exact vs. Stage 5 -- zero precision risk.
    reg  signed [63:0] divA_dividend, divA_divisor, divB_dividend, divB_divisor, divC_dividend, divC_divisor;
    wire divA_start, divB_start, divC_start;
    wire divA_done, divB_done, divC_done;
    wire signed [63:0] divA_q, divB_q, divC_q;
    div_signed_seq #(.WIDTH(64)) u_divA (.clk(clk), .rst_n(rst_n), .start(divA_start),
        .dividend(divA_dividend), .divisor(divA_divisor), .busy(), .done(divA_done), .quotient(divA_q));
    div_signed_seq #(.WIDTH(64)) u_divB (.clk(clk), .rst_n(rst_n), .start(divB_start),
        .dividend(divB_dividend), .divisor(divB_divisor), .busy(), .done(divB_done), .quotient(divB_q));
    div_signed_seq #(.WIDTH(64)) u_divC (.clk(clk), .rst_n(rst_n), .start(divC_start),
        .dividend(divC_dividend), .divisor(divC_divisor), .busy(), .done(divC_done), .quotient(divC_q));

    reg signed [63:0] z_result, u_result, v_result;

    // ---- edge functions + top-left fill rule ------------------------------
    wire signed [63:0] cx = cur_x, cy = cur_y;
    wire signed [63:0] X0=rx0, Y0=ry0, X1=rx1, Y1=ry1, X2=rx2, Y2=ry2;
    wire signed [63:0] dx0 = X1-X0, dy0 = Y1-Y0;
    wire signed [63:0] dx1 = X2-X1, dy1 = Y2-Y1;
    wire signed [63:0] dx2 = X0-X2, dy2 = Y0-Y2;
    wire signed [63:0] e0 = dx0*(cy-Y0) - dy0*(cx-X0);
    wire signed [63:0] e1 = dx1*(cy-Y1) - dy1*(cx-X1);
    wire signed [63:0] e2 = dx2*(cy-Y2) - dy2*(cx-X2);
    function automatic is_topleft; input signed [63:0] dx, dy;
        is_topleft = (dy < 0) || (dy == 0 && dx > 0);
    endfunction
    function automatic edge_ok; input signed [63:0] e, dx, dy; input areapos;
        reg signed [63:0] es;
        begin
            es = areapos ? e : -e;
            edge_ok = (es > 0) || (es == 0 && is_topleft(dx, dy));
        end
    endfunction
    wire areapos = (area_r > 0);
    wire in_tri = edge_ok(e0,dx0,dy0,areapos) && edge_ok(e1,dx1,dy1,areapos) && edge_ok(e2,dx2,dy2,areapos);
    wire signed [63:0] a_den = e1*iz0 + e2*iz1 + e0*iz2;
    wire signed [63:0] u_num = e1*uz0 + e2*uz1 + e0*uz2;
    wire signed [63:0] v_num = e1*vz0 + e2*vz1 + e0*vz2;
    wire signed [63:0] z_num = (64'sd1 <<< 22) * area_r;
    wire den_ok = (a_den != 0);
    wire [18:0] pix_addr = cur_y*19'd640 + cur_x;

    wire [15:0] pix_z = (z_result < 0) ? 16'd0 : (z_result > 65535) ? 16'hFFFF : z_result[15:0];
    wire [7:0]  pix_u = (u_result < 0) ? 8'd0  : (u_result > 255)   ? 8'hFF   : u_result[7:0];
    wire [7:0]  pix_v = (v_result < 0) ? 8'd0  : (v_result > 255)   ? 8'hFF   : v_result[7:0];
    reg  [31:0] tex_rdata;
    always @(posedge clk) tex_rdata <= texture_mem[{pix_v[7:4], pix_u[7:4]}];
    wire [31:0] texel = tex_enable ? tex_rdata : 32'hFFFFFFFF;
    wire [15:0] m_a = texel[31:24]*rcolor[31:24], m_r = texel[23:16]*rcolor[23:16];
    wire [15:0] m_g = texel[15:8]*rcolor[15:8],    m_b = texel[7:0]*rcolor[7:0];
    wire [15:0] q_a = (m_a + 16'd1 + (m_a>>8)) >> 8;
    wire [15:0] q_r = (m_r + 16'd1 + (m_r>>8)) >> 8;
    wire [15:0] q_g = (m_g + 16'd1 + (m_g>>8)) >> 8;
    wire [15:0] q_b = (m_b + 16'd1 + (m_b>>8)) >> 8;
    wire [31:0] frag = {q_a[7:0], q_r[7:0], q_g[7:0], q_b[7:0]};

    // ---- programmable fragment shader --------------------------------------
    // Inputs: frag A,R,G,B (post texture-modulate), the interpolated depth's
    // upper byte, and the pixel's screen Y (for e.g. scanline effects).
    // Outputs (when fshader_enable): the final A,R,G,B written to the
    // framebuffer, replacing `frag`.
    reg fs_start;
    reg signed [15:0] fs_in0, fs_in1, fs_in2, fs_in3, fs_in4, fs_in5;
    wire fs_busy, fs_done;
    wire signed [15:0] fs_out0, fs_out1, fs_out2, fs_out3;
    gpu_shader_core #(.PROG_WORDS(32)) u_fshader (
        .clk(clk), .rst_n(rst_n),
        .prog_we(fs_prog_we), .prog_waddr(fs_prog_waddr), .prog_wdata(fs_prog_wdata),
        .start(fs_start),
        .in0(fs_in0), .in1(fs_in1), .in2(fs_in2), .in3(fs_in3), .in4(fs_in4), .in5(fs_in5),
        .in6(16'sd0), .in7(16'sd0),
        .busy(fs_busy), .done(fs_done),
        .out0(fs_out0), .out1(fs_out1), .out2(fs_out2), .out3(fs_out3),
        .out4(), .out5(), .out6(), .out7());

    reg               pipe_valid;
    reg  [18:0]       pipe_addr;
    reg  [15:0]       pipe_z;
    reg  [31:0]       pipe_frag;

    localparam RS_IDLE            = 5'd0,
               RS_SETUP_ISSUE     = 5'd1, RS_SETUP_WAIT     = 5'd2,
               RS_SETUP_FINISH    = 5'd3,
               RS_PX_TEST         = 5'd4,
               RS_PX_DIV_ISSUE    = 5'd5, RS_PX_DIV_WAIT    = 5'd6,
               RS_PX_TEXFETCH     = 5'd7,
               RS_PX_FSHADE_DEC   = 5'd8,
               RS_PX_FSHADE_WAIT  = 5'd9,
               RS_PX_COMMIT       = 5'd10,
               RS_TRI_DRAIN       = 5'd11,
               RS_CLEAR           = 5'd12,
               RS_POINT           = 5'd13,
               RS_LINE_SETUP      = 5'd14,
               RS_LINE_STEP       = 5'd15;
    reg [4:0] state;
    assign busy = (state != RS_IDLE);

    always @(*) begin
        case (state)
            RS_SETUP_ISSUE: begin
                divA_dividend = 64'sd4194304; divA_divisor = {48'd0, zz0_r};
                divB_dividend = 64'sd4194304; divB_divisor = {48'd0, zz1_r};
                divC_dividend = 64'sd4194304; divC_divisor = {48'd0, zz2_r};
            end
            RS_PX_DIV_ISSUE: begin
                divA_dividend = z_num; divA_divisor = a_den;
                divB_dividend = u_num; divB_divisor = a_den;
                divC_dividend = v_num; divC_divisor = a_den;
            end
            default: begin
                divA_dividend=64'sd0; divA_divisor=64'sd1;
                divB_dividend=64'sd0; divB_divisor=64'sd1;
                divC_dividend=64'sd0; divC_divisor=64'sd1;
            end
        endcase
    end
    assign divA_start = (state==RS_SETUP_ISSUE) || (state==RS_PX_DIV_ISSUE);
    assign divB_start = divA_start;
    assign divC_start = divA_start;

    reg  [18:0] zb_raddr;
    reg  [15:0] zb_rdata_int;
    always @(posedge clk) zb_raddr     <= pix_addr;
    always @(posedge clk) zb_rdata_int <= zbuffer[zb_raddr];

    wire raster_we    = pipe_valid && (!z_enable || (pipe_z < zb_rdata_int));
    wire [18:0] raster_waddr = pipe_addr;

    reg [18:0] clear_addr;
    reg [31:0] clear_color_r;

    // ---- POINT / LINE primitives -------------------------------------------
    // Deliberately simple: unconditional writes (no Z-test, no texture),
    // solid vertex_color -- typical usage for these is debug markers and
    // wireframe overlays, not depth-sorted geometry, so this keeps the
    // write-port arbitration and FSM small. A future stage could route
    // these through the same pipe_valid/Z-test path if depth-sorted
    // points/lines are ever needed.
    wire pt_in_range = (x0>=0) && (x0<FB_W) && (y0>=0) && (y0<FB_H);
    reg signed [15:0] lx, ly, ltx, lty, ldx, ldy, lsx, lsy, lerr;
    wire ln_in_range = (lx>=0) && (lx<FB_W) && (ly>=0) && (ly<FB_H);
    wire [18:0] pt_addr = y0*19'd640 + x0;
    wire [18:0] ln_addr = ly*19'd640 + lx;
    reg line_done_flag;

    wire        fb_we    = (state==RS_CLEAR) ? 1'b1 :
                            (state==RS_POINT) ? pt_in_range :
                            (state==RS_LINE_STEP) ? ln_in_range : raster_we;
    wire [18:0] fb_waddr = (state==RS_CLEAR) ? clear_addr :
                            (state==RS_POINT) ? pt_addr :
                            (state==RS_LINE_STEP) ? ln_addr : raster_waddr;
    wire [31:0] fb_wdata = (state==RS_CLEAR) ? clear_color_r :
                            (state==RS_POINT || state==RS_LINE_STEP) ? rcolor : pipe_frag;
    wire        zbuf_we    = (state==RS_CLEAR) ? 1'b1 : raster_we;
    wire [18:0] zbuf_waddr = (state==RS_CLEAR) ? clear_addr  : raster_waddr;
    wire [15:0] zbuf_wdata = (state==RS_CLEAR) ? 16'hFFFF    : pipe_z;

    always @(posedge clk) if (fb_we)   framebuffer[fb_waddr] <= fb_wdata;
    always @(posedge clk) fb_rdata <= framebuffer[fb_raddr];
    always @(posedge clk) if (zbuf_we) zbuffer[zbuf_waddr] <= zbuf_wdata;
    always @(posedge clk) if (tex_we) texture_mem[tex_waddr] <= tex_wdata;

    integer t_minx, t_maxx, t_miny, t_maxy;
    reg signed [63:0] t_area;
    reg signed [15:0] e2v, lerr_delta;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=RS_IDLE; done<=0;
            stat_pix_written<=0; stat_pix_zfail<=0; stat_tri_raster<=0;
            pipe_valid<=0; pipe_addr<=0; pipe_z<=0; pipe_frag<=0;
            clear_addr<=0; clear_color_r<=0;
            iz0<=0; iz1<=0; iz2<=0; uz0<=0; uz1<=0; uz2<=0; vz0<=0; vz1<=0; vz2<=0;
            z_result<=0; u_result<=0; v_result<=0;
            fs_start<=0; fs_in0<=0; fs_in1<=0; fs_in2<=0; fs_in3<=0; fs_in4<=0; fs_in5<=0;
            lx<=0; ly<=0; ltx<=0; lty<=0; ldx<=0; ldy<=0; lsx<=0; lsy<=0; lerr<=0;
        end else begin
            done <= 0;
            fs_start <= 1'b0;
            if (state==RS_PX_COMMIT) begin
                pipe_valid <= 1'b1;
                pipe_addr  <= pix_addr;
                pipe_z     <= pix_z;
                pipe_frag  <= fshader_enable ? {fs_out0[7:0],fs_out1[7:0],fs_out2[7:0],fs_out3[7:0]} : frag;
            end else begin
                pipe_valid <= 1'b0;
            end
            if (pipe_valid) begin
                if (raster_we) stat_pix_written <= stat_pix_written + 1;
                else            stat_pix_zfail   <= stat_pix_zfail + 1;
            end

            case (state)
            RS_IDLE: begin
                if (start && prim_type==2'd0) begin
                    t_minx = (x0<x1)?x0:x1; t_minx = (t_minx<x2)?t_minx:x2;
                    t_maxx = (x0>x1)?x0:x1; t_maxx = (t_maxx>x2)?t_maxx:x2;
                    t_miny = (y0<y1)?y0:y1; t_miny = (t_miny<y2)?t_miny:y2;
                    t_maxy = (y0>y1)?y0:y1; t_maxy = (t_maxy>y2)?t_maxy:y2;
                    if (t_minx<0) t_minx=0;  if (t_miny<0) t_miny=0;
                    if (t_maxx>FB_W-1) t_maxx=FB_W-1;  if (t_maxy>FB_H-1) t_maxy=FB_H-1;
                    t_area = ($signed({{48{x1[15]}},x1}) - $signed({{48{x0[15]}},x0})) *
                             ($signed({{48{y2[15]}},y2}) - $signed({{48{y0[15]}},y0})) -
                             ($signed({{48{y1[15]}},y1}) - $signed({{48{y0[15]}},y0})) *
                             ($signed({{48{x2[15]}},x2}) - $signed({{48{x0[15]}},x0}));
                    if ((t_minx<=t_maxx) && (t_miny<=t_maxy) && (t_area!=0)) begin
                        rx0<=x0; ry0<=y0; rx1<=x1; ry1<=y1; rx2<=x2; ry2<=y2;
                        ru0<=u0; rv0<=v0; ru1<=u1; rv1<=v1; ru2<=u2; rv2<=v2;
                        rcolor<=vertex_color; area_r<=t_area;
                        zz0_r <= (z0==0)?16'd1:z0; zz1_r <= (z1==0)?16'd1:z1; zz2_r <= (z2==0)?16'd1:z2;
                        min_x<=t_minx; max_x<=t_maxx; min_y<=t_miny; max_y<=t_maxy;
                        cur_x<=t_minx; cur_y<=t_miny;
                        stat_tri_raster <= stat_tri_raster + 1;
                        state<=RS_SETUP_ISSUE;
                    end else begin
                        done <= 1;
                    end
                end else if (start && prim_type==2'd1) begin
                    rcolor<=vertex_color;
                    state<=RS_POINT;
                end else if (start && prim_type==2'd2) begin
                    rcolor<=vertex_color;
                    lx<=x0; ly<=y0; ltx<=x1; lty<=y1;
                    ldx<= (x1>=x0) ? (x1-x0) : (x0-x1);
                    ldy<= (y1>=y0) ? (y0-y1) : (y1-y0);   // negative abs(dy)
                    lsx<= (x1>=x0) ? 16'sd1 : -16'sd1;
                    lsy<= (y1>=y0) ? 16'sd1 : -16'sd1;
                    state<=RS_LINE_SETUP;
                end else if (clear_start) begin
                    clear_color_r <= clear_color;
                    clear_addr <= 19'd0;
                    state <= RS_CLEAR;
                end
            end

            RS_SETUP_ISSUE: state<=RS_SETUP_WAIT;
            RS_SETUP_WAIT: if (divA_done) begin iz0<=divA_q; iz1<=divB_q; iz2<=divC_q; state<=RS_SETUP_FINISH; end
            RS_SETUP_FINISH: begin
                uz0<=iz0*ru0; uz1<=iz1*ru1; uz2<=iz2*ru2;
                vz0<=iz0*rv0; vz1<=iz1*rv1; vz2<=iz2*rv2;
                state<=RS_PX_TEST;
            end

            RS_PX_TEST: begin
                if (in_tri && den_ok) begin
                    state <= RS_PX_DIV_ISSUE;
                end else begin
                    if (cur_x < max_x) begin
                        cur_x <= cur_x + 16'sd1;
                    end else begin
                        cur_x <= min_x;
                        if (cur_y < max_y) cur_y <= cur_y + 16'sd1;
                        else                state  <= RS_TRI_DRAIN;
                    end
                end
            end
            RS_PX_DIV_ISSUE: state<=RS_PX_DIV_WAIT;
            RS_PX_DIV_WAIT: if (divA_done) begin
                z_result<=divA_q; u_result<=divB_q; v_result<=divC_q;
                state<=RS_PX_TEXFETCH;
            end
            RS_PX_TEXFETCH: state<=RS_PX_FSHADE_DEC;   // tex_rdata becomes valid this cycle's end
            RS_PX_FSHADE_DEC: begin
                if (fshader_enable) begin
                    fs_in0<={8'd0,q_a[7:0]}; fs_in1<={8'd0,q_r[7:0]};
                    fs_in2<={8'd0,q_g[7:0]}; fs_in3<={8'd0,q_b[7:0]};
                    fs_in4<=$signed({8'd0,pix_z[15:8]}); fs_in5<=$signed({6'd0,cur_y[9:0]});
                    fs_start<=1'b1;
                    state<=RS_PX_FSHADE_WAIT;
                end else begin
                    state<=RS_PX_COMMIT;
                end
            end
            RS_PX_FSHADE_WAIT: if (fs_done) state<=RS_PX_COMMIT;
            RS_PX_COMMIT: begin
                if (cur_x < max_x) begin
                    cur_x <= cur_x + 16'sd1;
                    state <= RS_PX_TEST;
                end else begin
                    cur_x <= min_x;
                    if (cur_y < max_y) begin
                        cur_y <= cur_y + 16'sd1;
                        state <= RS_PX_TEST;
                    end else begin
                        state <= RS_TRI_DRAIN;
                    end
                end
            end
            RS_TRI_DRAIN: begin
                state <= RS_IDLE;
                done  <= 1;
            end
            RS_CLEAR: begin
                if (clear_addr == FB_SIZE-1) begin
                    state <= RS_IDLE;
                    done  <= 1;
                end else begin
                    clear_addr <= clear_addr + 19'd1;
                end
            end
            RS_POINT: begin
                state <= RS_IDLE;
                done  <= 1;
            end
            RS_LINE_SETUP: begin
                lerr <= ldx + ldy;   // ldy already holds -abs(dy)
                state <= RS_LINE_STEP;
            end
            RS_LINE_STEP: begin
                if (lx==ltx && ly==lty) begin
                    state <= RS_IDLE;
                    done  <= 1;
                end else begin
                    // both step conditions can fire together (diagonal step);
                    // accumulate into one scratch var so a simultaneous x AND
                    // y step doesn't lose one of the two error contributions
                    // to a same-cycle nonblocking-assignment race on lerr.
                    e2v = lerr <<< 1;
                    lerr_delta = 16'sd0;
                    if (e2v >= ldy) begin lerr_delta = lerr_delta + ldy; lx <= lx + lsx; end
                    if (e2v <= ldx) begin lerr_delta = lerr_delta + ldx; ly <= ly + lsy; end
                    lerr <= lerr + lerr_delta;
                end
            end
            default: state <= RS_IDLE;
            endcase
        end
    end
endmodule

// ============================================================================
// COMMAND PROCESSOR + GEOMETRY ENGINE  (Stage 4)
// ============================================================================
module gpu_command_processor_lit (
    input wire clk, input wire rst_n,
    input wire host_valid, output wire host_ready,
    input wire [15:0] host_addr, input wire [31:0] host_data,
    output reg pipeline_start,
    output reg [1:0] prim_type,
    output reg signed [15:0] px0, py0, output reg [15:0] pz0, output reg [7:0] pu0, pv0,
    output reg signed [15:0] px1, py1, output reg [15:0] pz1, output reg [7:0] pu1, pv1,
    output reg signed [15:0] px2, py2, output reg [15:0] pz2, output reg [7:0] pu2, pv2,
    output reg [31:0] pcolor,
    input wire pipeline_busy, input wire pipeline_done,
    output reg tex_wr_en, output reg [7:0] tex_wr_addr, output reg [31:0] tex_wr_data,
    output reg pipeline_clear_start, output reg [31:0] clear_color,
    output reg z_enable, output reg tex_enable, output reg fshader_enable,
    output reg fs_prog_we, output reg [4:0] fs_prog_waddr, output reg [31:0] fs_prog_wdata,
    output wire busy, output reg done,
    output reg [31:0] stat_tri_drawn, output reg [31:0] stat_tri_culled, output reg [31:0] stat_tri_clipped,
    output reg [31:0] stat_tri_lit, output reg [31:0] stat_tri_nearclip,
    output reg signed [7:0] dbg_normal_x, dbg_normal_y, dbg_normal_z,
    output reg [7:0] dbg_intensity
);
    // ---- input (model-space) vertices ------------------------------------
    reg signed [15:0] rvx [0:2]; reg signed [15:0] rvy [0:2]; reg signed [15:0] rvz [0:2];
    reg [7:0] rvu [0:2]; reg [7:0] rvv [0:2];
    reg [31:0] material_color; reg cull_enable;
    reg signed [7:0] light_x, light_y, light_z; reg [7:0] ambient;
    reg light_enable, vshader_enable;

    // ---- programmable vertex shader ---------------------------------------
    // Runs once per vertex, after Model*View (on eye-space position), before
    // perspective projection. Inputs: eye X,Y,Z, the material colour's R
    // channel (handy as a general per-draw amplitude/parameter), the vertex
    // index (0/1/2, lets a program vary per-corner), and vertex U. Outputs
    // (when vshader_enable): the eye-space X,Y,Z actually sent to the
    // projection stage, i.e. a genuine per-vertex position/deformation stage.
    reg [4:0] vshader_ptr, fshader_ptr;
    reg [4:0] vs_prog_waddr;   // latched write address, separate from the
                                 // auto-incrementing pointer -- see the note
                                 // at the 16'h104 case below.
    reg vs_prog_we;
    reg [31:0] vs_prog_wdata;
    reg [1:0] vidx;
    reg vs_start;
    wire vs_busy, vs_done;
    wire signed [15:0] vs_out0, vs_out1, vs_out2;
    gpu_shader_core #(.PROG_WORDS(32)) u_vshader (
        .clk(clk), .rst_n(rst_n),
        .prog_we(vs_prog_we), .prog_waddr(vs_prog_waddr), .prog_wdata(vs_prog_wdata),
        .start(vs_start),
        .in0(ex[vidx]), .in1(ey[vidx]), .in2(ez[vidx]),
        .in3($signed({8'd0, material_color[23:16]})), .in4({14'd0, vidx}), .in5($signed({8'd0, rvu[vidx]})),
        .in6(16'sd0), .in7(16'sd0),
        .busy(vs_busy), .done(vs_done),
        .out0(vs_out0), .out1(vs_out1), .out2(vs_out2),
        .out3(), .out4(), .out5(), .out6(), .out7());

    // ---- matrices, projection state --------------------------------------
    reg signed [15:0] mm [0:11];
    reg signed [15:0] vm [0:11];
    reg signed [15:0] focal_x, focal_y, center_x, center_y, near_z, far_z;
    wire [191:0] mm_flat = {mm[11],mm[10],mm[9],mm[8],mm[7],mm[6],mm[5],mm[4],mm[3],mm[2],mm[1],mm[0]};
    wire [191:0] vm_flat = {vm[11],vm[10],vm[9],vm[8],vm[7],vm[6],vm[5],vm[4],vm[3],vm[2],vm[1],vm[0]};

    // ---- per-vertex pipeline data ----------------------------------------
    reg signed [15:0] cwx [0:2]; reg signed [15:0] cwy [0:2]; reg signed [15:0] cwz [0:2]; // world
    reg signed [15:0] ex  [0:2]; reg signed [15:0] ey  [0:2]; reg signed [15:0] ez  [0:2]; // eye
    // clipped polygon (max 4 vertices), eye space + UV
    reg signed [15:0] cpx [0:3]; reg signed [15:0] cpy [0:3]; reg signed [15:0] cpz [0:3];
    reg [7:0] cpu [0:3]; reg [7:0] cpv [0:3];
    // fragment (screen-space triangle handed to the rasterizer)
    reg signed [15:0] sx [0:2]; reg signed [15:0] sy [0:2]; reg [15:0] sz [0:2];
    reg [7:0] fu [0:2]; reg [7:0] fv [0:2];
    reg [7:0] tex_ptr;
    integer k;
    reg is_2d;
    reg [2:0] pn;           // polygon vertex count
    reg [1:0] ei;           // clip edge index
    reg [1:0] cidx;         // clip divide index
    reg [1:0] fi;           // fragment index
    reg [1:0] pj;           // projected vertex within fragment
    reg [1:0] nfrag;
    reg       nearclipped;

    // ---- stage: model / view matrix units ---------------------------------
    reg m_valid, v_valid;
    wire signed [15:0] mx_o, my_o, mz_o; wire m_out_valid;
    wire signed [15:0] vx_o, vy_o, vz_o; wire v_out_valid;
    gpu_mat_xform u_model (.clk(clk), .rst_n(rst_n), .x(rvx[vidx]), .y(rvy[vidx]), .z(rvz[vidx]),
        .valid(m_valid), .mat(mm_flat), .ox(mx_o), .oy(my_o), .oz(mz_o), .output_valid(m_out_valid));
    gpu_mat_xform u_view  (.clk(clk), .rst_n(rst_n), .x(cwx[vidx]), .y(cwy[vidx]), .z(cwz[vidx]),
        .valid(v_valid), .mat(vm_flat), .ox(vx_o), .oy(vy_o), .oz(vz_o), .output_valid(v_out_valid));

    // ---- stage: perspective projection ------------------------------------
    reg trans_valid; reg signed [15:0] trans_in_x, trans_in_y, trans_in_z;
    wire signed [15:0] screen_x_o, screen_y_o; wire [15:0] screen_z_o; wire vtx_ok, trans_out_valid;
    gpu_3d_transform u_transform (.clk(clk), .rst_n(rst_n),
        .world_x(trans_in_x), .world_y(trans_in_y), .world_z(trans_in_z), .valid(trans_valid),
        .focal_x(focal_x), .focal_y(focal_y), .center_x(center_x), .center_y(center_y), .near_z(near_z),
        .screen_x(screen_x_o), .screen_y(screen_y_o), .screen_z(screen_z_o),
        .vertex_ok(vtx_ok), .output_valid(trans_out_valid));

    // ---- back-face cull + trivial screen reject ---------------------------
    wire front_facing, back_facing; wire signed [34:0] cull_area;
    gpu_3d_backface_cull u_cull (.x0(sx[0]), .y0(sy[0]), .x1(sx[1]), .y1(sy[1]), .x2(sx[2]), .y2(sy[2]),
        .front_facing(front_facing), .back_facing(back_facing), .signed_area(cull_area));
    wire off_l = (sx[0]<0)   && (sx[1]<0)   && (sx[2]<0);
    wire off_r = (sx[0]>639) && (sx[1]>639) && (sx[2]>639);
    wire off_t = (sy[0]<0)   && (sy[1]<0)   && (sy[2]<0);
    wire off_b = (sy[0]>479) && (sy[1]>479) && (sy[2]>479);
    wire offscreen = off_l || off_r || off_t || off_b;

    // ---- face normal ------------------------------------------------------
    reg signed [33:0] cross_x, cross_y, cross_z;
    reg signed [33:0] abs_x, abs_y, abs_z, max_abs;
    reg signed [7:0] normal_x, normal_y, normal_z;
    wire signed [15:0] e1x = cwx[1]-cwx[0], e1y = cwy[1]-cwy[0], e1z = cwz[1]-cwz[0];
    wire signed [15:0] e2x = cwx[2]-cwx[0], e2y = cwy[2]-cwy[0], e2z = cwz[2]-cwz[0];

    reg light_valid;
    wire [7:0] lit_r, lit_g, lit_b, lit_intensity; wire lighting_done;
    gpu_lighting_unit u_lighting (.clk(clk), .rst_n(rst_n), .valid(light_valid),
        .normal_x(normal_x), .normal_y(normal_y), .normal_z(normal_z),
        .light_x(light_x), .light_y(light_y), .light_z(light_z),
        .color_r(material_color[23:16]), .color_g(material_color[15:8]), .color_b(material_color[7:0]),
        .ambient(ambient),
        .shaded_r(lit_r), .shaded_g(lit_g), .shaded_b(lit_b),
        .intensity(lit_intensity), .output_valid(lighting_done));

    localparam S_IDLE=0, S_M_START=1, S_M_WAIT=2, S_V_START=3, S_V_WAIT=4, S_NEXT=5,
               S_CLASSIFY=6, S_NORMAL=7,
               S_NORMX_ISSUE=8, S_NORMX_WAIT=9, S_NORMY_ISSUE=10, S_NORMY_WAIT=11,
               S_NORMZ_ISSUE=12, S_NORMZ_WAIT=13, S_LIGHT_START=14, S_LIGHT_WAIT=15,
               S_CLIP_INIT=16, S_CLIP_EDGE=17, S_CLIP_DIV_ISSUE=18, S_CLIP_DIV_WAIT=19, S_CLIP_PUSHI=20,
               S_FRAG_INIT=22, S_PROJ_START=23, S_PROJ_WAIT=24, S_FCULL=25,
               S_DRAW_START=26, S_DRAW_WAIT=27, S_FRAG_NEXT=28, S_CLEAR_START=29, S_CLEAR_WAIT=30,
               S_VSHADE_START=31, S_VSHADE_WAIT=32,
               S_POINT_START=33, S_POINT_WAIT=34, S_LINE_START=35, S_LINE_WAIT=36;
    reg [5:0] state;
    assign host_ready = (state == S_IDLE);
    assign busy = (state != S_IDLE) || pipeline_busy;

    // ---- normal-vector normalize divider -----------------------------------
    wire               ndiv_start = (state==S_NORMX_ISSUE) || (state==S_NORMY_ISSUE) || (state==S_NORMZ_ISSUE);
    reg  signed [63:0] ndiv_dividend;
    wire signed [63:0] ndiv_divisor = {{30{1'b0}}, max_abs};
    wire               ndiv_busy, ndiv_done;
    wire signed [63:0] ndiv_quotient;
    div_signed_seq #(.WIDTH(64)) u_normdiv (
        .clk(clk), .rst_n(rst_n), .start(ndiv_start),
        .dividend(ndiv_dividend), .divisor(ndiv_divisor),
        .busy(ndiv_busy), .done(ndiv_done), .quotient(ndiv_quotient)
    );
    always @(*) begin
        case (state)
            S_NORMX_ISSUE: ndiv_dividend = {{30{cross_x[33]}}, cross_x} * 64'sd127;
            S_NORMY_ISSUE: ndiv_dividend = {{30{cross_y[33]}}, cross_y} * 64'sd127;
            S_NORMZ_ISSUE: ndiv_dividend = {{30{cross_z[33]}}, cross_z} * 64'sd127;
            default:       ndiv_dividend = 64'sd0;
        endcase
    end

    // ---- near-plane clip: edge (A->B) selection and intersection divider ---
    wire [1:0] cA = ei;
    wire [1:0] cB = (ei==2'd2) ? 2'd0 : (ei + 2'd1);
    wire inA = (ez[cA] >= near_z);
    wire inB = (ez[cB] >= near_z);
    wire signed [47:0] c_dz  = near_z - ez[cA];
    wire signed [47:0] c_den = ez[cB] - ez[cA];
    wire signed [47:0] c_dx  = ex[cB] - ex[cA];
    wire signed [47:0] c_dy  = ey[cB] - ey[cA];
    wire signed [47:0] c_du  = $signed({40'd0, rvu[cB]}) - $signed({40'd0, rvu[cA]});
    wire signed [47:0] c_dv  = $signed({40'd0, rvv[cB]}) - $signed({40'd0, rvv[cA]});
    reg  signed [47:0] cdiv_dividend;
    wire               cdiv_start = (state==S_CLIP_DIV_ISSUE);
    wire               cdiv_busy, cdiv_done;
    wire signed [47:0] cdiv_quotient;
    div_signed_seq #(.WIDTH(48)) u_clipdiv (
        .clk(clk), .rst_n(rst_n), .start(cdiv_start),
        .dividend(cdiv_dividend), .divisor(c_den),
        .busy(cdiv_busy), .done(cdiv_done), .quotient(cdiv_quotient)
    );
    always @(*) begin
        case (cidx)
            2'd0: cdiv_dividend = c_dx * c_dz;
            2'd1: cdiv_dividend = c_dy * c_dz;
            2'd2: cdiv_dividend = c_du * c_dz;
            default: cdiv_dividend = c_dv * c_dz;
        endcase
    end
    reg signed [47:0] qx, qy, qu, qv;
    integer ut, vt;

    // projection source vertex index for fragment fi, corner pj
    wire [2:0] pidx = (pj==2'd0) ? 3'd0 : ({1'b0,fi} + {1'b0,pj});

    // 3 behind / all-far detection
    wire b0 = (ez[0] < near_z), b1 = (ez[1] < near_z), b2 = (ez[2] < near_z);
    wire f0 = (ez[0] > far_z),  f1 = (ez[1] > far_z),  f2 = (ez[2] > far_z);
    wire all_behind = b0 && b1 && b2;
    wire all_far    = f0 && f1 && f2;
    wire any_behind = b0 || b1 || b2;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; material_color<=32'hFFFFFFFF; cull_enable<=0;
            light_x<=8'sd0; light_y<=8'sd0; light_z<=-8'sd127; ambient<=8'd40; light_enable<=1;
            z_enable<=1; tex_enable<=1;
            focal_x<=16'sd256; focal_y<=16'sd256; center_x<=16'sd320; center_y<=16'sd240;
            near_z<=16'sd64; far_z<=16'sd32000;
            vidx<=0; is_2d<=0; m_valid<=0; v_valid<=0; trans_valid<=0; light_valid<=0; pipeline_start<=0;
            pn<=0; ei<=0; cidx<=0; fi<=0; pj<=0; nfrag<=0; nearclipped<=0;
            qx<=0; qy<=0; qu<=0; qv<=0;
            tex_wr_en<=0; tex_wr_addr<=0; tex_wr_data<=0; tex_ptr<=0;
            pipeline_clear_start<=0; clear_color<=0; done<=0; pcolor<=0; prim_type<=2'd0;
            px0<=0; py0<=0; pz0<=0; pu0<=0; pv0<=0; px1<=0; py1<=0; pz1<=0; pu1<=0; pv1<=0;
            px2<=0; py2<=0; pz2<=0; pu2<=0; pv2<=0;
            stat_tri_drawn<=0; stat_tri_culled<=0; stat_tri_clipped<=0; stat_tri_lit<=0; stat_tri_nearclip<=0;
            dbg_normal_x<=0; dbg_normal_y<=0; dbg_normal_z<=0; dbg_intensity<=0;
            vshader_enable<=1'b0; fshader_enable<=1'b0;
            vshader_ptr<=0; fshader_ptr<=0; vs_start<=0; vs_prog_we<=0; vs_prog_wdata<=0; vs_prog_waddr<=0;
            fs_prog_we<=0; fs_prog_waddr<=0; fs_prog_wdata<=0;
            for (k=0;k<12;k=k+1) begin
                mm[k] <= ((k==0)||(k==5)||(k==10)) ? 16'sd256 : 16'sd0;
                vm[k] <= ((k==0)||(k==5)||(k==10)) ? 16'sd256 : 16'sd0;
            end
            for (k=0;k<3;k=k+1) begin
                rvx[k]<=0; rvy[k]<=0; rvz[k]<=0; rvu[k]<=0; rvv[k]<=0;
                cwx[k]<=0; cwy[k]<=0; cwz[k]<=0; ex[k]<=0; ey[k]<=0; ez[k]<=0;
                sx[k]<=0; sy[k]<=0; sz[k]<=0; fu[k]<=0; fv[k]<=0;
            end
            for (k=0;k<4;k=k+1) begin cpx[k]<=0; cpy[k]<=0; cpz[k]<=0; cpu[k]<=0; cpv[k]<=0; end
            normal_x<=0; normal_y<=0; normal_z<=0;
        end else begin
            m_valid<=0; v_valid<=0; trans_valid<=0; light_valid<=0; pipeline_start<=0;
            tex_wr_en<=0; pipeline_clear_start<=0; done<=0;
            vs_start<=0; vs_prog_we<=0; fs_prog_we<=0;
            case (state)
            // -------------------------------------------------------- host
            S_IDLE: if (host_valid) begin
                case (host_addr)
                8'h20: begin rvx[0]<=host_data[15:0]; rvy[0]<=host_data[31:16]; end
                8'h24: begin rvz[0]<=host_data[15:0]; rvv[0]<=host_data[23:16]; rvu[0]<=host_data[31:24]; end
                8'h28: begin rvx[1]<=host_data[15:0]; rvy[1]<=host_data[31:16]; end
                8'h2C: begin rvz[1]<=host_data[15:0]; rvv[1]<=host_data[23:16]; rvu[1]<=host_data[31:24]; end
                8'h30: begin rvx[2]<=host_data[15:0]; rvy[2]<=host_data[31:16]; end
                8'h34: begin rvz[2]<=host_data[15:0]; rvv[2]<=host_data[23:16]; rvu[2]<=host_data[31:24]; end
                8'h38: material_color <= host_data;
                8'h3C: begin   // 2D draw: vertices are already screen coordinates
                    sx[0]<=rvx[0]; sy[0]<=rvy[0]; sz[0]<=rvz[0];
                    sx[1]<=rvx[1]; sy[1]<=rvy[1]; sz[1]<=rvz[1];
                    sx[2]<=rvx[2]; sy[2]<=rvy[2]; sz[2]<=rvz[2];
                    fu[0]<=rvu[0]; fv[0]<=rvv[0]; fu[1]<=rvu[1]; fv[1]<=rvv[1]; fu[2]<=rvu[2]; fv[2]<=rvv[2];
                    cull_enable<=0; is_2d<=1'b1; prim_type<=2'd0; pcolor<=material_color; state<=S_DRAW_START;
                end
                8'h5C: begin cull_enable<=host_data[0]; is_2d<=1'b0; prim_type<=2'd0; vidx<=0; state<=S_M_START; end
                // legacy Y-rotation / translation -> model matrix
                8'h60: begin
                    mm[0]  <=  host_data[15:0];  mm[2]  <=  host_data[31:16];
                    mm[8]  <= -host_data[31:16]; mm[10] <=  host_data[15:0];
                end
                8'h64: begin mm[3] <= host_data[15:0]; mm[7] <= host_data[31:16]; end
                8'h68: mm[11] <= host_data[15:0];
                8'h70: tex_ptr<=host_data[5:0];
                8'h74: begin tex_wr_en<=1; tex_wr_addr<=tex_ptr; tex_wr_data<=host_data; tex_ptr<=tex_ptr+6'd1; end
                8'h78: begin clear_color<=host_data; pipeline_clear_start<=1; state<=S_CLEAR_START; end
                8'h80: begin focal_x<=host_data[15:0]; focal_y<=host_data[31:16]; end
                8'h84: begin center_x<=host_data[15:0]; center_y<=host_data[31:16]; end
                8'h88: begin near_z<=host_data[15:0]; far_z<=host_data[31:16]; end
                8'h90: begin light_x<=host_data[7:0]; light_y<=host_data[15:8];
                             light_z<=host_data[23:16]; ambient<=host_data[31:24]; end
                8'h94: begin
                    z_enable<=host_data[0]; tex_enable<=host_data[1]; light_enable<=host_data[2];
                    vshader_enable<=host_data[3]; fshader_enable<=host_data[4];
                end
                8'h9C: begin
                    if (host_data[0]) for (k=0;k<12;k=k+1) mm[k] <= ((k==0)||(k==5)||(k==10)) ? 16'sd256 : 16'sd0;
                    if (host_data[1]) for (k=0;k<12;k=k+1) vm[k] <= ((k==0)||(k==5)||(k==10)) ? 16'sd256 : 16'sd0;
                end
                // ---- Stage 6: shader program load + POINT/LINE primitives ----
                16'h100: vshader_ptr <= host_data[4:0];
                // The write address must be LATCHED (not read live from the
                // auto-incrementing pointer): vs_prog_we and vshader_ptr's
                // increment both land in the same cycle, so by the time the
                // shader core's own synchronous write actually fires one
                // cycle later, a self-referential "prog_waddr(vshader_ptr)"
                // would see the ALREADY-incremented pointer -- an off-by-one
                // that silently writes every word to the wrong address.
                // tex_wr_addr/fs_prog_waddr already use this latched-address
                // pattern correctly; this mirrors it.
                16'h104: begin vs_prog_we<=1'b1; vs_prog_wdata<=host_data; vs_prog_waddr<=vshader_ptr; vshader_ptr<=vshader_ptr+5'd1; end
                16'h108: fshader_ptr <= host_data[4:0];
                16'h10C: begin fs_prog_we<=1'b1; fs_prog_wdata<=host_data; fs_prog_waddr<=fshader_ptr; fshader_ptr<=fshader_ptr+5'd1; end
                16'h110: begin   // POINT: uses vertex-0 (x,y,z already loaded via 0x20/0x24) + material colour
                    prim_type<=2'd1; pcolor<=material_color;
                    px0<=rvx[0]; py0<=rvy[0]; pz0<=rvz[0];
                    state<=S_POINT_START;
                end
                16'h114: begin   // LINE: uses vertex-0 and vertex-1 + material colour
                    prim_type<=2'd2; pcolor<=material_color;
                    px0<=rvx[0]; py0<=rvy[0]; pz0<=rvz[0];
                    px1<=rvx[1]; py1<=rvy[1]; pz1<=rvz[1];
                    state<=S_LINE_START;
                end
                default: begin
                    if (host_addr >= 8'hA0 && host_addr <= 8'hCC)      mm[(host_addr-8'hA0)>>2] <= host_data[15:0];
                    else if (host_addr >= 8'hD0 && host_addr <= 8'hFC) vm[(host_addr-8'hD0)>>2] <= host_data[15:0];
                end
                endcase
            end

            // --------------------------------------------- Model -> View
            S_M_START: begin m_valid<=1; state<=S_M_WAIT; end
            S_M_WAIT: if (m_out_valid) begin
                cwx[vidx]<=mx_o; cwy[vidx]<=my_o; cwz[vidx]<=mz_o;
                state<=S_V_START;
            end
            S_V_START: begin v_valid<=1; state<=S_V_WAIT; end
            S_V_WAIT: if (v_out_valid) begin
                ex[vidx]<=vx_o; ey[vidx]<=vy_o; ez[vidx]<=vz_o;
                state<= vshader_enable ? S_VSHADE_START : S_NEXT;
            end
            S_VSHADE_START: begin vs_start<=1; state<=S_VSHADE_WAIT; end
            S_VSHADE_WAIT: if (vs_done) begin
                ex[vidx]<=vs_out0; ey[vidx]<=vs_out1; ez[vidx]<=vs_out2;
                state<=S_NEXT;
            end
            S_NEXT: begin
                if (vidx==2'd2) state<=S_CLASSIFY; else begin vidx<=vidx+2'd1; state<=S_M_START; end
            end

            // ------------------------ trivial reject, then normal + light
            S_CLASSIFY: begin
                if (all_behind || all_far) begin
                    stat_tri_clipped<=stat_tri_clipped+1; done<=1; state<=S_IDLE;
                end else begin
                    nearclipped <= any_behind;
                    state<=S_NORMAL;
                end
            end
            S_NORMAL: begin
                if (!light_enable) begin
                    pcolor <= material_color;
                    state<=S_CLIP_INIT;
                end else begin
                    cross_x = e1y*e2z - e1z*e2y;
                    cross_y = e1z*e2x - e1x*e2z;
                    cross_z = e1x*e2y - e1y*e2x;
                    abs_x = (cross_x<0) ? -cross_x : cross_x;
                    abs_y = (cross_y<0) ? -cross_y : cross_y;
                    abs_z = (cross_z<0) ? -cross_z : cross_z;
                    max_abs = abs_x; if (abs_y>max_abs) max_abs=abs_y; if (abs_z>max_abs) max_abs=abs_z;
                    if (max_abs == 0) begin
                        normal_x<=0; normal_y<=0; normal_z<=0;
                        state<=S_LIGHT_START;
                    end else begin
                        state<=S_NORMX_ISSUE;
                    end
                end
            end
            S_NORMX_ISSUE: state <= S_NORMX_WAIT;
            S_NORMX_WAIT:  if (ndiv_done) begin normal_x <= ndiv_quotient[7:0]; state<=S_NORMY_ISSUE; end
            S_NORMY_ISSUE: state <= S_NORMY_WAIT;
            S_NORMY_WAIT:  if (ndiv_done) begin normal_y <= ndiv_quotient[7:0]; state<=S_NORMZ_ISSUE; end
            S_NORMZ_ISSUE: state <= S_NORMZ_WAIT;
            S_NORMZ_WAIT:  if (ndiv_done) begin normal_z <= ndiv_quotient[7:0]; state<=S_LIGHT_START; end
            S_LIGHT_START: begin light_valid<=1; state<=S_LIGHT_WAIT; end
            S_LIGHT_WAIT: if (lighting_done) begin
                pcolor <= {material_color[31:24], lit_r, lit_g, lit_b};
                dbg_normal_x<=normal_x; dbg_normal_y<=normal_y; dbg_normal_z<=normal_z; dbg_intensity<=lit_intensity;
                stat_tri_lit <= stat_tri_lit + 1;
                state<=S_CLIP_INIT;
            end

            // ---------------- near-plane clip (Sutherland-Hodgman, 1 plane)
            // For each edge A->B: emit A if inside; if inside-ness differs,
            // emit the intersection. Output keeps original vertex order.
            S_CLIP_INIT: begin
                ei<=0; pn<=0;
                if (nearclipped) stat_tri_nearclip <= stat_tri_nearclip + 1;
                state<=S_CLIP_EDGE;
            end
            S_CLIP_EDGE: begin
                if (ei == 2'd3) begin
                    state<=S_FRAG_INIT;
                end else begin
                    if (inA) begin
                        cpx[pn]<=ex[cA]; cpy[pn]<=ey[cA]; cpz[pn]<=ez[cA];
                        cpu[pn]<=rvu[cA]; cpv[pn]<=rvv[cA];
                        pn<=pn+3'd1;
                    end
                    if (inA != inB) begin cidx<=0; state<=S_CLIP_DIV_ISSUE; end
                    else ei<=ei+2'd1;
                end
            end
            S_CLIP_DIV_ISSUE: state<=S_CLIP_DIV_WAIT;
            S_CLIP_DIV_WAIT: if (cdiv_done) begin
                case (cidx)
                2'd0: qx<=cdiv_quotient;
                2'd1: qy<=cdiv_quotient;
                2'd2: qu<=cdiv_quotient;
                default: qv<=cdiv_quotient;
                endcase
                if (cidx==2'd3) state<=S_CLIP_PUSHI;
                else begin cidx<=cidx+2'd1; state<=S_CLIP_DIV_ISSUE; end
            end
            S_CLIP_PUSHI: begin
                cpx[pn] <= ex[cA] + qx[15:0];
                cpy[pn] <= ey[cA] + qy[15:0];
                cpz[pn] <= near_z;
                ut = rvu[cA] + qu[31:0]; vt = rvv[cA] + qv[31:0];
                if (ut<0) ut=0; if (ut>255) ut=255; if (vt<0) vt=0; if (vt>255) vt=255;
                cpu[pn] <= ut[7:0]; cpv[pn] <= vt[7:0];
                pn<=pn+3'd1; ei<=ei+2'd1; state<=S_CLIP_EDGE;
            end

            // -------------------- fan triangulation, projection, cull, draw
            S_FRAG_INIT: begin
                fi<=0; pj<=0;
                if (pn < 3'd3) begin done<=1; state<=S_IDLE; end
                else begin nfrag <= pn[1:0] - 2'd2; state<=S_PROJ_START; end   // 3->1, 4->2
            end
            S_PROJ_START: begin
                trans_in_x<=cpx[pidx]; trans_in_y<=cpy[pidx]; trans_in_z<=cpz[pidx];
                trans_valid<=1; state<=S_PROJ_WAIT;
            end
            S_PROJ_WAIT: if (trans_out_valid) begin
                sx[pj]<=screen_x_o; sy[pj]<=screen_y_o; sz[pj]<=screen_z_o;
                fu[pj]<=cpu[pidx]; fv[pj]<=cpv[pidx];
                if (pj==2'd2) state<=S_FCULL;
                else begin pj<=pj+2'd1; state<=S_PROJ_START; end
            end
            S_FCULL: begin
                if (offscreen) begin
                    stat_tri_clipped<=stat_tri_clipped+1; state<=S_FRAG_NEXT;
                end else if (cull_area==0 || (cull_enable && !front_facing)) begin
                    stat_tri_culled<=stat_tri_culled+1; state<=S_FRAG_NEXT;
                end else begin
                    state<=S_DRAW_START;
                end
            end
            S_DRAW_START: begin
                px0<=sx[0]; py0<=sy[0]; pz0<=sz[0]; pu0<=fu[0]; pv0<=fv[0];
                px1<=sx[1]; py1<=sy[1]; pz1<=sz[1]; pu1<=fu[1]; pv1<=fv[1];
                px2<=sx[2]; py2<=sy[2]; pz2<=sz[2]; pu2<=fu[2]; pv2<=fv[2];
                pipeline_start<=1; state<=S_DRAW_WAIT;
            end
            S_DRAW_WAIT: if (pipeline_done) begin
                stat_tri_drawn<=stat_tri_drawn+1;
                if (is_2d) begin done<=1; state<=S_IDLE; end
                else state<=S_FRAG_NEXT;
            end
            S_FRAG_NEXT: begin
                if (fi + 2'd1 < nfrag) begin fi<=fi+2'd1; pj<=0; state<=S_PROJ_START; end
                else begin done<=1; state<=S_IDLE; end
            end
            S_CLEAR_START: state <= S_CLEAR_WAIT;
            S_CLEAR_WAIT: if (pipeline_done) begin done<=1; state<=S_IDLE; end
            S_POINT_START: begin pipeline_start<=1; state<=S_POINT_WAIT; end
            S_POINT_WAIT:  if (pipeline_done) begin done<=1; state<=S_IDLE; end
            S_LINE_START:  begin pipeline_start<=1; state<=S_LINE_WAIT; end
            S_LINE_WAIT:   if (pipeline_done) begin done<=1; state<=S_IDLE; end
            default: state<=S_IDLE;
            endcase
        end
    end
endmodule

// ------------------------------------------------------- GPU + VGA (Stage 4)
module gpu_vga_display_final (
    input wire clk_25mhz, input wire rst_n,
    input wire host_valid, output wire host_ready,
    input wire [15:0] host_addr, input wire [31:0] host_data,
    output wire gpu_busy, output wire gpu_done,
    output wire vga_hsync, output wire vga_vsync,
    output wire [7:0] vga_red, vga_green, vga_blue,
    output wire [9:0] vga_pixel_x, vga_pixel_y, output wire vga_active,
    output wire [31:0] stat_tri_drawn, stat_tri_culled, stat_tri_clipped, stat_tri_lit,
    output wire [31:0] stat_pix_written, stat_pix_zfail, stat_tri_raster,
    output wire [31:0] stat_tri_nearclip,
    output wire signed [7:0] dbg_normal_x, dbg_normal_y, dbg_normal_z, output wire [7:0] dbg_intensity);
    wire pipeline_start;
    wire [1:0] prim_type;
    wire signed [15:0] px0,py0,px1,py1,px2,py2; wire [15:0] pz0,pz1,pz2;
    wire [7:0] pu0,pv0,pu1,pv1,pu2,pv2;
    wire [31:0] pcolor; wire pipeline_busy, pipeline_done;
    wire tex_wr_en; wire [7:0] tex_wr_addr; wire [31:0] tex_wr_data;
    wire pipeline_clear_start; wire [31:0] clear_color;
    wire z_enable, tex_enable, fshader_enable;
    wire fs_prog_we; wire [4:0] fs_prog_waddr; wire [31:0] fs_prog_wdata;

    gpu_command_processor_lit u_cmd (.clk(clk_25mhz), .rst_n(rst_n),
        .host_valid(host_valid), .host_ready(host_ready), .host_addr(host_addr), .host_data(host_data),
        .pipeline_start(pipeline_start), .prim_type(prim_type),
        .px0(px0),.py0(py0),.pz0(pz0),.pu0(pu0),.pv0(pv0),
        .px1(px1),.py1(py1),.pz1(pz1),.pu1(pu1),.pv1(pv1),
        .px2(px2),.py2(py2),.pz2(pz2),.pu2(pu2),.pv2(pv2),
        .pcolor(pcolor), .pipeline_busy(pipeline_busy), .pipeline_done(pipeline_done),
        .tex_wr_en(tex_wr_en), .tex_wr_addr(tex_wr_addr), .tex_wr_data(tex_wr_data),
        .pipeline_clear_start(pipeline_clear_start), .clear_color(clear_color),
        .z_enable(z_enable), .tex_enable(tex_enable), .fshader_enable(fshader_enable),
        .fs_prog_we(fs_prog_we), .fs_prog_waddr(fs_prog_waddr), .fs_prog_wdata(fs_prog_wdata),
        .busy(gpu_busy), .done(gpu_done),
        .stat_tri_drawn(stat_tri_drawn), .stat_tri_culled(stat_tri_culled), .stat_tri_clipped(stat_tri_clipped),
        .stat_tri_lit(stat_tri_lit), .stat_tri_nearclip(stat_tri_nearclip),
        .dbg_normal_x(dbg_normal_x), .dbg_normal_y(dbg_normal_y), .dbg_normal_z(dbg_normal_z),
        .dbg_intensity(dbg_intensity));

    wire [18:0] fb_raddr;
    wire [31:0] fb_rdata;
    advanced_gpu_pipeline u_pipeline (.clk(clk_25mhz), .rst_n(rst_n), .start(pipeline_start), .prim_type(prim_type),
        .x0(px0),.y0(py0),.z0(pz0),.u0(pu0),.v0(pv0),
        .x1(px1),.y1(py1),.z1(pz1),.u1(pu1),.v1(pv1),
        .x2(px2),.y2(py2),.z2(pz2),.u2(pu2),.v2(pv2),
        .vertex_color(pcolor),
        .clear_start(pipeline_clear_start), .clear_color(clear_color),
        .tex_we(tex_wr_en), .tex_waddr(tex_wr_addr), .tex_wdata(tex_wr_data),
        .z_enable(z_enable), .tex_enable(tex_enable), .fshader_enable(fshader_enable),
        .fs_prog_we(fs_prog_we), .fs_prog_waddr(fs_prog_waddr), .fs_prog_wdata(fs_prog_wdata),
        .fb_raddr(fb_raddr), .fb_rdata(fb_rdata),
        .busy(pipeline_busy), .done(pipeline_done),
        .stat_pix_written(stat_pix_written), .stat_pix_zfail(stat_pix_zfail), .stat_tri_raster(stat_tri_raster));

    wire timing_hsync, timing_vsync, timing_active; wire [9:0] timing_x, timing_y;
    vga_timing_controller u_vga_timing (.clk_25mhz(clk_25mhz), .rst_n(rst_n),
        .hsync(timing_hsync), .vsync(timing_vsync), .video_active(timing_active),
        .pixel_x(timing_x), .pixel_y(timing_y));

    assign fb_raddr = timing_active ? (timing_y*19'd640 + timing_x) : 19'd0;

    reg d_active, d_hsync, d_vsync; reg [9:0] d_x, d_y;
    always @(posedge clk_25mhz or negedge rst_n) begin
        if (!rst_n) begin d_active<=0; d_hsync<=1; d_vsync<=1; d_x<=0; d_y<=0; end
        else begin
            d_active<=timing_active; d_hsync<=timing_hsync; d_vsync<=timing_vsync;
            d_x<=timing_x; d_y<=timing_y;
        end
    end

    assign vga_red   = d_active ? fb_rdata[23:16] : 8'h00;
    assign vga_green = d_active ? fb_rdata[15:8]  : 8'h00;
    assign vga_blue  = d_active ? fb_rdata[7:0]   : 8'h00;
    assign vga_hsync = d_hsync; assign vga_vsync = d_vsync;
    assign vga_pixel_x = d_x; assign vga_pixel_y = d_y; assign vga_active = d_active;
endmodule

// ============================================================================
// Sequential dividers (merged so this file is self-contained)
// ============================================================================
module div_unsigned_seq #(parameter WIDTH = 64) (
    input  wire clk, input wire rst_n,
    input  wire start,
    input  wire [WIDTH-1:0] dividend,
    input  wire [WIDTH-1:0] divisor,
    output reg  busy,
    output reg  done,
    output reg  [WIDTH-1:0] quotient,
    output reg  [WIDTH-1:0] remainder
);
    reg [WIDTH-1:0] q;
    reg [WIDTH:0]   r;
    reg [WIDTH-1:0] v;
    reg [$clog2(WIDTH+1)-1:0] cnt;
    localparam S_IDLE=2'd0, S_RUN=2'd1, S_DONE=2'd2;
    reg [1:0] state;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=1'b0; done<=1'b0;
            quotient<=0; remainder<=0; q<=0; r<=0; v<=0; cnt<=0;
        end else begin
            done <= 1'b0;
            case (state)
            S_IDLE: begin
                if (start) begin
                    q <= dividend;
                    r <= {(WIDTH+1){1'b0}};
                    v <= divisor;
                    cnt <= 0;
                    busy <= 1'b1;
                    state <= S_RUN;
                end
            end
            S_RUN: begin
                begin : it
                    reg [WIDTH:0]   r_shift;
                    reg [WIDTH-1:0] q_shift;
                    r_shift = {r[WIDTH-1:0], q[WIDTH-1]};
                    q_shift = q << 1;
                    if ((v != 0) && (r_shift >= {1'b0, v})) begin
                        r <= r_shift - {1'b0, v};
                        q <= q_shift | {{(WIDTH-1){1'b0}}, 1'b1};
                    end else begin
                        r <= r_shift;
                        q <= q_shift;
                    end
                end
                if (cnt == WIDTH-1) state <= S_DONE;
                else cnt <= cnt + 1'b1;
            end
            S_DONE: begin
                quotient  <= q;
                remainder <= r[WIDTH-1:0];
                busy <= 1'b0;
                done <= 1'b1;
                state <= S_IDLE;
            end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule

module div_signed_seq #(parameter WIDTH = 64) (
    input  wire clk, input wire rst_n,
    input  wire start,
    input  wire signed [WIDTH-1:0] dividend,
    input  wire signed [WIDTH-1:0] divisor,
    output wire busy,
    output reg  done,
    output reg  signed [WIDTH-1:0] quotient
);
    reg sign_q;
    reg [WIDTH-1:0] abs_dividend, abs_divisor;
    reg ustart;
    wire [WIDTH-1:0] uq;
    wire udone, ubusy;

    div_unsigned_seq #(.WIDTH(WIDTH)) u_div (
        .clk(clk), .rst_n(rst_n), .start(ustart),
        .dividend(abs_dividend), .divisor(abs_divisor),
        .busy(ubusy), .done(udone), .quotient(uq), .remainder()
    );
    assign busy = ubusy;

    localparam S_IDLE=1'd0, S_WAIT=1'd1;
    reg state;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; ustart<=1'b0; done<=1'b0; quotient<=0; sign_q<=0;
            abs_dividend<=0; abs_divisor<=0;
        end else begin
            ustart <= 1'b0;
            done   <= 1'b0;
            case (state)
            S_IDLE: if (start) begin
                sign_q       <= dividend[WIDTH-1] ^ divisor[WIDTH-1];
                abs_dividend <= dividend[WIDTH-1] ? (~dividend + 1'b1) : dividend;
                abs_divisor  <= divisor[WIDTH-1]  ? (~divisor  + 1'b1) : divisor;
                ustart <= 1'b1;
                state  <= S_WAIT;
            end
            S_WAIT: if (udone) begin
                quotient <= sign_q ? (~uq + 1'b1) : uq;
                done <= 1'b1;
                state <= S_IDLE;
            end
            endcase
        end
    end
endmodule
