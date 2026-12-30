// Stage 03 - GPU datapath blocks, stand-alone: gpu_mat_xform, gpu_3d_backface_cull, gpu_lighting_unit, gpu_shader_core.
// Independent references written from the documented specifications in phoenixgpu_stage6.v:
//   mat_xform : out = ((m0*x + m1*y + m2*z + 128) >>> 8) + t, saturated to +-32767            (64-bit reference arithmetic)
//   cull      : area = (x1-x0)*(y2-y0) - (y1-y0)*(x2-x0); front = area<0, back = area>0
//   lighting  : Lambert  I = clamp(((n.l)>>>7)+ambient, 0..255); channel = round(color*I/255) (exact integer rounding, independent of the RTL's shift trick)
//   shader    : documented 16-instruction ISA, 8 signed 16-bit registers, 48-step safety cap; MUL is Q8.8 "(rs1*rs2)>>>8" with a full-precision product
`timescale 1ns/1ps
module tb_gpu_blocks;
  reg clk = 0, rst_n = 0; always #5 clk = ~clk;
  reg [31:0] rs = 32'h50484f45; function [31:0] rnd(input integer d); begin rs = rs ^ (rs << 13); rs = rs ^ (rs >> 17); rs = rs ^ (rs << 5); rnd = rs; end endfunction
  integer errors = 0, n_mat = 0, n_sat = 0, n_cull = 0, n_front = 0, n_back = 0, n_degen = 0, n_light = 0, n_prog = 0, n_steps = 0, n_cap = 0, n_mul_trunc = 0, fails_shader = 0;
  task fail(input [255:0] why); begin errors = errors + 1; if (errors < 25) $display("FAIL @%0t: %0s", $time, why); end endtask
  // ---------------- mat_xform
  reg signed [15:0] x = 0, y = 0, z = 0; reg valid = 0; reg [191:0] mat = 0; wire signed [15:0] ox, oy, oz; wire ov;
  gpu_mat_xform u_mat(.clk(clk), .rst_n(rst_n), .x(x), .y(y), .z(z), .valid(valid), .mat(mat), .ox(ox), .oy(oy), .oz(oz), .output_valid(ov));
  function signed [15:0] ref_row(input signed [15:0] a, b, c, t, input signed [15:0] px, py, pz);
    reg signed [63:0] acc; begin acc = $signed(a) * $signed(px) + $signed(b) * $signed(py) + $signed(c) * $signed(pz) + 64'sd128; acc = (acc >>> 8) + t;
      if (acc > 32767) ref_row = 16'sd32767; else if (acc < -32767) ref_row = -16'sd32767; else ref_row = acc[15:0]; end endfunction
  reg signed [15:0] ex, ey, ez; integer i, k;
  // ---------------- cull
  reg signed [15:0] cx0, cy0, cx1, cy1, cx2, cy2; wire ff, bf; wire signed [34:0] area;
  gpu_3d_backface_cull u_cull(.x0(cx0), .y0(cy0), .x1(cx1), .y1(cy1), .x2(cx2), .y2(cy2), .front_facing(ff), .back_facing(bf), .signed_area(area));
  reg signed [63:0] ref_area;
  // ---------------- lighting
  reg lv = 0; reg signed [7:0] nx, ny, nz, lx, ly, lz; reg [7:0] cr, cg, cb, amb; wire [7:0] sr, sg, sb, inten; wire lov;
  gpu_lighting_unit u_light(.clk(clk), .rst_n(rst_n), .valid(lv), .normal_x(nx), .normal_y(ny), .normal_z(nz), .light_x(lx), .light_y(ly), .light_z(lz), .color_r(cr), .color_g(cg), .color_b(cb), .ambient(amb),
                            .shaded_r(sr), .shaded_g(sg), .shaded_b(sb), .intensity(inten), .output_valid(lov));
  integer dot, dif, lvl, ri, gi, bi;
  // ---------------- shader core
  reg pwe = 0; reg [4:0] pwa = 0; reg [31:0] pwd = 0; reg sstart = 0; reg signed [15:0] in0, in1, in2, in3, in4, in5, in6, in7; wire busy, done; wire signed [15:0] o0, o1, o2, o3, o4, o5, o6, o7;
  gpu_shader_core u_sh(.clk(clk), .rst_n(rst_n), .prog_we(pwe), .prog_waddr(pwa), .prog_wdata(pwd), .start(sstart), .in0(in0), .in1(in1), .in2(in2), .in3(in3), .in4(in4), .in5(in5), .in6(in6), .in7(in7),
                       .busy(busy), .done(done), .out0(o0), .out1(o1), .out2(o2), .out3(o3), .out4(o4), .out5(o5), .out6(o6), .out7(o7));
  reg [31:0] prog [0:31]; reg signed [15:0] rg [0:7]; integer pc, steps, p;
  function [31:0] ins(input [3:0] op, input [2:0] rd, input [2:0] r1, input [2:0] r2, input [18:0] imm); ins = {op, rd, r1, r2, imm}; endfunction
  task shader_ref(output integer capped); reg [31:0] w; reg [3:0] op; reg [2:0] rd, a1, a2; reg signed [18:0] imm; reg signed [15:0] va, vb; reg signed [31:0] prod; reg halted; begin
    pc = 0; steps = 0; halted = 0; capped = 0;
    while (!halted) begin
      w = prog[pc]; op = w[31:28]; rd = w[27:25]; a1 = w[24:22]; a2 = w[21:19]; imm = w[18:0]; va = rg[a1]; vb = rg[a2];
      if (op == 4'd15 || steps == 48) begin halted = 1; if (op != 4'd15) capped = 1; end
      else begin
        case (op)
          4'd1: rg[rd] = va; 4'd2: rg[rd] = imm[15:0]; 4'd3: rg[rd] = va + vb; 4'd4: rg[rd] = va - vb;
          4'd5: begin prod = va * vb; rg[rd] = prod >>> 8; end                                          // Q8.8 multiply with full-precision product
          4'd6: rg[rd] = va & vb; 4'd7: rg[rd] = va | vb; 4'd8: rg[rd] = va ^ vb; 4'd9: rg[rd] = va <<< imm[3:0]; 4'd10: rg[rd] = va >>> imm[3:0];
          4'd11: rg[rd] = (va < vb) ? va : vb; 4'd12: rg[rd] = (va > vb) ? va : vb; default: ;
        endcase
        if (op == 4'd14 || (op == 4'd13 && va < vb)) pc = imm[4:0]; else pc = (pc + 1) & 31;
        steps = steps + 1;
      end
    end n_steps = n_steps + steps; end endtask
  task run_shader(input integer allow_mul); integer j, capped; reg [31:0] w; reg signed [15:0] s0, s1, s2, s3, s4, s5, s6, s7; reg bad; begin
    @(negedge clk);   // align to the clock phase so that program word 0 is captured
    for (j = 0; j < 32; j = j + 1) begin pwe = 1; pwa = j; pwd = prog[j]; @(negedge clk); end pwe = 0;
    rg[0] = in0; rg[1] = in1; rg[2] = in2; rg[3] = in3; rg[4] = in4; rg[5] = in5; rg[6] = in6; rg[7] = in7;
    shader_ref(capped); if (capped) n_cap = n_cap + 1;
    sstart = 1; @(negedge clk); sstart = 0; j = 0; while (!done && j < 200) begin @(negedge clk); j = j + 1; end if (!done) fail("shader never signalled done");
    @(negedge clk);
    bad = (o0 !== rg[0]) || (o1 !== rg[1]) || (o2 !== rg[2]) || (o3 !== rg[3]) || (o4 !== rg[4]) || (o5 !== rg[5]) || (o6 !== rg[6]) || (o7 !== rg[7]);
    if (bad) begin fails_shader = fails_shader + 1; if (fails_shader < 4) begin $display("  shader mismatch (prog %0d, mul=%0d): dut r0..3=%0d %0d %0d %0d  ref=%0d %0d %0d %0d", n_prog, allow_mul, o0, o1, o2, o3, rg[0], rg[1], rg[2], rg[3]); end
      if (allow_mul) n_mul_trunc = n_mul_trunc + 1; else fail("shader result mismatch (no-MUL program)"); end
    n_prog = n_prog + 1; end endtask
  reg [31:0] r1, r2; integer q, opn; reg [3:0] oc; reg [2:0] a, b, c;
  initial begin
    repeat (4) @(negedge clk); rst_n = 1; repeat (2) @(negedge clk);
    // -------- mat_xform: directed extremes + random, every result registered one cycle after valid
    for (i = 0; i < 4000; i = i + 1) begin
      r1 = rnd(0); case (i % 5) 0: begin x = r1; y = rnd(0); z = rnd(0); end 1: begin x = 16'sh7FFF; y = 16'sh8000; z = 16'sh7FFF; end 2: begin x = 0; y = 0; z = 0; end 3: begin x = r1[3:0]; y = r1[7:4]; z = r1[11:8]; end default: begin x = rnd(0); y = 16'sh8000; z = 16'sh8000; end endcase
      for (k = 0; k < 12; k = k + 1) mat[16*k +: 16] = (i % 7 == 0) ? ((rnd(0) % 2) ? 16'sh7FFF : 16'sh8000) : (i % 7 == 1) ? ((k % 4 == 3) ? rnd(0) : ((rnd(0) % 4 == 0) ? 16'sd256 : 16'sd0)) : rnd(0);
      ex = ref_row(mat[15:0], mat[31:16], mat[47:32], mat[63:48], x, y, z); ey = ref_row(mat[79:64], mat[95:80], mat[111:96], mat[127:112], x, y, z); ez = ref_row(mat[143:128], mat[159:144], mat[175:160], mat[191:176], x, y, z);
      @(negedge clk); valid = 1; @(posedge clk); #1;
      if (ov !== 1'b1) fail("mat output_valid"); if (ox !== ex || oy !== ey || oz !== ez) begin fail("mat_xform result"); $display("   got %0d %0d %0d exp %0d %0d %0d", ox, oy, oz, ex, ey, ez); end
      @(negedge clk); valid = 0; @(posedge clk); #1; if (ov !== 1'b0) fail("mat output_valid not a single-cycle pulse");
      if (ex == 32767 || ex == -32767 || ey == 32767 || ey == -32767 || ez == 32767 || ez == -32767) n_sat = n_sat + 1; n_mat = n_mat + 1;
    end
    // -------- cull
    for (i = 0; i < 6000; i = i + 1) begin
      r1 = rnd(0); if (i % 4 == 0) begin cx0 = 16'sh7FFF; cy0 = 16'sh8000; cx1 = 16'sh8000; cy1 = 16'sh7FFF; cx2 = rnd(0); cy2 = rnd(0); end
      else if (i % 4 == 1) begin cx0 = r1[3:0]; cy0 = r1[7:4]; cx1 = r1[11:8]; cy1 = r1[15:12]; cx2 = r1[19:16]; cy2 = r1[23:20]; end       // small -> many collinear/degenerate triangles
      else begin cx0 = rnd(0); cy0 = rnd(0); cx1 = rnd(0); cy1 = rnd(0); cx2 = rnd(0); cy2 = rnd(0); end
      #1; ref_area = ($signed({{48{cx1[15]}}, cx1}) - $signed({{48{cx0[15]}}, cx0})) * ($signed({{48{cy2[15]}}, cy2}) - $signed({{48{cy0[15]}}, cy0})) - ($signed({{48{cy1[15]}}, cy1}) - $signed({{48{cy0[15]}}, cy0})) * ($signed({{48{cx2[15]}}, cx2}) - $signed({{48{cx0[15]}}, cx0}));
      if (area !== ref_area[34:0]) fail("cull signed_area"); if (ff !== (ref_area < 0) || bf !== (ref_area > 0)) fail("cull facing flags"); if (ff && bf) fail("cull both flags");
      n_cull = n_cull + 1; if (ref_area < 0) n_front = n_front + 1; else if (ref_area > 0) n_back = n_back + 1; else n_degen = n_degen + 1;
    end
    // -------- lighting
    for (i = 0; i < 6000; i = i + 1) begin
      r1 = rnd(0); r2 = rnd(0); nx = r1[7:0]; ny = r1[15:8]; nz = r1[23:16]; lx = r2[7:0]; ly = r2[15:8]; lz = r2[23:16]; cr = rnd(0); cg = rnd(0); cb = rnd(0); amb = (i % 3 == 0) ? 8'd0 : (i % 3 == 1) ? 8'hFF : rnd(0);
      if (i % 5 == 0) begin nx = 8'sd127; ny = 0; nz = 0; lx = 8'sd127; ly = 0; lz = 0; end if (i % 5 == 1) begin nx = 8'sh80; ny = 8'sh80; nz = 8'sh80; lx = 8'sh80; ly = 8'sh80; lz = 8'sh80; end
      dot = nx * lx + ny * ly + nz * lz; dif = dot >>> 7; if (dif < 0) dif = 0; lvl = dif + amb; if (lvl > 255) lvl = 255; ri = (cr * lvl + 127) / 255; gi = (cg * lvl + 127) / 255; bi = (cb * lvl + 127) / 255;
      @(negedge clk); lv = 1; @(posedge clk); #1;
      if (lov !== 1'b1) fail("lighting output_valid"); if (inten !== lvl[7:0]) fail("lighting intensity"); if (sr !== ri[7:0] || sg !== gi[7:0] || sb !== bi[7:0]) begin fail("lighting channel"); $display("   got %0d %0d %0d exp %0d %0d %0d lvl=%0d", sr, sg, sb, ri, gi, bi, lvl); end
      @(negedge clk); lv = 0; @(posedge clk); #1; if (lov !== 1'b0) fail("lighting output_valid not a single-cycle pulse");
      n_light = n_light + 1;
    end
    // -------- shader core: random programs; phase A without MUL (must match exactly), phase B with MUL (any difference is reported as a finding)
    for (q = 0; q < 400; q = q + 1) begin
      for (k = 0; k < 32; k = k + 1) begin
        r1 = rnd(0); a = r1[2:0]; b = r1[5:3]; c = r1[8:6]; opn = r1[12:9];
        oc = (opn == 15) ? ((k > 20 || r1[16:13] == 0) ? 4'd15 : 4'd0) : opn[3:0];
        if (oc == 4'd5 && q < 200) oc = 4'd3;                                                      // no MUL in phase A
        if (oc == 4'd13 || oc == 4'd14) prog[k] = ins(oc, a, b, c, 19'(k + 1 + (r1[20:17] % 4)));  // mostly forward targets (can wrap): exercises the 48-step cap
        else prog[k] = ins(oc, a, b, c, {3'b0, r1[31:16]});
      end
      prog[31] = ins(4'd15, 0, 0, 0, 0);
      in0 = rnd(0); in1 = rnd(0); in2 = rnd(0); in3 = rnd(0); in4 = rnd(0); in5 = rnd(0); in6 = rnd(0); in7 = rnd(0);
      run_shader(q >= 200);
    end
    // directed Q8.8 multiply: 1.0 * 1.0 must be 1.0 (0x0100); 2.5 * 4.0 = 10.0
    for (k = 0; k < 32; k = k + 1) prog[k] = ins(4'd15, 0, 0, 0, 0);
    prog[0] = ins(4'd5, 3'd2, 3'd0, 3'd1, 0); in0 = 16'sh0100; in1 = 16'sh0100; in2 = 0; in3 = 0; in4 = 0; in5 = 0; in6 = 0; in7 = 0; run_shader(1);
    $display("GPU mat_xform=%0d(saturating=%0d) cull=%0d(front=%0d back=%0d degenerate=%0d) lighting=%0d shader_programs=%0d(step_cap_hits=%0d, avg_steps=%0d) shader_mul_mismatch_programs=%0d", n_mat, n_sat, n_cull, n_front, n_back, n_degen, n_light, n_prog, n_cap, n_steps / n_prog, n_mul_trunc);
    if (errors == 0 && n_mul_trunc == 0) $display("RESULT tb_gpu_blocks PASS"); else if (errors == 0) $display("RESULT tb_gpu_blocks FAIL shader MUL differs from the documented Q8.8 semantics in %0d programs", n_mul_trunc); else $display("RESULT tb_gpu_blocks FAIL errors=%0d", errors);
    $finish;
  end
  initial begin #800000000; $display("RESULT tb_gpu_blocks FAIL watchdog"); $finish; end
endmodule
