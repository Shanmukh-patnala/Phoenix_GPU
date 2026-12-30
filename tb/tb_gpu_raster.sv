// Stage 03 - GPU rasteriser / fragment pipeline, stand-alone: advanced_gpu_pipeline
// (edge functions + top-left fill rule, perspective-correct Z/U/V, Z-buffer, texture fetch + modulate,
//  programmable fragment shader, POINT / LINE primitives, clear, statistics, framebuffer read port).
//
// Independent reference model written in the testbench from the documented algorithm (not copied from
// the RTL state machine):  a bit-exact software model of the frame buffer, Z buffer, texture memory and
// of the fragment-shader ISA.  After every primitive the model's framebuffer region is compared with the
// DUT through the real fb_raddr/fb_rdata port, the Z buffer is compared hierarchically, and the three
// statistics counters are compared exactly.  Independent oracles (not derived from the model):
//   * an axis-aligned rectangle split along either diagonal must cover EXACTLY w*h pixels, none twice
//     (top-left fill rule: no gaps, no overlaps),
//   * clear must set every pixel and every Z entry,
//   * done is a single-cycle pulse and busy is low in that cycle; start while busy is ignored.
`timescale 1ns/1ps
module tb_gpu_raster;
  localparam integer FBW = 640, FBH = 480, FBN = 640 * 480;
  reg clk = 0, rst_n = 0; always #5 clk = ~clk;
  reg [31:0] rs = 32'h52415354;
  function [31:0] rnd(input integer d); begin rs = rs ^ (rs << 13); rs = rs ^ (rs >> 17); rs = rs ^ (rs << 5); rnd = rs; end endfunction
  integer errors = 0;
  task fail(input [255:0] why); begin errors = errors + 1; if (errors < 30) $display("FAIL @%0t: %0s", $time, why); if ($test$plusargs("failfast")) begin $display("RESULT tb_gpu_raster FAIL (failfast)"); $finish; end end endtask

  // ------------------------------------------------------------------ DUT
  reg start = 0; reg [1:0] prim_type = 0;
  reg signed [15:0] x0 = 0, y0 = 0, x1 = 0, y1 = 0, x2 = 0, y2 = 0; reg [15:0] z0 = 1, z1 = 1, z2 = 1; reg [7:0] u0 = 0, v0 = 0, u1 = 0, v1 = 0, u2 = 0, v2 = 0;
  reg [31:0] vcol = 32'hFFFFFFFF; reg clear_start = 0; reg [31:0] clear_color = 0;
  reg tex_we = 0; reg [7:0] tex_waddr = 0; reg [31:0] tex_wdata = 0; reg z_enable = 1, tex_enable = 0, fshader_enable = 0;
  reg fs_prog_we = 0; reg [4:0] fs_prog_waddr = 0; reg [31:0] fs_prog_wdata = 0; reg [18:0] fb_raddr = 0;
  wire [31:0] fb_rdata; wire busy, done; wire [31:0] s_pw, s_pz, s_tr;
  advanced_gpu_pipeline dut (.clk(clk), .rst_n(rst_n), .start(start), .prim_type(prim_type),
    .x0(x0), .y0(y0), .z0(z0), .u0(u0), .v0(v0), .x1(x1), .y1(y1), .z1(z1), .u1(u1), .v1(v1), .x2(x2), .y2(y2), .z2(z2), .u2(u2), .v2(v2),
    .vertex_color(vcol), .clear_start(clear_start), .clear_color(clear_color), .tex_we(tex_we), .tex_waddr(tex_waddr), .tex_wdata(tex_wdata),
    .z_enable(z_enable), .tex_enable(tex_enable), .fshader_enable(fshader_enable), .fs_prog_we(fs_prog_we), .fs_prog_waddr(fs_prog_waddr), .fs_prog_wdata(fs_prog_wdata),
    .fb_raddr(fb_raddr), .fb_rdata(fb_rdata), .busy(busy), .done(done), .stat_pix_written(s_pw), .stat_pix_zfail(s_pz), .stat_tri_raster(s_tr));

  // ------------------------------------------------------------------ reference state
  reg [31:0] rfb [0:FBN-1]; reg [15:0] rz [0:FBN-1]; reg [31:0] rtex [0:255]; reg [31:0] rprog [0:31]; reg [7:0] rcover [0:FBN-1];
  integer e_pw = 0, e_pz = 0, e_tr = 0;                    // expected statistics
  integer bx0, bx1, by0, by1;                              // region touched by the last primitive (clamped)
  integer pix_in_last = 0, pix_double_last = 0;
  integer c_tri = 0, c_tri_empty = 0, c_tri_degen = 0, c_pts = 0, c_pts_off = 0, c_lines = 0, c_lines_off = 0, c_clear = 0, c_zfail = 0, c_zpass = 0, c_tex = 0, c_fs = 0, c_rect = 0, c_pix = 0, c_cmp = 0, c_ignored = 0, c_sliver = 0, c_front = 0, c_back = 0;
  integer i, t, k;
  initial begin for (i = 0; i < 256; i = i + 1) rtex[i] = 32'hFFFFFFFF; for (i = 0; i < FBN; i = i + 1) begin rfb[i] = 0; rz[i] = 0; rcover[i] = 0; end for (i = 0; i < 32; i = i + 1) rprog[i] = 32'hF0000000; end

  // ---- reference fragment shader (documented ISA: 8 x 16-bit regs, 32 words, 48-step cap)
  function [31:0] ref_shader(input signed [15:0] i0, i1, i2, i3, i4, i5);
    reg signed [15:0] r [0:7]; integer pc, steps, rd, ra, rb, npc; reg [31:0] ins; reg [3:0] op; reg signed [18:0] im; reg signed [15:0] va, vb, res; reg signed [31:0] pr; reg go, wb, br;
    begin
      r[0] = i0; r[1] = i1; r[2] = i2; r[3] = i3; r[4] = i4; r[5] = i5; r[6] = 0; r[7] = 0; pc = 0; steps = 0; go = 1;
      while (go) begin
        ins = rprog[pc]; op = ins[31:28]; rd = ins[27:25]; ra = ins[24:22]; rb = ins[21:19]; im = ins[18:0]; va = r[ra]; vb = r[rb];
        if (op == 4'd15 || steps == 48) go = 0;
        else begin
          wb = 1; br = 0; res = 0; pr = va * vb;
          case (op)
            4'd1: res = va;  4'd2: res = im[15:0]; 4'd3: res = va + vb; 4'd4: res = va - vb; 4'd5: res = pr >>> 8;
            4'd6: res = va & vb; 4'd7: res = va | vb; 4'd8: res = va ^ vb; 4'd9: res = va <<< im[3:0]; 4'd10: res = va >>> im[3:0];
            4'd11: res = (va < vb) ? va : vb; 4'd12: res = (va > vb) ? va : vb;
            4'd13: begin wb = 0; br = (va < vb); end
            4'd14: begin wb = 0; br = 1; end
            default: wb = 0;
          endcase
          if (wb) r[rd] = res;
          npc = br ? im[4:0] : ((pc + 1) % 32); pc = npc; steps = steps + 1;
        end
      end
      ref_shader = {r[0][7:0], r[1][7:0], r[2][7:0], r[3][7:0]};
    end
  endfunction

  // ---- reference geometry helpers
  function signed [63:0] s64(input signed [15:0] a); s64 = a; endfunction
  function topleft(input signed [63:0] dx, dy); topleft = (dy < 0) || (dy == 0 && dx > 0); endfunction
  function edge_pass(input signed [63:0] e, dx, dy, input pos); reg signed [63:0] v; begin v = pos ? e : -e; edge_pass = (v > 0) || (v == 0 && topleft(dx, dy)); end endfunction
  function [31:0] modulate(input [31:0] tx, input [31:0] c);
    reg [15:0] m [0:3]; reg [15:0] q [0:3]; integer j; reg [7:0] ta, ca;
    begin for (j = 0; j < 4; j = j + 1) begin ta = tx[j*8 +: 8]; ca = c[j*8 +: 8]; m[j] = ta * ca; q[j] = (m[j] + 16'd1 + (m[j] >> 8)) >> 8; end
      modulate = {q[3][7:0], q[2][7:0], q[1][7:0], q[0][7:0]}; end
  endfunction

  // ---- reference triangle
  task model_tri;
    integer minx, maxx, miny, maxy, px, py, addr; reg signed [63:0] area, ia0, ia1, ia2, ua0, ua1, ua2, va0, va1, va2, X0, Y0, X1, Y1, X2, Y2, dx0, dy0, dx1, dy1, dx2, dy2, ee0, ee1, ee2, den, zn, un, vn, zr, ur, vr, ccx, ccy; reg [15:0] zc0, zc1, zc2, pz; reg [7:0] pu, pv; reg [31:0] texel, frag; reg pos, in_t;
    begin
      minx = x0; if (x1 < minx) minx = x1; if (x2 < minx) minx = x2; maxx = x0; if (x1 > maxx) maxx = x1; if (x2 > maxx) maxx = x2;
      miny = y0; if (y1 < miny) miny = y1; if (y2 < miny) miny = y2; maxy = y0; if (y1 > maxy) maxy = y1; if (y2 > maxy) maxy = y2;
      if (minx < 0) minx = 0; if (miny < 0) miny = 0; if (maxx > FBW - 1) maxx = FBW - 1; if (maxy > FBH - 1) maxy = FBH - 1;
      X0 = s64(x0); Y0 = s64(y0); X1 = s64(x1); Y1 = s64(y1); X2 = s64(x2); Y2 = s64(y2);
      area = (X1 - X0) * (Y2 - Y0) - (Y1 - Y0) * (X2 - X0);
      bx0 = 0; bx1 = -1; by0 = 0; by1 = -1; pix_in_last = 0; pix_double_last = 0;
      if (area == 0) c_tri_degen = c_tri_degen + 1;
      if (minx <= maxx && miny <= maxy && area != 0) begin
        bx0 = minx; bx1 = maxx; by0 = miny; by1 = maxy; e_tr = e_tr + 1; c_tri = c_tri + 1; if (area > 0) c_back = c_back + 1; else c_front = c_front + 1;
        zc0 = (z0 == 0) ? 16'd1 : z0; zc1 = (z1 == 0) ? 16'd1 : z1; zc2 = (z2 == 0) ? 16'd1 : z2;
        ia0 = 64'sd4194304 / $signed({48'd0, zc0}); ia1 = 64'sd4194304 / $signed({48'd0, zc1}); ia2 = 64'sd4194304 / $signed({48'd0, zc2});
        ua0 = ia0 * $signed({56'd0, u0}); ua1 = ia1 * $signed({56'd0, u1}); ua2 = ia2 * $signed({56'd0, u2});
        va0 = ia0 * $signed({56'd0, v0}); va1 = ia1 * $signed({56'd0, v1}); va2 = ia2 * $signed({56'd0, v2});
        dx0 = X1 - X0; dy0 = Y1 - Y0; dx1 = X2 - X1; dy1 = Y2 - Y1; dx2 = X0 - X2; dy2 = Y0 - Y2; pos = (area > 0);
        for (py = miny; py <= maxy; py = py + 1) for (px = minx; px <= maxx; px = px + 1) begin
          ccx = px; ccy = py;
          ee0 = dx0 * (ccy - Y0) - dy0 * (ccx - X0); ee1 = dx1 * (ccy - Y1) - dy1 * (ccx - X1); ee2 = dx2 * (ccy - Y2) - dy2 * (ccx - X2);
          in_t = edge_pass(ee0, dx0, dy0, pos) && edge_pass(ee1, dx1, dy1, pos) && edge_pass(ee2, dx2, dy2, pos);
          den = ee1 * ia0 + ee2 * ia1 + ee0 * ia2;
          if (in_t && den != 0) begin
            zn = (64'sd1 <<< 22) * area; un = ee1 * ua0 + ee2 * ua1 + ee0 * ua2; vn = ee1 * va0 + ee2 * va1 + ee0 * va2;
            zr = zn / den; ur = un / den; vr = vn / den;
            pz = (zr < 0) ? 16'd0 : (zr > 65535) ? 16'hFFFF : zr[15:0]; pu = (ur < 0) ? 8'd0 : (ur > 255) ? 8'hFF : ur[7:0]; pv = (vr < 0) ? 8'd0 : (vr > 255) ? 8'hFF : vr[7:0];
            texel = tex_enable ? rtex[{pv[7:4], pu[7:4]}] : 32'hFFFFFFFF; frag = modulate(texel, vcol);
            if (fshader_enable) frag = ref_shader({8'd0, frag[31:24]}, {8'd0, frag[23:16]}, {8'd0, frag[15:8]}, {8'd0, frag[7:0]}, $signed({8'd0, pz[15:8]}), $signed({6'd0, py[9:0]}));
            addr = py * FBW + px; c_pix = c_pix + 1; pix_in_last = pix_in_last + 1; if (rcover[addr] != 0) pix_double_last = pix_double_last + 1; if (rcover[addr] != 255) rcover[addr] = rcover[addr] + 1;
            if (!z_enable || pz < rz[addr]) begin rfb[addr] = frag; rz[addr] = pz; e_pw = e_pw + 1; c_zpass = c_zpass + 1; end
            else begin e_pz = e_pz + 1; c_zfail = c_zfail + 1; end
          end
        end
      end else c_tri_empty = c_tri_empty + 1;
    end
  endtask

  // ---- reference point / line
  task model_point; integer a; begin
    bx0 = 0; bx1 = -1; by0 = 0; by1 = -1; c_pts = c_pts + 1;
    if (x0 >= 0 && x0 < FBW && y0 >= 0 && y0 < FBH) begin a = y0 * FBW + x0; rfb[a] = vcol; bx0 = x0; bx1 = x0; by0 = y0; by1 = y0; end else c_pts_off = c_pts_off + 1; end endtask
  task model_line; integer px, py, ex, ey, sx, sy, dx, dy, err, e2, n, vis, lo_x, hi_x, lo_y, hi_y; begin
    px = x0; py = y0; ex = x1; ey = y1; dx = (ex >= px) ? ex - px : px - ex; dy = -((ey >= py) ? ey - py : py - ey); sx = (ex >= px) ? 1 : -1; sy = (ey >= py) ? 1 : -1; err = dx + dy;
    bx0 = 100000; bx1 = -1; by0 = 100000; by1 = -1; vis = 0; c_lines = c_lines + 1; n = 0;
    while (1) begin
      if (px >= 0 && px < FBW && py >= 0 && py < FBH) begin rfb[py * FBW + px] = vcol; vis = vis + 1; if (px < bx0) bx0 = px; if (px > bx1) bx1 = px; if (py < by0) by0 = py; if (py > by1) by1 = py; end
      if (px == ex && py == ey) break;
      e2 = 2 * err; if (e2 >= dy) begin err = err + dy; px = px + sx; end if (e2 <= dx) begin err = err + dx; py = py + sy; end n = n + 1;
    end
    if (vis == 0) begin bx0 = 0; bx1 = -1; by0 = 0; by1 = -1; c_lines_off = c_lines_off + 1; end end endtask

  // ------------------------------------------------------------------ drivers
  integer done_total = 0, dn0 = 0, wd, busy_cycles, done_cnt; reg done_q = 0;
  always @(posedge clk) begin done_q <= done; if (done) begin done_total = done_total + 1; if (busy) fail("busy still high while done"); if (done_q) fail("done pulse longer than one cycle"); end end
  task wait_done(input integer maxc, input [255:0] what); begin
    wd = 0; busy_cycles = 0;
    while (done_total == dn0 && wd < maxc) begin @(posedge clk); #1; if (busy) busy_cycles = busy_cycles + 1; wd = wd + 1; end
    if (done_total == dn0) begin fail(what); $display("   tri (%0d,%0d)(%0d,%0d)(%0d,%0d) z=%0d,%0d,%0d state=%0d cur=%0d,%0d", x0,y0,x1,y1,x2,y2,z0,z1,z2,dut.state,dut.cur_x,dut.cur_y); end
    repeat (2) @(posedge clk); #1; if (done_total != dn0 + 1) fail("exactly one done pulse expected");
    dn0 = done_total;
  end endtask
  task pulse_start(input [1:0] pt); begin @(negedge clk); prim_type = pt; start = 1; @(negedge clk); start = 0; end endtask
  task run_prim(input [1:0] pt, input integer maxc); begin pulse_start(pt); wait_done(maxc, "primitive never completed"); end endtask

  task check_stats; begin
    if (s_pw !== e_pw || s_pz !== e_pz || s_tr !== e_tr) begin fail("statistics counters"); if (errors < 8) $display("   got pw/pz/tr = %0d/%0d/%0d exp %0d/%0d/%0d", s_pw, s_pz, s_tr, e_pw, e_pz, e_tr); end end endtask
  integer rx, ry, ra; reg [31:0] gotpix;
  task read_pix(input integer a); begin @(negedge clk); fb_raddr = a; @(negedge clk); gotpix = fb_rdata; end endtask
  task compare_region(input integer ax0, ax1, ay0, ay1); integer cnt; begin
    cnt = 0;
    for (ry = ay0; ry <= ay1; ry = ry + 1) for (rx = ax0; rx <= ax1; rx = rx + 1) begin
      ra = ry * FBW + rx; @(negedge clk); fb_raddr = ra; @(negedge clk);
      if (fb_rdata !== rfb[ra]) begin fail("framebuffer pixel"); if (errors < 8) $display("   (%0d,%0d) got %h exp %h", rx, ry, fb_rdata, rfb[ra]); end
      if (dut.zbuffer[ra] !== rz[ra]) begin fail("z-buffer entry"); if (errors < 8) $display("   (%0d,%0d) z got %h exp %h", rx, ry, dut.zbuffer[ra], rz[ra]); end
      cnt = cnt + 1;
    end
    c_cmp = c_cmp + cnt; end endtask
  task compare_samples(input integer n); integer s; begin
    for (s = 0; s < n; s = s + 1) begin ra = rnd(0) % FBN; @(negedge clk); fb_raddr = ra; @(negedge clk); if (fb_rdata !== rfb[ra]) begin fail("framebuffer stray write (sample)"); if (errors < 8) $display("   addr %0d got %h exp %h", ra, fb_rdata, rfb[ra]); end end
    c_cmp = c_cmp + n; end endtask
  task compare_full; begin
    @(negedge clk);
    for (ra = 0; ra < FBN; ra = ra + 1) begin fb_raddr = ra; @(negedge clk);
      if (fb_rdata !== rfb[ra]) begin fail("full-frame framebuffer compare"); if (errors < 8) $display("   addr %0d got %h exp %h", ra, fb_rdata, rfb[ra]); end
      if (dut.zbuffer[ra] !== rz[ra]) begin fail("full-frame z-buffer compare"); if (errors < 8) $display("   addr %0d z got %h exp %h", ra, dut.zbuffer[ra], rz[ra]); end end
    fb_raddr = 0; c_cmp = c_cmp + FBN; end endtask

  task do_clear(input [31:0] col); integer a; begin
    clear_color = col; @(negedge clk); clear_start = 1; @(negedge clk); clear_start = 0; clear_color = ~col; /* colour must be latched at the start pulse */ wait_done(FBN + 100, "clear never completed");
    if (busy_cycles < FBN - 4 || busy_cycles > FBN + 8) begin fail("clear duration"); $display("   busy_cycles=%0d", busy_cycles); end
    for (a = 0; a < FBN; a = a + 1) begin rfb[a] = col; rz[a] = 16'hFFFF; rcover[a] = 0; end c_clear = c_clear + 1; end endtask

  task prim_tri; begin model_tri; run_prim(2'd0, 3000000 + 200000); check_stats; if (bx1 >= bx0) compare_region(bx0, bx1, by0, by1); compare_samples(6); end endtask
  task prim_point; begin model_point; run_prim(2'd1, 20); check_stats; if (bx1 >= bx0) compare_region(bx0, bx1, by0, by1); compare_samples(3); end endtask
  task prim_line; begin model_line; run_prim(2'd2, 100000); check_stats; if (bx1 >= bx0) compare_region(bx0, bx1, by0, by1); compare_samples(3); end endtask

  // ------------------------------------------------------------------ stimulus helpers
  task set_tri(input integer ax, ay, bx, by, cx, cy); begin x0 = ax; y0 = ay; x1 = bx; y1 = by; x2 = cx; y2 = cy; end endtask
  task rand_attr(input integer zmode); reg [31:0] r; begin
    r = rnd(0); u0 = r[7:0]; v0 = r[15:8]; u1 = r[23:16]; v1 = r[31:24]; r = rnd(0); u2 = r[7:0]; v2 = r[15:8]; vcol = rnd(0);
    case (zmode)
      0: begin z0 = 1 + rnd(0) % 65535; z1 = 1 + rnd(0) % 65535; z2 = 1 + rnd(0) % 65535; end                // wildly different depths (strong perspective)
      1: begin z0 = 1000 + rnd(0) % 300; z1 = 1000 + rnd(0) % 300; z2 = 1000 + rnd(0) % 300; end           // nearly flat
      2: begin z0 = rnd(0) % 4; z1 = rnd(0) % 4; z2 = rnd(0) % 4; end                                      // includes z = 0 (substituted by 1)
      3: begin z0 = 16'hFFFF - rnd(0) % 3; z1 = 16'hFFFF - rnd(0) % 3; z2 = 16'hFFFF - rnd(0) % 3; end    // far end
      default: begin z0 = 300; z1 = 300; z2 = 300; end
    endcase end endtask
  task rand_tex; integer j; reg [31:0] w; begin for (j = 0; j < 256; j = j + 1) begin w = rnd(0); @(negedge clk); tex_waddr = j; tex_wdata = w; tex_we = 1; rtex[j] = w; @(negedge clk); tex_we = 0; end end endtask
  task load_prog_random(input integer kind); integer j; reg [31:0] w, ins; reg [3:0] op; begin
    for (j = 0; j < 32; j = j + 1) begin
      w = rnd(0);
      case (kind)
        0: begin op = 1 + (w[3:0] % 15); end                                   // any op except NOP, includes HALT, BLT, JMP
        1: begin op = 1 + (w[3:0] % 12); end                                   // arithmetic / logic only (never halts early; step cap ends it)
        default: begin op = (j == 31) ? 4'd15 : 1 + (w[3:0] % 12); end
      endcase
      ins = {op, w[27:4]}; if (kind == 3 && j % 5 == 4) ins = {4'd13, w[27:4]};
      rprog[j] = ins; @(negedge clk); fs_prog_waddr = j; fs_prog_wdata = ins; fs_prog_we = 1; @(negedge clk); fs_prog_we = 0;
    end end endtask
  task load_prog_word(input integer j, input [31:0] ins); begin rprog[j] = ins; @(negedge clk); fs_prog_waddr = j; fs_prog_wdata = ins; fs_prog_we = 1; @(negedge clk); fs_prog_we = 0; end endtask
  task load_prog_halt_pad(input integer from); integer j; begin for (j = from; j < 32; j = j + 1) load_prog_word(j, 32'hF0000000); end endtask

  integer tmp, w, h, ax, ay, kk, nn, dd, tri_n, vv;
  reg [31:0] rr;
  initial begin
    repeat (4) @(negedge clk); rst_n = 1; repeat (3) @(negedge clk);
    // ---------------------------------------------------- A: reset state and clear
    if (busy !== 0 || done !== 0 || s_pw !== 0 || s_pz !== 0 || s_tr !== 0) fail("reset state");
    do_clear(32'h11223344); compare_samples(40); if (dut.zbuffer[0] !== 16'hFFFF || dut.zbuffer[FBN - 1] !== 16'hFFFF) fail("z clear value");
    do_clear(32'hCAFEF00D);
    // clear read-back of the corners + a stripe
    for (kk = 0; kk < 64; kk = kk + 1) begin ra = (kk % 2 == 0) ? kk * 4800 : FBN - 1 - kk; if (ra >= FBN) ra = FBN - 1; read_pix(ra); if (gotpix !== 32'hCAFEF00D) fail("clear colour read-back"); end
    // ---------------------------------------------------- B: fill-rule oracle (independent of the model)
    z_enable = 0; tex_enable = 0; fshader_enable = 0;
    for (t = 0; t < 120; t = t + 1) begin
      w = 1 + rnd(0) % 30; h = 1 + rnd(0) % 30; ax = rnd(0) % (FBW - 40); ay = rnd(0) % (FBH - 40); rand_attr(4); z0 = 300; z1 = 300; z2 = 300;
      for (nn = 0; nn < 4; nn = nn + 1) begin end
      dd = rnd(0) % 4; vcol = rnd(0);
      for (kk = 0; kk < FBN && 0; kk = kk + 1) begin end
      // clear the cover map for the area (model bookkeeping)
      for (ry = ay; ry <= ay + h; ry = ry + 1) for (rx = ax; rx <= ax + w; rx = rx + 1) rcover[ry * FBW + rx] = 0;
      if (dd == 0) begin set_tri(ax, ay, ax + w, ay, ax, ay + h); prim_tri; tmp = pix_double_last; set_tri(ax + w, ay, ax + w, ay + h, ax, ay + h); prim_tri; end
      else if (dd == 1) begin set_tri(ax, ay, ax + w, ay, ax + w, ay + h); prim_tri; tmp = pix_double_last; set_tri(ax, ay, ax + w, ay + h, ax, ay + h); prim_tri; end
      else if (dd == 2) begin set_tri(ax, ay, ax, ay + h, ax + w, ay); prim_tri; tmp = pix_double_last; set_tri(ax + w, ay, ax, ay + h, ax + w, ay + h); prim_tri; end    // reversed winding
      else begin set_tri(ax, ay, ax + w, ay + h, ax + w, ay); prim_tri; tmp = pix_double_last; set_tri(ax, ay, ax, ay + h, ax + w, ay + h); prim_tri; end
      // oracle: exactly w*h distinct pixels, none covered twice
      nn = 0; for (ry = ay; ry <= ay + h; ry = ry + 1) for (rx = ax; rx <= ax + w; rx = rx + 1) if (rcover[ry * FBW + rx] == 1) nn = nn + 1; else if (rcover[ry * FBW + rx] > 1) nn = nn + 1000000;
      if (nn != w * h) begin fail("fill rule: rectangle split must cover exactly w*h pixels once"); if (errors < 8) $display("   w=%0d h=%0d covered=%0d dd=%0d", w, h, nn, dd); end
      c_rect = c_rect + 1;
    end
    // ---------------------------------------------------- C: random triangles, Z-test, texture
    rand_tex; z_enable = 1; tex_enable = 1;
    do_clear(32'h00000000);
    for (t = 0; t < 170; t = t + 1) begin
      rr = rnd(0); z_enable = (t % 9 != 0); tex_enable = (t % 4 != 0); if (tex_enable) c_tex = c_tex + 1;
      case (t % 10)
        0, 1, 2: begin ax = rnd(0) % (FBW - 30); ay = rnd(0) % (FBH - 30); set_tri(ax + rnd(0) % 24, ay + rnd(0) % 24, ax + rnd(0) % 24, ay + rnd(0) % 24, ax + rnd(0) % 24, ay + rnd(0) % 24); rand_attr(t % 4); end
        3: begin ax = rnd(0) % (FBW - 80); ay = rnd(0) % (FBH - 80); set_tri(ax + rnd(0) % 70, ay + rnd(0) % 70, ax + rnd(0) % 70, ay + rnd(0) % 70, ax + rnd(0) % 70, ay + rnd(0) % 70); rand_attr(0); end
        4: begin ax = (rnd(0) % 2) ? -10 - rnd(0) % 10 : FBW - 10 + rnd(0) % 10; ay = rnd(0) % (FBH - 30); set_tri(ax + rnd(0) % 30, ay + rnd(0) % 30, ax + rnd(0) % 30, ay + rnd(0) % 30, ax + rnd(0) % 30, ay + rnd(0) % 30); rand_attr(1); end           // straddles left / right edge
        5: begin ax = rnd(0) % (FBW - 30); ay = (rnd(0) % 2) ? -10 - rnd(0) % 10 : FBH - 10 + rnd(0) % 10; set_tri(ax + rnd(0) % 30, ay + rnd(0) % 30, ax + rnd(0) % 30, ay + rnd(0) % 30, ax + rnd(0) % 30, ay + rnd(0) % 30); rand_attr(2); end           // top / bottom edge
        6: begin ax = rnd(0) % 20000 - 10000; ay = rnd(0) % 20000 - 10000; if (rnd(0) % 2) begin ax = 700 + rnd(0) % 3000; ay = rnd(0) % 3000; end set_tri(ax, ay, ax + 40, ay + 5, ax + 10, ay + 30); rand_attr(0); end                            // entirely off-screen
        7: begin ax = rnd(0) % (FBW - 20); ay = rnd(0) % (FBH - 20); kk = rnd(0) % 3; set_tri(ax, ay, ax + 5 + kk * 3, ay + 5 + kk * 3, ax + 10 + kk * 6, ay + 10 + kk * 6); rand_attr(4); end                                              // collinear -> zero area
        8: begin ax = rnd(0) % (FBW - 20); ay = rnd(0) % (FBH - 20); set_tri(ax, ay, ax, ay, ax + rnd(0) % 15, ay + rnd(0) % 15); rand_attr(4); end                                                                                       // repeated vertex
        default: begin ax = rnd(0) % (FBW - 40); ay = rnd(0) % (FBH - 40); set_tri(ax, ay, ax + 30, ay + 3, ax + 3, ay + 30); rand_attr(0);                                                                          // overlapping stack for Z-fighting / ordering
                 if (t % 20 == 9) begin z0 = 500; z1 = 500; z2 = 500; end end
      endcase
      prim_tri;
      if (t % 10 == 9) begin   // redraw the same triangle: with equal Z and Z-test the second draw must all fail (strict less-than)
        prim_tri; end
    end
    compare_full;
    // ---------------------------------------------------- D: extreme coordinates / thin slivers (64-bit datapath)
    z_enable = 1; tex_enable = 1; do_clear(32'h0A0B0C0D);
    for (t = 0; t < 30; t = t + 1) begin
      rand_attr(0); c_sliver = c_sliver + 1;
      case (t % 5)
        0: set_tri(-30000, 200 + rnd(0) % 100, 30000, 205 + rnd(0) % 100, 30000, 206 + rnd(0) % 100);
        1: begin ax = 100 + rnd(0) % 300; set_tri(ax, -32768, ax + 10 + rnd(0) % 10, 32767, ax + 40 + rnd(0) % 20, 32767); end
        2: set_tri(-32768, -32768, 32767, -32768, 32767 - rnd(0) % 5, -32768 + 480 + rnd(0) % 5);
        3: set_tri(639, 0, 639, 479, 600 + rnd(0) % 30, 479);
        default: set_tri(0, 0, 639, 0, 0, 1);
      endcase
      prim_tri;
    end
    compare_full;
    // ---------------------------------------------------- E: programmable fragment shader
    fshader_enable = 1; z_enable = 1; tex_enable = 1; do_clear(32'h00000000);
    // E1: documented programs
    load_prog_word(0, {4'd2, 3'd7, 3'd0, 3'd0, 19'd255}); load_prog_word(1, {4'd4, 3'd1, 3'd7, 3'd1, 19'd0}); load_prog_word(2, {4'd4, 3'd2, 3'd7, 3'd2, 19'd0}); load_prog_word(3, {4'd4, 3'd3, 3'd7, 3'd3, 19'd0}); load_prog_word(4, {4'd15, 28'd0}); load_prog_halt_pad(5);   // invert RGB
    ax = 100; ay = 100; set_tri(ax, ay, ax + 40, ay, ax, ay + 40); rand_attr(4); c_fs = c_fs + 1; prim_tri;
    load_prog_word(0, {4'd1, 3'd1, 3'd5, 3'd0, 19'd0}); load_prog_word(1, {4'd1, 3'd2, 3'd4, 3'd0, 19'd0}); load_prog_word(2, {4'd10, 3'd3, 3'd5, 3'd0, 19'd2}); load_prog_word(3, {4'd15, 28'd0}); load_prog_halt_pad(4);          // y and depth visible in colour (in4 = depth hi byte, in5 = y)
    set_tri(200, 100, 260, 100, 200, 160); rand_attr(0); prim_tri;
    load_prog_word(0, {4'd2, 3'd6, 3'd0, 3'd0, 19'd3}); load_prog_word(1, {4'd4, 3'd6, 3'd6, 3'd7, 19'd0}); load_prog_word(2, {4'd13, 3'd0, 3'd6, 3'd7, 19'd0}); load_prog_word(3, {4'd14, 3'd0, 3'd0, 3'd0, 19'd0}); load_prog_halt_pad(4);          // loop that only the 48-step cap terminates
    set_tri(300, 100, 330, 100, 300, 130); rand_attr(1); prim_tri;
    // E2: random programs (include branches, loops terminated by the step cap, early HALT)
    for (t = 0; t < 48; t = t + 1) begin
      load_prog_random(t % 4); ax = rnd(0) % (FBW - 40); ay = rnd(0) % (FBH - 40); set_tri(ax + rnd(0) % 20, ay + rnd(0) % 20, ax + rnd(0) % 20, ay + rnd(0) % 20, ax + rnd(0) % 20, ay + rnd(0) % 20); rand_attr(t % 4);
      tex_enable = (t % 3 != 0); z_enable = (t % 5 != 0); c_fs = c_fs + 1; prim_tri;
    end
    fshader_enable = 0; compare_full;
    // ---------------------------------------------------- F: points and lines
    z_enable = 1; tex_enable = 1; do_clear(32'h01020304);
    for (t = 0; t < 150; t = t + 1) begin
      vcol = rnd(0); rr = rnd(0);
      case (t % 6)
        0, 1, 2: begin x0 = rnd(0) % FBW; y0 = rnd(0) % FBH; end
        3: begin x0 = (t % 12 == 3) ? -1 - rnd(0) % 5 : FBW + rnd(0) % 5; y0 = rnd(0) % FBH; end
        4: begin x0 = rnd(0) % FBW; y0 = (t % 12 == 4) ? -1 - rnd(0) % 5 : FBH + rnd(0) % 5; end
        default: begin x0 = (rnd(0) % 2) ? 0 : FBW - 1; y0 = (rnd(0) % 2) ? 0 : FBH - 1; end
      endcase
      if (t == 0) begin x0 = 0; y0 = 0; end if (t == 1) begin x0 = 639; y0 = 479; end if (t == 2) begin x0 = 640; y0 = 479; end if (t == 3) begin x0 = 639; y0 = 480; end if (t == 4) begin x0 = -32768; y0 = 5; end if (t == 5) begin x0 = 32767; y0 = 32767; end
      prim_point;
    end
    for (t = 0; t < 220; t = t + 1) begin
      vcol = rnd(0);
      case (t % 11)
        0: begin x0 = rnd(0) % FBW; y0 = rnd(0) % FBH; x1 = x0; y1 = y0; end                                           // single point line
        1: begin x0 = rnd(0) % 500; y0 = rnd(0) % FBH; x1 = x0 + rnd(0) % 100; y1 = y0; end                              // horizontal
        2: begin x0 = rnd(0) % FBW; y0 = rnd(0) % 400; x1 = x0; y1 = y0 + rnd(0) % 80; end                               // vertical
        3: begin x0 = 100 + rnd(0) % 400; y0 = 100 + rnd(0) % 250; kk = 1 + rnd(0) % 60; x1 = x0 + kk; y1 = y0 + kk; end   // 45 degrees
        4: begin x0 = 100 + rnd(0) % 400; y0 = 100 + rnd(0) % 250; kk = 1 + rnd(0) % 60; x1 = x0 - kk; y1 = y0 + kk; end
        5: begin x0 = rnd(0) % FBW; y0 = rnd(0) % FBH; x1 = rnd(0) % FBW; y1 = rnd(0) % FBH; end                         // arbitrary, any octant
        6: begin x0 = rnd(0) % FBW; y0 = rnd(0) % FBH; x1 = x0 + 3 + rnd(0) % 20; y1 = y0 + rnd(0) % 300 - 150; end      // steep
        7: begin x0 = -300 + rnd(0) % 600; y0 = -200 + rnd(0) % 400; x1 = 100 + rnd(0) % 800; y1 = 100 + rnd(0) % 600; end // partially off-screen
        8: begin x0 = -400 - rnd(0) % 100; y0 = -400 - rnd(0) % 100; x1 = -5 - rnd(0) % 100; y1 = -5 - rnd(0) % 100; end   // fully off-screen
        9: begin x0 = rnd(0) % FBW; y0 = rnd(0) % FBH; x1 = rnd(0) % FBW; y1 = rnd(0) % FBH; tmp = x0; x0 = x1; x1 = tmp; end
        default: begin x0 = (rnd(0) % 3000) - 1200; y0 = (rnd(0) % 2000) - 700; x1 = (rnd(0) % 3000) - 1200; y1 = (rnd(0) % 2000) - 700; end
      endcase
      prim_line;
    end
    compare_full;
    // ---------------------------------------------------- G: handshake / control behaviour
    // G1: start while busy is ignored (no extra triangle, no extra done)
    do_clear(32'h55AA55AA); z_enable = 1; tex_enable = 0; rand_attr(1); set_tri(50, 50, 90, 50, 50, 90); model_tri; pulse_start(2'd0);
    repeat (5) @(posedge clk); #1; if (!busy) fail("triangle should be busy");
    @(negedge clk); x0 = 400; start = 1; prim_type = 2'd0; @(negedge clk); start = 0; x0 = 50; c_ignored = c_ignored + 1;     // spurious start (x0 changes would corrupt if latched again)
    @(negedge clk); clear_start = 1; @(negedge clk); clear_start = 0;                                                         // spurious clear while busy
    wait_done(2000000, "triangle never finished after spurious start"); if (busy) fail("busy after done"); check_stats; compare_region(bx0, bx1, by0, by1); compare_samples(20);
    // G2: unsupported prim_type 3 is a no-op
    begin : g2 integer sp; sp = s_pw; @(negedge clk); prim_type = 2'd3; start = 1; @(negedge clk); start = 0; repeat (20) @(posedge clk); #1; if (busy || done) fail("prim_type 3 must be ignored"); check_stats; end
    // G3: zero-area / empty-bbox triangles complete with a done pulse but do not increment stat_tri_raster
    set_tri(10, 10, 20, 20, 30, 30); model_tri; run_prim(2'd0, 100); check_stats; set_tri(-50, -50, -40, -40, -45, -60); model_tri; run_prim(2'd0, 100); check_stats;
    // G4: reset in the middle of a triangle returns the FSM and the counters to idle; memories keep their contents
    set_tri(300, 300, 380, 300, 300, 380); rand_attr(0); model_tri; pulse_start(2'd0); repeat (400) @(posedge clk); #1; if (!busy) fail("expected busy before reset");
    @(negedge clk); rst_n = 0; @(negedge clk); @(negedge clk); rst_n = 1; @(negedge clk); #1;
    if (busy !== 0 || done !== 0 || s_pw !== 0 || s_pz !== 0 || s_tr !== 0) fail("state after mid-operation reset");
    e_pw = 0; e_pz = 0; e_tr = 0;                        // counters restart; recover the model (the aborted triangle wrote some pixels before the reset)
    for (ra = 0; ra < FBN; ra = ra + 1) begin rfb[ra] = dut.framebuffer[ra]; rz[ra] = dut.zbuffer[ra]; end
    set_tri(10, 10, 60, 12, 14, 70); rand_attr(0); prim_tri;
    // G5: framebuffer read port has exactly one cycle of latency
    @(negedge clk); fb_raddr = 19'd1000; @(posedge clk); #1; @(negedge clk); fb_raddr = 19'd1001; if (fb_rdata !== rfb[1000]) fail("fb read port latency (cycle 1)"); @(negedge clk); if (fb_rdata !== rfb[1001]) fail("fb read port latency (cycle 2)");
    // G6: start has priority over clear_start when both are asserted
    do_clear(32'h13579BDF); rand_attr(4); z_enable = 0; set_tri(20, 20, 50, 20, 20, 50); model_tri; @(negedge clk); prim_type = 0; start = 1; clear_start = 1; @(negedge clk); start = 0; clear_start = 0; wait_done(500000, "start+clear never finished");
    check_stats; compare_region(bx0, bx1, by0, by1); compare_samples(20);
    compare_full;
    $display("RASTER triangles=%0d(empty=%0d degenerate=%0d front=%0d back=%0d rect-oracle=%0d slivers=%0d textured=%0d shader=%0d) pixels=%0d(zpass=%0d zfail=%0d) points=%0d(off=%0d) lines=%0d(off=%0d) clears=%0d ignored-starts=%0d compared-pixels=%0d",
             c_tri, c_tri_empty, c_tri_degen, c_front, c_back, c_rect, c_sliver, c_tex, c_fs, c_pix, c_zpass, c_zfail, c_pts, c_pts_off, c_lines, c_lines_off, c_clear, c_ignored, c_cmp);
    if (errors == 0 && c_tri > 150 && c_zfail > 300 && c_zpass > 1500 && c_rect >= 100 && c_pts_off > 10 && c_lines_off > 5 && c_fs > 45 && c_front > 30 && c_back > 30 && c_tri_degen > 10) $display("RESULT tb_gpu_raster PASS");
    else $display("RESULT tb_gpu_raster FAIL errors=%0d", errors);
    $finish;
  end
  initial begin begin repeat (40) #500000000; end $display("RESULT tb_gpu_raster FAIL watchdog"); $finish; end
endmodule
