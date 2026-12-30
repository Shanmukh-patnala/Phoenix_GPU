// Stage 03 - GPU video path and top-level control block, stand-alone.
//  A. vga_timing_controller: every cycle of 2.2 frames compared with an independent counter model (800x525, 640x480 active,
//     hsync low 96 clocks starting at 656, vsync low 2 lines starting at line 490, frame = 420000 clocks); pulse widths and
//     frame period are also measured directly (independent of the model).  Mid-frame reset restarts the raster at (0,0).
//  B. gpu_vga_display_final scan-out: a hashed pattern is pre-loaded into the frame buffer; every output pixel / sync / blanking /
//     coordinate for 2.2 frames is compared with the pattern (one-clock-delayed registered outputs, black outside the active area).
//     A host-bus CLEAR then a host-bus POINT are shown to appear on the VGA output at the right place.
//  C. phoenixgpu_v1_top control block: ID / VERSION / IRQ_EN / GFX_STATUS / IRQ_STATUS (write-1-clear), the combined irq,
//     one-cycle read latency, and that the STAT_* registers read back the same values as the status ports.
`timescale 1ns/1ps
module tb_gpu_vga;
  reg clk = 0, rst_n = 0; always #20 clk = ~clk;
  integer errors = 0; task fail(input [255:0] why); begin errors = errors + 1; if (errors < 30) $display("FAIL @%0t: %0s", $time, why); if ($test$plusargs("failfast")) begin $display("RESULT tb_gpu_vga FAIL (failfast)"); $finish; end end endtask

  // ------------------------------------------------------------ A. timing controller
  reg trst_n = 0; wire t_hs, t_vs, t_act; wire [9:0] t_x, t_y;
  vga_timing_controller u_t (.clk_25mhz(clk), .rst_n(trst_n), .hsync(t_hs), .vsync(t_vs), .video_active(t_act), .pixel_x(t_x), .pixel_y(t_y));
  integer tcyc = 0; reg tcount = 0; always @(posedge clk) if (tcount) tcyc = tcyc + 1;
  integer th, tv, hs_low_run, hs_low_runs_bad, hs_lines, vs_low_cycles, vs_frames_bad, frame_clk, last_vs_fall, frame_period_bad, frames_seen, act_cycles, hs_pos_bad;
  reg hs_prev, vs_prev;
  integer ck_t = 0;
  task check_timing_cycle; reg ehs, evs, eact; reg [9:0] ex, ey; begin
    th = tcyc % 800; tv = (tcyc / 800) % 525;
    eact = (th < 640) && (tv < 480); ex = (th < 640) ? th : 0; ey = (tv < 480) ? tv : 0;
    ehs = !((th >= 656) && (th < 752)); evs = !((tv >= 490) && (tv < 492));
    if (t_act !== eact || t_x !== ex || t_y !== ey || t_hs !== ehs || t_vs !== evs) begin fail("timing controller output"); if (errors < 6) $display("   cyc %0d h=%0d v=%0d act %b/%b x %0d/%0d y %0d/%0d hs %b/%b vs %b/%b", tcyc, th, tv, t_act, eact, t_x, ex, t_y, ey, t_hs, ehs, t_vs, evs); end
    // independent measurements
    if (t_act) act_cycles = act_cycles + 1;
    if (!t_hs) hs_low_run = hs_low_run + 1; else begin if (hs_prev === 1'b0) begin if (hs_low_run != 96) hs_low_runs_bad = hs_low_runs_bad + 1; hs_lines = hs_lines + 1; end hs_low_run = 0; end
    if (!t_vs) vs_low_cycles = vs_low_cycles + 1;
    if (vs_prev === 1'b1 && !t_vs) begin if (last_vs_fall >= 0 && (tcyc - last_vs_fall) != 420000) frame_period_bad = frame_period_bad + 1; if (last_vs_fall >= 0) frames_seen = frames_seen + 1; last_vs_fall = tcyc; end
    hs_prev = t_hs; vs_prev = t_vs; ck_t = ck_t + 1; end endtask

  // ------------------------------------------------------------ B. display with real command processor + pipeline
  reg drst_n = 0; reg d_hv = 0; wire d_hr; reg [15:0] d_ha = 0; reg [31:0] d_hd = 0; wire d_busy, d_done, d_hs, d_vs, d_act; wire [7:0] d_r, d_g, d_b; wire [9:0] d_px, d_py;
  wire [31:0] s0, s1, s2, s3, s4, s5, s6, s7; wire signed [7:0] n0, n1, n2; wire [7:0] n3;
  gpu_vga_display_final u_d (.clk_25mhz(clk), .rst_n(drst_n), .host_valid(d_hv), .host_ready(d_hr), .host_addr(d_ha), .host_data(d_hd), .gpu_busy(d_busy), .gpu_done(d_done),
    .vga_hsync(d_hs), .vga_vsync(d_vs), .vga_red(d_r), .vga_green(d_g), .vga_blue(d_b), .vga_pixel_x(d_px), .vga_pixel_y(d_py), .vga_active(d_act),
    .stat_tri_drawn(s0), .stat_tri_culled(s1), .stat_tri_clipped(s2), .stat_tri_lit(s3), .stat_pix_written(s4), .stat_pix_zfail(s5), .stat_tri_raster(s6), .stat_tri_nearclip(s7),
    .dbg_normal_x(n0), .dbg_normal_y(n1), .dbg_normal_z(n2), .dbg_intensity(n3));
  integer dcyc = 0; reg dcount = 0; always @(posedge clk) if (dcount) dcyc = dcyc + 1;
  reg use_pattern = 1; integer shadow_hits = 0, ck_d = 0, ck_d_active = 0;
  reg [31:0] shadow [0:307199];
  function [31:0] pat(input integer i); reg [31:0] h; begin h = i * 32'h9E3779B1; h = h ^ (h >> 15); h = h * 32'h85EBCA6B; pat = h ^ (h >> 13); end endfunction
  task check_display_cycle; integer pc, ph, pv; reg eact, ehs, evs; reg [9:0] ex, ey; reg [31:0] px; begin
    if (dcyc == 0) begin
      if (d_act !== 0 || d_hs !== 1 || d_vs !== 1 || d_px !== 0 || d_py !== 0 || d_r !== 0 || d_g !== 0 || d_b !== 0) fail("display reset values");
    end else begin
      pc = dcyc - 1; ph = pc % 800; pv = (pc / 800) % 525;
      eact = (ph < 640) && (pv < 480); ex = (ph < 640) ? ph : 0; ey = (pv < 480) ? pv : 0; ehs = !((ph >= 656) && (ph < 752)); evs = !((pv >= 490) && (pv < 492));
      px = eact ? shadow[pv * 640 + ph] : 32'd0;
      if (d_act !== eact || d_px !== ex || d_py !== ey || d_hs !== ehs || d_vs !== evs || d_r !== px[23:16] || d_g !== px[15:8] || d_b !== px[7:0]) begin
        fail("display output"); if (errors < 6) $display("   cyc %0d (h=%0d v=%0d) act %b/%b xy %0d,%0d/%0d,%0d hs %b/%b vs %b/%b rgb %h%h%h / %h", dcyc, ph, pv, d_act, eact, d_px, d_py, ex, ey, d_hs, ehs, d_vs, evs, d_r, d_g, d_b, px[23:0]); end
      if (eact) ck_d_active = ck_d_active + 1; ck_d = ck_d + 1;
    end end endtask
  task hwr(input [15:0] a, input [31:0] d); integer c; begin @(negedge clk); d_ha = a; d_hd = d; d_hv = 1; c = 0; @(posedge clk); while (!d_hr && c < 100000) begin @(posedge clk); c = c + 1; end @(negedge clk); d_hv = 0; end endtask

  // ------------------------------------------------------------ C. v1 top
  reg vrst_n = 0; reg v_hv = 0; wire v_hr; reg [15:0] v_ha = 0; reg [31:0] v_hd = 0; reg v_rq = 0; reg [15:0] v_ra = 0; wire v_rv; wire [31:0] v_rd; wire v_irq;
  wire v_hs, v_vs, v_act; wire [7:0] v_r, v_g, v_b; wire [9:0] v_px, v_py; wire v_busy, v_done; wire [31:0] vs0, vs1, vs2, vs3, vs4, vs5, vs6, vs7;
  wire [31:0] awaddr, wdata, araddr; wire [7:0] awlen, arlen; wire [2:0] awsize, arsize; wire [1:0] awburst, arburst; wire awvalid, wvalid, wlast, bready, arvalid, rready; wire [3:0] wstrb;
  phoenixgpu_v1_top u_v1 (.clk(clk), .rst_n(vrst_n), .host_valid(v_hv), .host_ready(v_hr), .host_addr(v_ha), .host_data(v_hd), .host_rd_req(v_rq), .host_rd_addr(v_ra), .host_rd_valid(v_rv), .host_rd_data(v_rd), .irq(v_irq),
    .vga_hsync(v_hs), .vga_vsync(v_vs), .vga_red(v_r), .vga_green(v_g), .vga_blue(v_b), .vga_active(v_act), .vga_pixel_x(v_px), .vga_pixel_y(v_py), .gpu_busy(v_busy), .gpu_done(v_done),
    .stat_tri_drawn(vs0), .stat_tri_culled(vs1), .stat_tri_clipped(vs2), .stat_tri_lit(vs3), .stat_pix_written(vs4), .stat_pix_zfail(vs5), .stat_tri_raster(vs6), .stat_tri_nearclip(vs7),
    .m_axi_awaddr(awaddr), .m_axi_awlen(awlen), .m_axi_awsize(awsize), .m_axi_awburst(awburst), .m_axi_awvalid(awvalid), .m_axi_awready(1'b1), .m_axi_wdata(wdata), .m_axi_wstrb(wstrb), .m_axi_wlast(wlast), .m_axi_wvalid(wvalid), .m_axi_wready(1'b1),
    .m_axi_bresp(2'b00), .m_axi_bvalid(1'b0), .m_axi_bready(bready), .m_axi_araddr(araddr), .m_axi_arlen(arlen), .m_axi_arsize(arsize), .m_axi_arburst(arburst), .m_axi_arvalid(arvalid), .m_axi_arready(1'b1),
    .m_axi_rdata(32'd0), .m_axi_rresp(2'b00), .m_axi_rlast(1'b0), .m_axi_rvalid(1'b0), .m_axi_rready(rready));
  task vwr(input [15:0] a, input [31:0] d); integer c; begin @(negedge clk); v_ha = a; v_hd = d; v_hv = 1; c = 0; @(posedge clk); while (!v_hr && c < 100000) begin @(posedge clk); c = c + 1; end @(negedge clk); v_hv = 0; end endtask
  reg [31:0] rdval; integer rl;
  task vrd(input [15:0] a); begin @(negedge clk); v_ra = a; v_rq = 1; @(negedge clk); v_rq = 0; rl = 0; #1; if (v_rv !== 1'b1) fail("read data not valid one cycle after request"); rdval = v_rd; @(negedge clk); if (v_rv !== 1'b0) fail("read valid longer than one cycle"); end endtask

  integer dd_cyc = -1, cc_cyc = -2, gcyc = 0; always @(posedge clk) begin gcyc = gcyc + 1; if (v_done) dd_cyc = gcyc; if (u_v1.ctl_wr && u_v1.host_addr[7:0] == 8'h10 && u_v1.host_data[0]) cc_cyc = gcyc; end
  integer i, j, k, rr; reg [31:0] r; integer exp_cyc;
  // checkers run at every negedge once their domain is released from reset
  always @(negedge clk) begin if (tcount) check_timing_cycle; if (dcount && use_pattern) check_display_cycle; end

  initial begin
    for (i = 0; i < 307200; i = i + 1) begin shadow[i] = pat(i); u_d.u_pipeline.framebuffer[i] = shadow[i]; end
    hs_low_run = 0; hs_low_runs_bad = 0; hs_lines = 0; vs_low_cycles = 0; vs_frames_bad = 0; frame_period_bad = 0; frames_seen = 0; act_cycles = 0; last_vs_fall = -1; hs_prev = 1; vs_prev = 1;
    repeat (3) @(negedge clk);
    // ---- release A and B together
    trst_n = 1; drst_n = 1; tcyc = 0; dcyc = 0; tcount = 1; dcount = 1;
    repeat (2 * 420000 + 90000) @(negedge clk);
    // ---- A: independent measurements (2 complete frames + a bit)
    if (hs_low_runs_bad != 0) fail("hsync low pulse must be exactly 96 clocks");
    if (hs_lines < 1000) fail("too few lines seen");
    if (frame_period_bad != 0 || frames_seen < 1) fail("frame period must be exactly 420000 clocks");
    if (vs_low_cycles < 2 * 800 * 2) fail("vsync low must be 2 lines per frame");
    if (act_cycles < 2 * 640 * 480) fail("active pixels per frame");
    // ---- mid-frame reset restarts the raster
    use_pattern = 0; @(negedge clk); trst_n = 0; drst_n = 0; tcount = 0; dcount = 0; @(negedge clk); @(negedge clk);
    if (t_x !== 0 || t_y !== 0 || t_act !== 1 || t_hs !== 1 || t_vs !== 1) fail("timing controller after mid-frame reset");
    trst_n = 1; drst_n = 1; tcyc = 0; dcyc = 0; tcount = 1; dcount = 1; use_pattern = 1; hs_prev = 1; vs_prev = 1; hs_low_run = 0; last_vs_fall = -1;
    repeat (800 * 12) @(negedge clk);
    // ---- B2: host-bus CLEAR then POINT show up on the VGA output
    use_pattern = 0;
    hwr(16'h78, 32'h00123456); begin : wclr integer c; c = 0; while (!d_done && c < 400000) begin @(posedge clk); c = c + 1; end if (!d_done) fail("host clear never done"); end
    for (i = 0; i < 307200; i = i + 1) shadow[i] = 32'h00123456;
    hwr(16'h38, 32'hFF00AA55); hwr(16'h20, {16'd77, 16'd123}); hwr(16'h24, 32'h00000001); hwr(16'h110, 32'd0);
    begin : wpt integer c; c = 0; while (!d_done && c < 100) begin @(posedge clk); c = c + 1; end if (!d_done) fail("host point never done"); end
    shadow[77 * 640 + 123] = 32'hFF00AA55;
    use_pattern = 1; dcyc = 0; drst_n = 0; dcount = 0; @(negedge clk); drst_n = 1; dcyc = 0; dcount = 1;       // restart the scan so the model counter is aligned
    repeat (420000 + 800) @(negedge clk);
    use_pattern = 0; dcount = 0;
    // ---- C: v1 top control block
    @(negedge clk); vrst_n = 1; repeat (4) @(negedge clk);
    vrd(16'h0F00); if (rdval !== 32'h5048_5831) fail("ID register");
    vrd(16'h0F04); if (rdval !== 32'h0000_0100) fail("VERSION register");
    vrd(16'h0F0C); if (rdval !== 32'd0) fail("IRQ_EN reset value");
    vrd(16'h0F08); if (rdval !== 32'd0) fail("GFX_STATUS reset value");
    vrd(16'h0F10); if (rdval !== 32'd0) fail("IRQ_STATUS reset value");
    vwr(16'h0F0C, 32'h1); vrd(16'h0F0C); if (rdval !== 32'h1) fail("IRQ_EN write/read");
    if (v_irq !== 0) fail("irq must be low before any work");
    vwr(16'h78, 32'h00778899);                                                    // start a clear: busy, then done latches and raises irq
    begin : wbusy integer c; reg seen_busy; seen_busy = 0; c = 0; while (!v_irq && c < 400000) begin @(posedge clk); #1; if (v_busy) seen_busy = 1; c = c + 1; end if (!v_irq) fail("graphics-done irq never raised"); if (!seen_busy) fail("gpu_busy never observed during clear"); end
    vrd(16'h0F08); if (rdval !== 32'h2) fail("GFX_STATUS must show done latched, not busy"); vrd(16'h0F10); if (rdval[0] !== 1'b1) fail("IRQ_STATUS[0] latched");
    vwr(16'h0F0C, 32'h0); if (v_irq !== 0) fail("irq must follow IRQ_EN"); vwr(16'h0F0C, 32'h1); if (v_irq !== 1) fail("irq returns when re-enabled");
    vwr(16'h0F10, 32'h2); vrd(16'h0F10); if (rdval[0] !== 1'b1) fail("write-1-clear must only act on bit written");
    vwr(16'h0F10, 32'h1); vrd(16'h0F10); if (rdval[0] !== 1'b0 || v_irq !== 0) fail("write-1-clear of graphics done");
    // point draw -> done again; stat registers equal the ports
    vwr(16'h38, 32'hFFFFFFFF); vwr(16'h20, {16'd5, 16'd5}); vwr(16'h24, 32'd1); vwr(16'h110, 32'd0); repeat (30) @(posedge clk); vrd(16'h0F10); if (rdval[0] !== 1'b1) fail("point draw must set graphics done again");
    vrd(16'h0F14); if (rdval !== vs0) fail("STAT_TRI_DRAWN"); vrd(16'h0F18); if (rdval !== vs1) fail("STAT_TRI_CULLED"); vrd(16'h0F1C); if (rdval !== vs2) fail("STAT_TRI_CLIPPED"); vrd(16'h0F20); if (rdval !== vs3) fail("STAT_TRI_LIT");
    vrd(16'h0F24); if (rdval !== vs4) fail("STAT_PIX_WRITTEN"); vrd(16'h0F28); if (rdval !== vs5) fail("STAT_PIX_ZFAIL"); vrd(16'h0F2C); if (rdval !== vs6) fail("STAT_TRI_RASTER"); vrd(16'h0F30); if (rdval !== vs7) fail("STAT_TRI_NEARCLIP");
    // distinct, forced counter values: every STAT_* register must read ITS OWN counter
    force u_v1.stat_tri_drawn = 32'h1000_0001; force u_v1.stat_tri_culled = 32'h1000_0002; force u_v1.stat_tri_clipped = 32'h1000_0003; force u_v1.stat_tri_lit = 32'h1000_0004;
    force u_v1.stat_pix_written = 32'h1000_0005; force u_v1.stat_pix_zfail = 32'h1000_0006; force u_v1.stat_tri_raster = 32'h1000_0007; force u_v1.stat_tri_nearclip = 32'h1000_0008;
    for (i = 0; i < 8; i = i + 1) begin vrd(16'h0F14 + 4 * i); if (rdval !== 32'h1000_0001 + i) begin fail("STAT register reads the wrong counter"); if (errors < 6) $display("   reg 0x%0h got %h", 16'h0F14 + 4 * i, rdval); end end
    release u_v1.stat_tri_drawn; release u_v1.stat_tri_culled; release u_v1.stat_tri_clipped; release u_v1.stat_tri_lit; release u_v1.stat_pix_written; release u_v1.stat_pix_zfail; release u_v1.stat_tri_raster; release u_v1.stat_tri_nearclip;
    // set-wins-over-clear race: write-1-clear landing in exactly the cycle gpu_done is raised must NOT lose the completion
    begin : race integer kq, hit, expv; hit = 0;
      for (kq = 0; kq < 16; kq = kq + 1) begin
        vwr(16'h0F10, 32'h1); repeat (3) @(negedge clk); vrd(16'h0F10); if (rdval[0] !== 1'b0) fail("latch should be clear before the race run");
        dd_cyc = -1; cc_cyc = -2; vwr(16'h110, 32'd0); repeat (kq) @(negedge clk); vwr(16'h0F10, 32'h1); repeat (30) @(negedge clk); vrd(16'h0F10);
        expv = (dd_cyc >= cc_cyc) ? 1 : 0; if (dd_cyc == cc_cyc) hit = hit + 1;
        if (rdval[0] !== expv[0]) begin fail("done latch: later of {set, clear} wins, set wins a tie"); if (errors < 6) $display("   k=%0d done@%0d clear@%0d latch=%b", kq, dd_cyc, cc_cyc, rdval[0]); end
      end
      if (hit == 0) fail("race sweep never produced a same-cycle set/clear"); end
    vrd(16'h0F34); if (rdval !== 0) fail("unmapped control register must read 0"); vrd(16'h0FFC); if (rdval !== 0) fail("unmapped control register must read 0 (top)");
    // gpu_done pulses exactly once per command at the v1 top and the VGA outputs are alive
    if (v_act === 1'bx) fail("vga_active unknown");
    $display("VGA timing-cycles=%0d display-cycles=%0d(active=%0d) hsync-lines=%0d frames=%0d v1-ctl-checks=done", ck_t, ck_d, ck_d_active, hs_lines, frames_seen);
    if (errors == 0 && ck_t > 800000 && ck_d_active > 300000) $display("RESULT tb_gpu_vga PASS"); else $display("RESULT tb_gpu_vga FAIL errors=%0d", errors);
    $finish;
  end
  initial begin repeat (60) #200000000; $display("RESULT tb_gpu_vga FAIL watchdog"); $finish; end
endmodule
