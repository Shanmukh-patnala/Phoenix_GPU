// Stage 03 - GPU AXI4 master (ai_dma_axi) stand-alone, wired to the REAL ai_scratchpad (write FIFO, wr_stall, registered reads).
//  Randomised AXI slave with independent protocol checking:
//    * burst splitting: every burst <= 16 beats, never crosses a 4 KB boundary, bursts are exactly the greedy min(remaining,16,page) partition (own model),
//      AxSIZE = 2, AxBURST = INCR, WSTRB = F, WLAST exactly on the last beat, beats == AxLEN+1,
//    * VALID/payload stability until READY on AR / AW / W / R-side handshakes, W only after AW,
//    * data integrity: loads land in the scratchpad at the right words (wrap at 2048), stores reach the slave memory exactly, nothing else is touched,
//    * error handling: SLVERR on a read beat -> that beat and the rest of the burst are not written, the burst is drained to RLAST, no further AR, err pulse (no done);
//      SLVERR on B -> err pulse (no done), no further AW,
//    * done / err are single-cycle pulses, exactly one of them per operation, busy low afterwards, back-to-back operations.
//  Preconditions (guarded by phoenix_ai_engine with ERR_PARAM, so not exercised here): nwords >= 1, word-aligned external address.
`timescale 1ns/1ps
module tb_gpu_axi_dma;
  reg clk = 0, rst_n = 0; always #5 clk = ~clk;
  reg [31:0] rs = 32'h444d4131; function [31:0] rnd(input integer d); begin rs = rs ^ (rs << 13); rs = rs ^ (rs >> 17); rs = rs ^ (rs << 5); rnd = rs; end endfunction
  integer errors = 0; task fail(input [255:0] why); begin errors = errors + 1; if (errors < 30) $display("FAIL @%0t: %0s", $time, why); if ($test$plusargs("failfast")) begin $display("RESULT tb_gpu_axi_dma FAIL (failfast)"); $finish; end end endtask

  // ---------------- DUT + scratchpad
  reg start = 0, dir = 0; reg [31:0] ext = 0; reg [10:0] spa = 0; reg [15:0] nw = 0; wire busy, done, err;
  wire sp_we; wire [10:0] sp_wa; wire [31:0] sp_wd; wire [10:0] sp_ra; wire [31:0] sp_rd; wire stall, wpend;
  wire [31:0] awaddr, wdata, araddr; wire [7:0] awlen, arlen; wire [2:0] awsize, arsize; wire [1:0] awburst, arburst; wire awvalid, wvalid, wlast, bready, arvalid, rready; wire [3:0] wstrb;
  reg awready = 0, wready = 0, arready = 0, bvalid = 0, rvalid = 0, rlast = 0; reg [1:0] bresp = 0, rresp = 0; reg [31:0] rdata = 0;
  ai_dma_axi dut (.clk(clk), .rst_n(rst_n), .wr_stall(stall), .start(start), .dir(dir), .ext_addr(ext), .sp_addr(spa), .nwords(nw), .busy(busy), .done(done), .err(err),
    .sp_we(sp_we), .sp_waddr(sp_wa), .sp_wdata(sp_wd), .sp_raddr(sp_ra), .sp_rdata(sp_rd),
    .m_axi_awaddr(awaddr), .m_axi_awlen(awlen), .m_axi_awsize(awsize), .m_axi_awburst(awburst), .m_axi_awvalid(awvalid), .m_axi_awready(awready),
    .m_axi_wdata(wdata), .m_axi_wstrb(wstrb), .m_axi_wlast(wlast), .m_axi_wvalid(wvalid), .m_axi_wready(wready), .m_axi_bresp(bresp), .m_axi_bvalid(bvalid), .m_axi_bready(bready),
    .m_axi_araddr(araddr), .m_axi_arlen(arlen), .m_axi_arsize(arsize), .m_axi_arburst(arburst), .m_axi_arvalid(arvalid), .m_axi_arready(arready),
    .m_axi_rdata(rdata), .m_axi_rresp(rresp), .m_axi_rlast(rlast), .m_axi_rvalid(rvalid), .m_axi_rready(rready));
  reg hog_we = 0; reg [10:0] hog_a = 0; integer hog_mode = 0, n_stall_cyc = 0, hog_cyc = 0;      // hog: occupies scratchpad banks (zero byte strobes, so no data changes) to back up the DMA write FIFO and force wr_stall
  always @(negedge clk) begin if (hog_mode != 0) begin hog_cyc = hog_cyc + 1; hog_we = (hog_mode == 1) ? ((hog_cyc % 40) < 24) : (rnd(0) % 4 != 0); hog_a = (hog_mode == 1 && sp.fcnt != 0) ? sp.fa[sp.fr] : rnd(0); end else hog_we = 1'b0; if (stall) n_stall_cyc = n_stall_cyc + 1; end
  reg h_we = 0; reg [10:0] h_wa = 0; reg [31:0] h_wd = 0; reg [10:0] h_ra = 0; wire [31:0] h_rd; wire [31:0] bconf;
  ai_scratchpad #(.AW(11), .NW(4), .NV(4), .NB(8), .LB(3)) sp (.clk(clk), .rst_n(rst_n), .we(h_we), .waddr(h_wa), .wdata(h_wd), .we_d(sp_we), .waddr_d(sp_wa), .wdata_d(sp_wd),
    .raddr0(h_ra), .rdata0(h_rd), .raddr1(11'd0), .rdata1(), .raddr2(11'd0), .rdata2(), .raddr3(11'd0), .rdata3(), .raddr4(sp_ra), .rdata4(sp_rd), .raddr_w({4{11'd0}}), .rdata_w(),
    .we_v(1'b0), .waddr_v(11'd0), .wdata_v(128'd0), .wmask_v(4'd0), .we_t(hog_we), .waddr_t(hog_a), .wdata_t(32'd0), .wstrb_t(4'd0), .dma_stall(stall), .dma_wpend(wpend), .bconf_cnt(bconf));

  // ---------------- slave memory (1 MiB window) and knobs
  localparam integer MW = 262144; reg [31:0] smem [0:MW-1]; reg [31:0] rmem [0:MW-1];
  integer bp_mode = 0;                  // 0 = no back-pressure, 1 = light, 2 = heavy
  integer inj_r = -1, inj_b = -1;       // inject SLVERR on global R beat index / on B of burst index (per operation); -1 = none
  integer i;
  function [31:0] pat(input integer a); reg [31:0] h; begin h = a * 32'h9E3779B1 + 32'h1234567; h = h ^ (h >> 15); h = h * 32'h85EBCA6B; pat = h ^ (h >> 13); end endfunction
  function integer rbit(input integer pct); begin rbit = (rnd(0) % 100) < pct; end endfunction
  function integer pct_ready; input integer d; begin pct_ready = (bp_mode == 0) ? 100 : (bp_mode == 1) ? 70 : 25; end endfunction

  // ---------------- AXI slave: AR/R
  reg [31:0] arq_a [$]; reg [7:0] arq_l [$]; reg r_busy = 0; reg [31:0] r_a; reg [7:0] r_l; integer r_beat = 0, r_global = 0;
  integer n_ar = 0, n_aw = 0, n_bursts_checked = 0; reg [31:0] ar_log_a [$]; reg [7:0] ar_log_l [$]; reg [31:0] aw_log_a [$]; reg [7:0] aw_log_l [$];
  reg arv_q = 0, awv_q = 0, wv_q = 0; reg [31:0] araddr_q, awaddr_q, wdata_q; reg [7:0] arlen_q, awlen_q; reg wlast_q;
  reg [31:0] wr_log [$];    // word addresses written by the DUT through the slave
  integer wbeat = 0; reg [31:0] wcur_a; reg [7:0] wcur_l; reg wq_have = 0; reg [31:0] awq_a [$]; reg [7:0] awq_l [$]; integer wglobal_burst = 0, b_pending = 0, b_burst_idx = 0;
  integer r_after_err_ar = 0; reg saw_r_err = 0;
  task chk_burst(input [31:0] a, input [7:0] l, input [2:0] sz, input [1:0] bu); integer words, off; begin
    words = l + 1; off = a[11:0];
    if (words > 16) fail("burst longer than 16 beats"); if (off + 4 * words > 4096) fail("burst crosses a 4 KB boundary"); if (sz !== 3'd2) fail("AxSIZE must be 2"); if (bu !== 2'b01) fail("AxBURST must be INCR"); if (a[1:0] != 0) fail("unaligned burst address");
    n_bursts_checked = n_bursts_checked + 1; end endtask
  always @(posedge clk) begin
    if (!rst_n) begin arready <= 0; rvalid <= 0; rlast <= 0; r_busy <= 0; arv_q <= 0; end
    else begin
      // ---- stability: ARVALID must hold with stable payload until ARREADY
      if (arv_q && !arready && (!arvalid || araddr !== araddr_q || arlen !== arlen_q)) fail("ARVALID/payload dropped before ARREADY");
      arv_q <= arvalid && !arready; araddr_q <= araddr; arlen_q <= arlen;
      arready <= rbit(pct_ready(0));
      if (arvalid && arready) begin chk_burst(araddr, arlen, arsize, arburst); arq_a.push_back(araddr); arq_l.push_back(arlen); ar_log_a.push_back(araddr); ar_log_l.push_back(arlen); n_ar = n_ar + 1; if (saw_r_err) r_after_err_ar = r_after_err_ar + 1; end
      // ---- R channel
      if (rvalid && rready) begin
        if (rlast) begin r_busy <= 0; rvalid <= 0; rlast <= 0; end
        else begin r_beat <= r_beat + 1; rvalid <= 0; end
        r_global = r_global + 1;
        if (rresp[1]) saw_r_err = 1;
      end
      if (!r_busy && arq_a.size() > 0 && !(rvalid && rready && rlast)) begin r_a <= arq_a.pop_front(); r_l <= arq_l.pop_front(); r_beat <= 0; r_busy <= 1; rvalid <= 0; end
      else if (r_busy && !rvalid && rbit(pct_ready(0))) begin
        rvalid <= 1; rdata <= smem[(r_a >> 2) + r_beat]; rlast <= (r_beat == r_l); rresp <= ((r_global == inj_r) ? 2'b10 : 2'b00);
      end
      if (rvalid && !rready) begin end   // payload held: nothing assigned this cycle for rvalid/rdata
    end
  end
  // ---------------- AXI slave: AW/W/B
  always @(posedge clk) begin
    if (!rst_n) begin awready <= 0; wready <= 0; bvalid <= 0; awv_q <= 0; wv_q <= 0; wbeat = 0; wq_have = 0; b_pending = 0; end
    else begin
      if (awv_q && !awready && (!awvalid || awaddr !== awaddr_q || awlen !== awlen_q)) fail("AWVALID/payload dropped before AWREADY");
      awv_q <= awvalid && !awready; awaddr_q <= awaddr; awlen_q <= awlen;
      if (wv_q && !wready && (!wvalid || wdata !== wdata_q || wlast !== wlast_q)) fail("WVALID/payload dropped before WREADY");
      wv_q <= wvalid && !wready; wdata_q <= wdata; wlast_q <= wlast;
      awready <= rbit(pct_ready(0)); wready <= rbit(pct_ready(0));
      if (awvalid && awready) begin chk_burst(awaddr, awlen, awsize, awburst); awq_a.push_back(awaddr); awq_l.push_back(awlen); aw_log_a.push_back(awaddr); aw_log_l.push_back(awlen); n_aw = n_aw + 1; end
      if (wvalid && wready) begin
        if (!wq_have) begin if (awq_a.size() == 0) fail("W beat before AW"); else begin wcur_a = awq_a.pop_front(); wcur_l = awq_l.pop_front(); wq_have = 1; wbeat = 0; end end
        if (wq_have) begin
          if (wstrb !== 4'hF) fail("WSTRB must be F");
          if (wlast !== (wbeat == wcur_l)) fail("WLAST must mark exactly the last beat");
          smem[(wcur_a >> 2) + wbeat] = wdata; wr_log.push_back((wcur_a >> 2) + wbeat);
          if (wbeat == wcur_l) begin wq_have = 0; b_pending = b_pending + 1; end else wbeat = wbeat + 1;
        end
      end
      if (bvalid && bready) begin bvalid <= 0; b_pending = b_pending - 1; end
      else if (!bvalid && b_pending > 0 && !(wvalid && wready && wlast && 0)) begin if (rbit(pct_ready(0))) begin bvalid <= 1; bresp <= (wglobal_burst == inj_b) ? 2'b10 : 2'b00; wglobal_burst = wglobal_burst + 1; end end
    end
  end
  // B must not be raised for a burst whose last W has not been accepted (b_pending only increments after the last accepted beat) - structural.

  // ---------------- model + driver
  reg [31:0] spm [0:2047]; integer ops = 0, ld_ops = 0, st_ops = 0, err_ops = 0, words_moved = 0, bursts_total = 0, cross4k = 0;
  integer dn_cnt = 0, er_cnt = 0; reg dq = 0, eq = 0;
  always @(posedge clk) begin dq <= done; eq <= err; if (done) begin dn_cnt = dn_cnt + 1; if (dq) fail("done longer than one cycle"); if (busy) fail("busy high while done"); end if (err) begin er_cnt = er_cnt + 1; if (eq) fail("err longer than one cycle"); end end
  task spw(input integer a, input [31:0] d); begin @(negedge clk); h_wa = a; h_wd = d; h_we = 1; @(negedge clk); h_we = 0; spm[a] = d; end endtask
  task spr(input integer a, output [31:0] d); begin @(negedge clk); h_ra = a; @(negedge clk); @(negedge clk); d = h_rd; end endtask

  // golden burst partition (own model): greedy min(remaining, 16, words to the 4 KB page end)
  integer part_n; integer part_sz [0:1023];
  task partition(input [31:0] a, input integer n); integer rem, off, cap; reg [31:0] cur; begin
    rem = n; cur = a; part_n = 0;
    while (rem > 0) begin off = cur[11:0]; cap = (4096 - off) / 4; if (cap > 16) cap = 16; if (cap > rem) cap = rem; part_sz[part_n] = cap; part_n = part_n + 1; rem = rem - cap; cur = cur + 4 * cap; end
  end endtask

  integer tmo, k, nlog0, e_beat, wlog0, nbursts_seen, words_ok, idx, tw, b;
  reg [31:0] gv;
  task run_op(input d, input [31:0] a, input [10:0] s, input integer n, input integer errmode);
    integer exp_err, exp_bursts, first_err_word, burst_of_err, w, bb, acc, j, cnt, extra; reg [31:0] expv; begin
    dir = d; ext = a; spa = s; nw = n; inj_r = -1; inj_b = -1; exp_err = 0; first_err_word = n; burst_of_err = -1;
    partition(a, n); exp_bursts = part_n;
    nlog0 = ar_log_a.size(); wlog0 = aw_log_a.size(); r_global = 0; wglobal_burst = 0; saw_r_err = 0; r_after_err_ar = 0; wr_log = {};
    if (errmode == 1 && !d) begin   // SLVERR on a random read beat
      e_beat = rnd(0) % n; inj_r = e_beat; exp_err = 1; first_err_word = e_beat; acc = 0; for (j = 0; j < part_n; j = j + 1) begin if (e_beat < acc + part_sz[j]) begin burst_of_err = j; j = part_n; end else acc = acc + part_sz[j]; end
    end
    if (errmode == 1 && d) begin burst_of_err = rnd(0) % part_n; inj_b = burst_of_err; exp_err = 1; end
    // snapshot for expectations
    @(negedge clk); start = 1; @(negedge clk); start = 0;
    tmo = 0; dn_cnt = 0; er_cnt = 0; while (dn_cnt + er_cnt == 0 && tmo < 200000) begin @(posedge clk); tmo = tmo + 1; end
    if (dn_cnt + er_cnt == 0) fail("operation never finished");
    repeat (30) @(posedge clk); #1;
    if (dn_cnt + er_cnt != 1) fail("exactly one of done/err per operation"); if (busy) fail("busy after completion");
    if (exp_err && er_cnt != 1) fail("expected err pulse"); if (!exp_err && (er_cnt != 0 || dn_cnt != 1)) fail("unexpected err / missing done");
    // ---- burst structure
    nbursts_seen = d ? (aw_log_a.size() - wlog0) : (ar_log_a.size() - nlog0);
    if (!exp_err) begin
      if (nbursts_seen != exp_bursts) begin fail("number of bursts"); if (errors < 8) $display("   dir=%0d addr=%h n=%0d got %0d bursts, expected %0d", d, a, n, nbursts_seen, exp_bursts); end
      else for (j = 0; j < exp_bursts; j = j + 1) if ((d ? aw_log_l[wlog0 + j] : ar_log_l[nlog0 + j]) + 1 != part_sz[j]) begin fail("burst size differs from the golden partition"); if (errors < 8) $display("   burst %0d len %0d expected %0d", j, (d ? aw_log_l[wlog0 + j] : ar_log_l[nlog0 + j]) + 1, part_sz[j]); end
    end else begin
      if (nbursts_seen != burst_of_err + 1) begin fail("must stop issuing bursts after the error"); if (errors < 8) $display("   issued %0d, error in burst %0d", nbursts_seen, burst_of_err); end
    end
    if (r_after_err_ar != 0) fail("AR issued after an error");
    // ---- data
    if (!d) begin
      for (j = 0; j < n; j = j + 1) begin idx = (s + j) % 2048; if (j < first_err_word) begin expv = smem[(a >> 2) + j]; spm[idx] = expv; end end
      // words from the error beat on keep their old contents (spm untouched)
      for (j = 0; j < n; j = j + 1) begin idx = (s + j) % 2048; spr(idx, gv); if (gv !== spm[idx]) begin fail("loaded data in scratchpad"); if (errors < 8) $display("   word %0d (sp %0d) got %h exp %h", j, idx, gv, spm[idx]); j = n; end end
      ld_ops = ld_ops + 1;
    end else begin
      // slave memory must equal the scratchpad words for every word written, and only words inside the transferred range may be written
      cnt = 0;
      for (j = 0; j < wr_log.size(); j = j + 1) begin
        w = wr_log[j] - (a >> 2);
        if (w < 0 || w >= n) begin fail("store wrote outside the requested range"); j = wr_log.size(); end
        else begin idx = (s + w) % 2048; if (smem[wr_log[j]] !== spm[idx]) begin fail("stored data"); if (errors < 8) begin hog_mode = 0; repeat (20) @(negedge clk); spr(idx, gv); $display("   word %0d (sp %0d) got %h exp %h; scratchpad now holds %h; op dir=%0d ext=%h sp=%0d n=%0d hog=%0d bp=%0d", w, idx, smem[wr_log[j]], spm[idx], gv, d, a, s, n, hog_mode, bp_mode); end j = wr_log.size(); end end
        cnt = cnt + 1;
      end
      if (!exp_err && cnt != n) fail("store word count");
      if (exp_err) begin acc = 0; for (j = 0; j <= burst_of_err; j = j + 1) acc = acc + part_sz[j]; if (cnt != acc) begin fail("store words written before the error burst"); if (errors < 8) $display("   wrote %0d expected %0d", cnt, acc); end end
      st_ops = st_ops + 1;
    end
    if (exp_err) err_ops = err_ops + 1; ops = ops + 1; words_moved = words_moved + n; bursts_total = bursts_total + exp_bursts;
    inj_r = -1; inj_b = -1; end endtask

  task fill_sp; integer j, hm; begin hm = hog_mode; hog_mode = 0; @(negedge clk); @(negedge clk); for (j = 0; j < 2048; j = j + 1) begin spm[j] = rnd(0); end for (j = 0; j < 2048; j = j + 1) begin @(negedge clk); h_wa = j; h_wd = spm[j]; h_we = 1; end @(negedge clk); h_we = 0; hog_mode = hm; end endtask

  integer t, nn, kind, base; reg [31:0] aa; reg [10:0] ss;
  initial begin
    for (i = 0; i < MW; i = i + 1) smem[i] = pat(i);
    for (i = 0; i < 2048; i = i + 1) spm[i] = 0;
    repeat (4) @(negedge clk); rst_n = 1; repeat (3) @(negedge clk);
    fill_sp;
    for (t = 0; t < 700; t = t + 1) begin
      bp_mode = (t < 30) ? 0 : (t % 5 == 0) ? 0 : (t % 5 <= 2) ? 1 : 2; hog_mode = (t < 30) ? 0 : (t % 3 == 0) ? 1 : (t % 3 == 1) ? 2 : 0;
      kind = rnd(0) % 8;
      case (kind)
        0: nn = 1; 1: nn = 16; 2: nn = 17; 3: nn = 1 + rnd(0) % 40; 4: nn = 1 + rnd(0) % 8; 5: nn = 33 + rnd(0) % 100; 6: nn = 1 + rnd(0) % 400; default: nn = 15 + rnd(0) % 3;
      endcase
      if (t % 50 == 49) nn = 1500 + rnd(0) % 500;                                                       // large transfers, wraps the 2048-word scratchpad
      base = 4096 * (1 + rnd(0) % 200);
      case (rnd(0) % 4)
        0: aa = base + 4 * (rnd(0) % 1024);                                                              // anywhere in a page
        1: aa = base - 4 * (1 + rnd(0) % 20);                                                            // straddles a 4 KB boundary
        2: aa = base;                                                                                    // page aligned
        default: aa = 4 * (rnd(0) % (MW - 2200));
      endcase
      if (aa + 4 * nn >= MW * 4) aa = 4 * (rnd(0) % 1000);
      ss = rnd(0) % 2048; if (t % 3 == 0) ss = 0; if (t % 7 == 0) ss = 2048 - 1 - rnd(0) % 10;           // includes wrap-around of the scratchpad address
      if (aa[11:0] + 4 * nn > 4096) cross4k = cross4k + 1;
      run_op(rnd(0) % 2, aa, ss, nn, (t % 9 == 5 && t > 120) ? 1 : 0);
      if (t % 100 == 99) fill_sp;
    end
    // back-to-back operations with no idle gap
    bp_mode = 1; hog_mode = 0;
    for (t = 0; t < 40; t = t + 1) run_op(t % 2, 4096 * (300 + t) + 4 * (t % 5), (t * 13) % 2048, 1 + rnd(0) % 30, 0);
    // reset in the middle of a transfer returns the master to idle with all VALIDs low
    nw = 200; ext = 4096 * 500; dir = 0; @(negedge clk); start = 1; @(negedge clk); start = 0; repeat (15) @(posedge clk); #1; if (!busy) fail("expected busy before reset");
    @(negedge clk); rst_n = 0; @(negedge clk); @(negedge clk); #1; if (busy !== 0 || arvalid !== 0 || awvalid !== 0 || wvalid !== 0 || bready !== 0 || rready !== 0) fail("state after mid-transfer reset");
    rst_n = 1; arq_a = {}; arq_l = {}; awq_a = {}; awq_l = {}; repeat (5) @(negedge clk);
    bp_mode = 0; run_op(0, 4096 * 700, 5, 40, 0);
    $display("AXI-DMA ops=%0d(load=%0d store=%0d with-error=%0d) words=%0d bursts=%0d checked-bursts=%0d crossing-4KB-transfers=%0d write-FIFO-stall-cycles=%0d", ops, ld_ops, st_ops, err_ops, words_moved, bursts_total, n_bursts_checked, cross4k, n_stall_cyc);
    if (errors == 0 && ops > 700 && err_ops > 30 && cross4k > 50 && ld_ops > 250 && st_ops > 250 && n_stall_cyc > 100) $display("RESULT tb_gpu_axi_dma PASS"); else $display("RESULT tb_gpu_axi_dma FAIL errors=%0d", errors);
    $finish;
  end
  initial begin repeat (80) #100000000; $display("RESULT tb_gpu_axi_dma FAIL watchdog"); $finish; end
endmodule
