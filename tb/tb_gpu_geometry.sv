// Stage 03 - GPU 3D geometry front-end, stand-alone: div_signed_seq, gpu_3d_transform and the whole gpu_command_processor_lit
// (model->view transform, trivial reject, normal + Lambert lighting, near-plane Sutherland-Hodgman clip, fan triangulation, perspective projection,
// off-screen / back-face rejection, statistics counters) against an independent SystemVerilog reference model of the documented algorithm.
// A mock rasteriser answers pipeline_start with pipeline_done; every emitted screen-space triangle (positions, depth, UV, colour) and every statistics counter is compared bit-exactly.
// The matrix / lighting helper arithmetic reuses the formulas already proven bit-exact against the RTL blocks in tb_gpu_blocks.
`timescale 1ns/1ps
module tb_gpu_geometry;
  reg clk = 0, rst_n = 0; always #5 clk = ~clk;
  reg [31:0] rs = 32'h50484f45; function [31:0] rnd(input integer d); begin rs = rs ^ (rs << 13); rs = rs ^ (rs >> 17); rs = rs ^ (rs << 5); rnd = rs; end endfunction
  integer errors = 0; task fail(input [255:0] why); begin errors = errors + 1; if (errors < 25) $display("FAIL @%0t: %0s", $time, why); end endtask
  // ============ A. sequential signed divider
  reg ds = 0; reg signed [31:0] dd = 0, dv = 1; wire dbusy, ddone; wire signed [31:0] dq;
  div_signed_seq #(.WIDTH(32)) u_div(.clk(clk), .rst_n(rst_n), .start(ds), .dividend(dd), .divisor(dv), .busy(dbusy), .done(ddone), .quotient(dq));
  integer n_div = 0, div_lat_min = 999, div_lat_max = 0;
  task do_div(input signed [31:0] a, input signed [31:0] b); integer c; reg signed [31:0] e; begin
    @(negedge clk); dd = a; dv = b; ds = 1; @(negedge clk); ds = 0; c = 0; while (!ddone && c < 200) begin @(negedge clk); c = c + 1; end
    if (!ddone) fail("divider never done"); else begin e = a / b; if (dq !== e) begin fail("divider quotient"); $display("   %0d / %0d got %0d exp %0d", a, b, dq, e); end
      if (c < div_lat_min) div_lat_min = c; if (c > div_lat_max) div_lat_max = c; end
    n_div = n_div + 1; end endtask
  // ============ B. perspective transform block
  reg tv = 0; reg signed [15:0] twx = 0, twy = 0, twz = 0, tfx = 256, tfy = 256, tcx = 320, tcy = 240, tnz = 64; wire signed [15:0] tsx, tsy; wire [15:0] tsz; wire tok, tov;
  gpu_3d_transform u_tr(.clk(clk), .rst_n(rst_n), .world_x(twx), .world_y(twy), .world_z(twz), .valid(tv), .focal_x(tfx), .focal_y(tfy), .center_x(tcx), .center_y(tcy), .near_z(tnz), .screen_x(tsx), .screen_y(tsy), .screen_z(tsz), .vertex_ok(tok), .output_valid(tov));
  function signed [15:0] sat16f(input signed [63:0] v); begin if (v > 30000) sat16f = 16'sd30000; else if (v < -30000) sat16f = -16'sd30000; else sat16f = v[15:0]; end endfunction
  function signed [15:0] proj(input signed [15:0] e, input signed [15:0] f, input signed [15:0] c, input signed [15:0] z);
    reg signed [63:0] num, bi; begin num = $signed(e) * $signed(f); bi = (num >= 0) ? (num + ($signed(z) >>> 1)) : -((-num) + ($signed(z) >>> 1)); proj = sat16f($signed(c) + (bi / $signed(z))); end endfunction
  integer n_tr = 0, n_tr_behind = 0;
  task do_tr(input signed [15:0] x, input signed [15:0] y, input signed [15:0] z); integer c; begin
    twx = x; twy = y; twz = z; @(negedge clk); tv = 1; @(negedge clk); tv = 0; c = 0; while (!tov && c < 200) begin @(posedge clk); #1; c = c + 1; end
    if (!tov) fail("transform never valid");
    else if (z < tnz) begin if (tok !== 1'b0 || tsx !== 0 || tsy !== 0 || tsz !== 0) fail("transform behind-near result"); n_tr_behind = n_tr_behind + 1; end
    else begin if (tok !== 1'b1 || tsx !== proj(x, tfx, tcx, z) || tsy !== proj(y, tfy, tcy, z) || tsz !== z[15:0]) begin fail("transform projection"); $display("   (%0d,%0d,%0d) got %0d,%0d,%0d exp %0d,%0d", x, y, z, tsx, tsy, tsz, proj(x, tfx, tcx, z), proj(y, tfy, tcy, z)); end end
    n_tr = n_tr + 1; end endtask
  // ============ C. command processor + mock rasteriser
  reg hv = 0; wire hr; reg [15:0] ha = 0; reg [31:0] hd = 0; wire pstart; wire [1:0] ptype; wire signed [15:0] px0, py0, px1, py1, px2, py2; wire [15:0] pz0, pz1, pz2; wire [7:0] pu0, pv0, pu1, pv1, pu2, pv2; wire [31:0] pcol;
  reg pbusy = 0, pdone = 0; wire twe; wire [7:0] twa; wire [31:0] twd; wire pcs; wire [31:0] pclr; wire zen, ten, fsen, fpwe; wire [4:0] fpwa; wire [31:0] fpwd; wire cbusy, cdone; wire [31:0] st_draw, st_cull, st_clip, st_lit, st_near; wire signed [7:0] dnx, dny, dnz; wire [7:0] dint;
  gpu_command_processor_lit u_cp(.clk(clk), .rst_n(rst_n), .host_valid(hv), .host_ready(hr), .host_addr(ha), .host_data(hd), .pipeline_start(pstart), .prim_type(ptype),
    .px0(px0), .py0(py0), .pz0(pz0), .pu0(pu0), .pv0(pv0), .px1(px1), .py1(py1), .pz1(pz1), .pu1(pu1), .pv1(pv1), .px2(px2), .py2(py2), .pz2(pz2), .pu2(pu2), .pv2(pv2), .pcolor(pcol),
    .pipeline_busy(pbusy), .pipeline_done(pdone), .tex_wr_en(twe), .tex_wr_addr(twa), .tex_wr_data(twd), .pipeline_clear_start(pcs), .clear_color(pclr), .z_enable(zen), .tex_enable(ten), .fshader_enable(fsen),
    .fs_prog_we(fpwe), .fs_prog_waddr(fpwa), .fs_prog_wdata(fpwd), .busy(cbusy), .done(cdone), .stat_tri_drawn(st_draw), .stat_tri_culled(st_cull), .stat_tri_clipped(st_clip), .stat_tri_lit(st_lit), .stat_tri_nearclip(st_near),
    .dbg_normal_x(dnx), .dbg_normal_y(dny), .dbg_normal_z(dnz), .dbg_intensity(dint));
  // mock rasteriser: done two clocks after start; log every emitted triangle
  reg [3:0] pd_sh = 0; always @(posedge clk) begin pdone <= pd_sh[1]; pd_sh <= {pd_sh[2:0], pstart}; end
  reg [155:0] got_q [$]; integer n_got = 0;                    // {px0,py0,pz0,pu0,pv0, ... , pcolor} flattened below
  reg [255:0] got_flat [$];
  always @(posedge clk) if (pstart && ptype == 2'd0) got_flat.push_back({pcol, pv2, pu2, pz2, py2[15:0], px2[15:0], pv1, pu1, pz1, py1[15:0], px1[15:0], pv0, pu0, pz0[15:0], py0[15:0], px0[15:0]} );
  // register shadow (what the TB programmed)
  reg signed [15:0] mm [0:11]; reg signed [15:0] vm [0:11]; reg signed [15:0] rvx [0:2], rvy [0:2], rvz [0:2]; reg [7:0] rvu [0:2], rvv [0:2]; reg [31:0] mat_col = 32'hFFFFFFFF; reg cull_en = 0, light_en = 1;
  reg signed [7:0] lgx = 0, lgy = 0, lgz = -127; reg [7:0] amb = 40; reg signed [15:0] fx = 256, fy = 256, cx = 320, cy = 240, nz = 64, fz = 32000;
  task hw(input [15:0] a, input [31:0] d); integer c; begin @(negedge clk); ha = a; hd = d; hv = 1; c = 0; @(posedge clk); while (!hr && c < 3000) begin @(posedge clk); c = c + 1; end @(negedge clk); hv = 0; end endtask
  function signed [15:0] mrow(input signed [15:0] a, b, c, t, input signed [15:0] px, py, pz);
    reg signed [63:0] acc; begin acc = $signed(a) * $signed(px) + $signed(b) * $signed(py) + $signed(c) * $signed(pz) + 64'sd128; acc = (acc >>> 8) + t; if (acc > 32767) mrow = 16'sd32767; else if (acc < -32767) mrow = -16'sd32767; else mrow = acc[15:0]; end endfunction
  // ---- reference model of one 3D draw
  reg signed [15:0] cwx [0:2], cwy [0:2], cwz [0:2], ex [0:2], ey [0:2], ez [0:2]; reg signed [15:0] cpx [0:3], cpy [0:3], cpz [0:3]; reg [7:0] cpu [0:3], cpv [0:3];
  reg [255:0] exp_q [$]; integer e_draw, e_cull, e_clip, e_lit, e_near; reg [31:0] e_pcol; reg e_ok;
  integer cat_onplane = 0, cat_vis = 0, cat_cull = 0, cat_off = 0, cat_trivial = 0, cat_nearclip = 0, cat_quad = 0, cat_degen = 0;
  task model_draw; integer v, ei, pn, nfrag, fi, pj, pidx, k; reg all_b, all_f, any_b, nearclipped; reg signed [33:0] cxx, cyy, czz, ax_, ay_, az_, mx; reg signed [63:0] q, dz, den, qx, qy, qu, qv;
    reg signed [15:0] e1x, e1y, e1z, e2x, e2y, e2z, sxs [0:2], sys_ [0:2]; reg [15:0] szs [0:2]; reg [7:0] fu [0:2], fvv [0:2]; reg signed [7:0] nx, ny, nzn; reg signed [63:0] lot; integer dot, dif, lvl, ri, gi, bi, ut, vt; reg signed [63:0] area; reg off; reg [1:0] cA, cB; reg inA, inB;
    begin
    for (v = 0; v < 3; v = v + 1) begin
      cwx[v] = mrow(mm[0], mm[1], mm[2], mm[3], rvx[v], rvy[v], rvz[v]); cwy[v] = mrow(mm[4], mm[5], mm[6], mm[7], rvx[v], rvy[v], rvz[v]); cwz[v] = mrow(mm[8], mm[9], mm[10], mm[11], rvx[v], rvy[v], rvz[v]);
      ex[v] = mrow(vm[0], vm[1], vm[2], vm[3], cwx[v], cwy[v], cwz[v]); ey[v] = mrow(vm[4], vm[5], vm[6], vm[7], cwx[v], cwy[v], cwz[v]); ez[v] = mrow(vm[8], vm[9], vm[10], vm[11], cwx[v], cwy[v], cwz[v]); end
    for (v = 0; v < 3; v = v + 1) if (ez[v] == nz) cat_onplane = cat_onplane + 1;
    all_b = (ez[0] < nz) && (ez[1] < nz) && (ez[2] < nz); all_f = (ez[0] > fz) && (ez[1] > fz) && (ez[2] > fz); any_b = (ez[0] < nz) || (ez[1] < nz) || (ez[2] < nz);
    if (all_b || all_f) begin e_clip = e_clip + 1; cat_trivial = cat_trivial + 1; end
    else begin
      nearclipped = any_b;
      if (!light_en) e_pcol = mat_col;
      else begin
        e1x = cwx[1] - cwx[0]; e1y = cwy[1] - cwy[0]; e1z = cwz[1] - cwz[0]; e2x = cwx[2] - cwx[0]; e2y = cwy[2] - cwy[0]; e2z = cwz[2] - cwz[0];
        cxx = e1y * e2z - e1z * e2y; cyy = e1z * e2x - e1x * e2z; czz = e1x * e2y - e1y * e2x;
        ax_ = (cxx < 0) ? -cxx : cxx; ay_ = (cyy < 0) ? -cyy : cyy; az_ = (czz < 0) ? -czz : czz; mx = ax_; if (ay_ > mx) mx = ay_; if (az_ > mx) mx = az_;
        if (mx == 0) begin nx = 0; ny = 0; nzn = 0; end
        else begin lot = $signed({{30{cxx[33]}}, cxx}) * 127; nx = (lot / $signed({30'd0, mx})); lot = $signed({{30{cyy[33]}}, cyy}) * 127; ny = (lot / $signed({30'd0, mx})); lot = $signed({{30{czz[33]}}, czz}) * 127; nzn = (lot / $signed({30'd0, mx})); end
        dot = nx * lgx + ny * lgy + nzn * lgz; dif = dot >>> 7; if (dif < 0) dif = 0; lvl = dif + amb; if (lvl > 255) lvl = 255;
        ri = (mat_col[23:16] * lvl + 127) / 255; gi = (mat_col[15:8] * lvl + 127) / 255; bi = (mat_col[7:0] * lvl + 127) / 255;
        e_pcol = {mat_col[31:24], ri[7:0], gi[7:0], bi[7:0]}; e_lit = e_lit + 1; end
      if (nearclipped) e_near = e_near + 1;
      // near-plane clip (Sutherland-Hodgman, 1 plane), output keeps vertex order
      pn = 0;
      for (ei = 0; ei < 3; ei = ei + 1) begin cA = ei; cB = (ei == 2) ? 0 : ei + 1; inA = (ez[cA] >= nz); inB = (ez[cB] >= nz);
        if (inA) begin cpx[pn] = ex[cA]; cpy[pn] = ey[cA]; cpz[pn] = ez[cA]; cpu[pn] = rvu[cA]; cpv[pn] = rvv[cA]; pn = pn + 1; end
        if (inA != inB) begin
          dz = $signed(nz) - $signed(ez[cA]); den = $signed(ez[cB]) - $signed(ez[cA]);
          qx = (($signed(ex[cB]) - $signed(ex[cA])) * dz) / den; qy = (($signed(ey[cB]) - $signed(ey[cA])) * dz) / den;
          qu = (($signed({1'b0, rvu[cB]}) - $signed({1'b0, rvu[cA]})) * dz) / den; qv = (($signed({1'b0, rvv[cB]}) - $signed({1'b0, rvv[cA]})) * dz) / den;
          cpx[pn] = $signed(ex[cA]) + qx[15:0]; cpy[pn] = $signed(ey[cA]) + qy[15:0]; cpz[pn] = nz;
          ut = rvu[cA] + qu[31:0]; vt = rvv[cA] + qv[31:0]; if (ut < 0) ut = 0; if (ut > 255) ut = 255; if (vt < 0) vt = 0; if (vt > 255) vt = 255; cpu[pn] = ut[7:0]; cpv[pn] = vt[7:0]; pn = pn + 1; end end
      if (pn >= 3) begin
        nfrag = pn - 2; if (nearclipped) cat_nearclip = cat_nearclip + 1; if (pn == 4) cat_quad = cat_quad + 1;
        for (fi = 0; fi < nfrag; fi = fi + 1) begin
          for (pj = 0; pj < 3; pj = pj + 1) begin pidx = (pj == 0) ? 0 : fi + pj;
            sxs[pj] = sat16f($signed(cx) + proj_n(cpx[pidx], fx, cpz[pidx])); sys_[pj] = sat16f($signed(cy) + proj_n(cpy[pidx], fy, cpz[pidx])); szs[pj] = cpz[pidx]; fu[pj] = cpu[pidx]; fvv[pj] = cpv[pidx]; end
          off = ((sxs[0] < 0) && (sxs[1] < 0) && (sxs[2] < 0)) || ((sxs[0] > 639) && (sxs[1] > 639) && (sxs[2] > 639)) || ((sys_[0] < 0) && (sys_[1] < 0) && (sys_[2] < 0)) || ((sys_[0] > 479) && (sys_[1] > 479) && (sys_[2] > 479));
          area = ($signed(sxs[1]) - $signed(sxs[0])) * ($signed(sys_[2]) - $signed(sys_[0])) - ($signed(sys_[1]) - $signed(sys_[0])) * ($signed(sxs[2]) - $signed(sxs[0]));
          if (off) begin e_clip = e_clip + 1; cat_off = cat_off + 1; end
          else if (area == 0 || (cull_en && !(area < 0))) begin e_cull = e_cull + 1; if (area == 0) cat_degen = cat_degen + 1; else cat_cull = cat_cull + 1; end
          else begin e_draw = e_draw + 1; cat_vis = cat_vis + 1;
            exp_q.push_back({e_pcol, fvv[2], fu[2], szs[2], sys_[2], sxs[2], fvv[1], fu[1], szs[1], sys_[1], sxs[1], fvv[0], fu[0], szs[0], sys_[0], sxs[0]}); end
        end
      end
    end end endtask
  function signed [63:0] proj_n(input signed [15:0] e, input signed [15:0] f, input signed [15:0] z);   // the divide part of the projection (without centre / saturation)
    reg signed [63:0] num, bi; begin num = $signed(e) * $signed(f); bi = (num >= 0) ? (num + ($signed(z) >>> 1)) : -((-num) + ($signed(z) >>> 1)); proj_n = bi / $signed(z); end endfunction
  // ---- test driver
  task load_vertex(input integer v, input signed [15:0] x, y, z, input [7:0] u, vv);
    begin rvx[v] = x; rvy[v] = y; rvz[v] = z; rvu[v] = u; rvv[v] = vv; hw(16'h20 + 8 * v, {y, x}); hw(16'h24 + 8 * v, {u, vv, z}); end endtask
  task set_mat(input integer which, input integer k, input signed [15:0] val); begin if (which == 0) begin mm[k] = val; hw(16'hA0 + 4 * k, {16'd0, val}); end else begin vm[k] = val; hw(16'hD0 + 4 * k, {16'd0, val}); end end endtask
  integer ntri = 0, tcnt, t, j, w; reg [31:0] r1, r2; reg signed [15:0] ra, rb, rc;
  reg [31:0] b_draw, b_cull, b_clip, b_lit, b_near; integer exp_n0;
  reg kmode = 0;
  task one_triangle(input integer kind); integer v; reg signed [15:0] x, y, z; begin
    b_draw = st_draw; b_cull = st_cull; b_clip = st_clip; b_lit = st_lit; b_near = st_near; e_draw = 0; e_cull = 0; e_clip = 0; e_lit = 0; e_near = 0; exp_n0 = exp_q.size(); got_flat = {};
    cull_en = r1[0]; light_en = r1[1] | r1[2]; hw(16'h94, {29'd0, light_en, 2'b11});   // z / texture enabled, lighting per the model
    kmode = rnd(0) % 2;
    for (v = 0; v < 3; v = v + 1) begin
      r2 = rnd(0);
      case (kind) 0: begin x = r2[11:0] - 12'sd2048 + 0; y = r2[23:12] - 12'sd2048; z = 16'sd200 + r2[31:24] * 16'sd12; end                      // mostly visible
                  1: begin x = r2[7:0] - 8'sd128; y = r2[15:8] - 8'sd128; z = r2[31:16] % 800 - 200; end                                                // straddles / behind the near plane
                  2: begin x = r2[15:0]; y = r2[31:16]; z = rnd(0) % 36000 - 1000; end
                  5: begin x = r2[9:0] - 10'sd512; y = r2[19:10] - 10'sd512; z = 16'sd300 + r2[31:24];                                                            // one or two vertices exactly ON the near plane
                         if (v < 1 + (r2[0] ? 1 : 0) || (v == 2 && r2[1])) begin begin : find_z integer zz, tgt; tgt = (v == 2 && r2[1] && !(v < 1 + (r2[0] ? 1 : 0))) ? (nz - 40) : nz;     // on the plane, plus (sometimes) one vertex strictly behind it
                           for (zz = -3000; zz < 6000; zz = zz + 1) if (mrow(vm[8], vm[9], vm[10], vm[11], mrow(mm[0], mm[1], mm[2], mm[3], x, y, zz[15:0]), mrow(mm[4], mm[5], mm[6], mm[7], x, y, zz[15:0]), mrow(mm[8], mm[9], mm[10], mm[11], x, y, zz[15:0])) == tgt) begin z = zz[15:0]; disable find_z; end end end end
                  6: begin x = r2[11:0] - 12'sd2048; y = r2[23:12] - 12'sd2048; z = 16'sd200 + r2[31:24] * 16'sd12; if (v > 0) begin if (r2[0]) begin x = rvx[0]; y = rvy[0]; z = rvz[0]; end else begin y = rvy[0]; z = rvz[0]; end end end   // identical / collinear vertices -> zero area
                  4: begin x = r2[11:0] - 12'sd2048; y = r2[23:12] - 12'sd2048; z = (kmode) ? (16'sd32100 + r2[31:24]) : (-16'sd500 + r2[31:24] % 100); end                                  // all behind / all beyond the far plane (trivial reject)                                                                  // wild
                  default: begin x = r2[9:0] - 10'sd512; y = r2[19:10] - 10'sd512; z = 16'sd90 + r2[31:20] % 400; end endcase
      load_vertex(v, x, y, z, rnd(0), rnd(0)); end
    hw(16'h38, mat_col); hw(16'h5C, {31'd0, cull_en});
    // wait for done
    tcnt = 0; while (!cdone && tcnt < 5000) begin @(posedge clk); tcnt = tcnt + 1; end if (!cdone) fail("command processor never signalled done");
    repeat (3) @(posedge clk);
    model_draw;
    if (st_draw - b_draw !== e_draw || st_cull - b_cull !== e_cull || st_clip - b_clip !== e_clip || st_lit - b_lit !== e_lit || st_near - b_near !== e_near) begin
      fail("statistics counters"); if (errors < 6) $display("   kind %0d got d/c/cl/l/n = %0d/%0d/%0d/%0d/%0d exp %0d/%0d/%0d/%0d/%0d (cull_en=%b light=%b)", kind, st_draw - b_draw, st_cull - b_cull, st_clip - b_clip, st_lit - b_lit, st_near - b_near, e_draw, e_cull, e_clip, e_lit, e_near, cull_en, light_en); end
    if (got_flat.size() != exp_q.size() - exp_n0) begin fail("number of emitted triangles"); if (errors < 6) $display("   got %0d exp %0d", got_flat.size(), exp_q.size() - exp_n0); end
    else for (w = 0; w < got_flat.size(); w = w + 1) if (got_flat[w] !== exp_q[exp_n0 + w]) begin fail("emitted triangle data"); if (errors < 6) $display("   tri %0d got %h exp %h", w, got_flat[w], exp_q[exp_n0 + w]); end
    ntri = ntri + 1; exp_q = {}; end endtask
  initial begin
    for (t = 0; t < 12; t = t + 1) begin mm[t] = ((t == 0) || (t == 5) || (t == 10)) ? 16'sd256 : 16'sd0; vm[t] = ((t == 0) || (t == 5) || (t == 10)) ? 16'sd256 : 16'sd0; end
    repeat (4) @(negedge clk); rst_n = 1; repeat (3) @(negedge clk);
    // ---- A: divider
    do_div(100, 7); do_div(-100, 7); do_div(100, -7); do_div(-100, -7); do_div(0, 5); do_div(7, 100); do_div(32'sh7FFFFFFF, 1); do_div(32'sh80000000, 1); do_div(32'sh7FFFFFFF, 32'sh7FFFFFFF); do_div(1, 32'sh7FFFFFFF);
    for (t = 0; t < 1400; t = t + 1) begin r1 = rnd(0); r2 = rnd(0); do_div(r1 >>> (rnd(0) % 24), (r2 >>> (rnd(0) % 28)) | 1); end
    // ---- B: perspective transform
    do_tr(0, 0, 64); do_tr(100, -100, 64); do_tr(-5000, 5000, 100); do_tr(32767, -32768, 64); do_tr(1, 1, 32767); do_tr(100, 100, 63); do_tr(100, 100, -5); do_tr(0, 0, 0);
    for (t = 0; t < 1500; t = t + 1) begin r1 = rnd(0); r2 = rnd(0); tfx = (t % 5 == 0) ? 16'sh7FFF : 16'(rnd(0) % 600 + 1); tfy = 16'(rnd(0) % 600 + 1); tcx = r1[31:16] % 700; tcy = r2[31:16] % 500; tnz = 1 + (rnd(0) % 200);
      do_tr(r1[15:0] % ((t % 3 == 0) ? 32767 : 3000), r2[15:0] % ((t % 3 == 0) ? 32767 : 3000), (rnd(0) % 40000) - 4000); end
    tfx = 256; tfy = 256; tcx = 320; tcy = 240; tnz = 64;
    // ---- C: command processor
    for (t = 0; t < 1400; t = t + 1) begin r1 = rnd(0);
      if (t % 25 == 0) begin                                               // new camera / matrices / light
        for (j = 0; j < 12; j = j + 1) begin
          ra = ((j == 0) || (j == 5) || (j == 10)) ? 16'sd256 : 16'sd0;
          if (t % 3 == 1) ra = ra + (rnd(0) % 121) - 60; if (t % 3 == 2 && (j == 3 || j == 7)) ra = rnd(0) % 400 - 200;
          set_mat(0, j, ra); end
        for (j = 0; j < 12; j = j + 1) if (j != 3 && j != 7 && j != 11) set_mat(1, j, (((j == 0) || (j == 5) || (j == 10)) ? 16'sd256 : 16'sd0) + ((t % 2 == 1) ? ((rnd(0) % 81) - 40) : 0));
        set_mat(1, 11, (t % 4 == 0) ? 16'sd0 : (rnd(0) % 600) - 100); set_mat(1, 3, rnd(0) % 100); set_mat(1, 7, rnd(0) % 100);
        r2 = rnd(0); lgx = r2[7:0]; lgy = r2[15:8]; lgz = r2[23:16]; amb = r2[31:24]; hw(16'h90, {amb, lgz, lgy, lgx});
        mat_col = rnd(0); fx = 100 + (rnd(0) % 400); fy = 100 + (rnd(0) % 400); cx = 320; cy = 240; nz = 32 + (rnd(0) % 100); hw(16'h80, {fy, fx}); hw(16'h88, {16'sd32000, nz}); fz = 32000;
      end
      one_triangle((t % 7 == 4) ? 4 : (t % 7 == 5) ? 5 : (t % 7 == 6) ? 6 : (t % 4));
    end
    $display("GEOMETRY divider=%0d(lat %0d..%0d) transform=%0d(behind-near=%0d) command_processor_triangles=%0d (drawn=%0d culled=%0d degenerate=%0d off-screen=%0d trivially-rejected=%0d near-clipped=%0d quads=%0d on-near-plane-vertices=%0d)", n_div, div_lat_min, div_lat_max, n_tr, n_tr_behind, ntri, cat_vis, cat_cull, cat_degen, cat_off, cat_trivial, cat_nearclip, cat_quad, cat_onplane);
    if (errors == 0 && cat_vis > 100 && cat_nearclip > 20 && cat_degen > 10 && cat_onplane > 20 && cat_cull > 20 && cat_off > 20 && cat_trivial > 20) $display("RESULT tb_gpu_geometry PASS"); else $display("RESULT tb_gpu_geometry FAIL errors=%0d", errors);
    $finish;
  end
  initial begin #900000000; $display("RESULT tb_gpu_geometry FAIL watchdog"); $finish; end
endmodule
