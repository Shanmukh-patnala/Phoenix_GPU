`timescale 1ns/1ps
// Self-checking, self-contained testbench for phoenixgpu_v1_top (control block, 2D, 3D, VGA).
module tb_gpu_standalone;
  reg clk=0, rst_n=0; always #20 clk=~clk;
  reg host_valid=0, rd_req=0; reg [15:0] host_addr=0, rd_addr=0; reg [31:0] host_data=0;
  wire host_ready, rd_valid, vga_active, busy; wire [31:0] rd_data;
  wire [7:0] r,g,b; wire [9:0] px,py;
  wire [31:0] drawn,culled,clipped,written,zfail,nearclip;
  phoenixgpu_v1_top dut(.clk(clk),.rst_n(rst_n),.host_valid(host_valid),.host_ready(host_ready),
    .host_addr(host_addr),.host_data(host_data),.host_rd_req(rd_req),.host_rd_addr(rd_addr),
    .host_rd_valid(rd_valid),.host_rd_data(rd_data),
    .vga_red(r),.vga_green(g),.vga_blue(b),.vga_active(vga_active),.vga_pixel_x(px),.vga_pixel_y(py),
    .gpu_busy(busy),.stat_tri_drawn(drawn),.stat_tri_culled(culled),.stat_tri_clipped(clipped),
    .stat_pix_written(written),.stat_pix_zfail(zfail),.stat_tri_nearclip(nearclip),
    .m_axi_awready(1'b0),.m_axi_wready(1'b0),.m_axi_bresp(2'b0),.m_axi_bvalid(1'b0),
    .m_axi_arready(1'b0),.m_axi_rdata(32'd0),.m_axi_rresp(2'b0),.m_axi_rlast(1'b0),.m_axi_rvalid(1'b0));

  localparam [31:0] BG=32'hFF000040, RED=32'hFFFF0000, GRN=32'hFF00FF00, WHT=32'hFFFFFFFF, YEL=32'hFFFFFF00;
  reg [23:0] fb[0:640*480-1];
  integer pass=0, fail=0;

  task check(input string name, input [31:0] got, input [31:0] exp);
    if (got===exp) begin pass++; $display("[PASS] %-38s got=%08h", name, got); end
    else begin fail++; $display("[FAIL] %-38s got=%08h expected=%08h", name, got, exp); end
  endtask
  task wr(input [15:0] a, input [31:0] d);
    @(negedge clk); host_valid=1; host_addr=a; host_data=d;
    #1; while(!host_ready) begin @(negedge clk); #1; end
    @(posedge clk); #1 host_valid=0;
  endtask
  task rd(input [15:0] a, output [31:0] d);
    @(negedge clk); rd_req=1; rd_addr=a;
    @(negedge clk); rd_req=0; while(!rd_valid) @(negedge clk);
    d=rd_data;
  endtask
  task idle; repeat(5) @(negedge clk); while(busy) @(negedge clk); endtask
  task vtx(input integer n, input integer x, input integer y, input integer z);
    wr(16'h20+8*n, {y[15:0], x[15:0]}); wr(16'h24+8*n, {16'd0, z[15:0]});
  endtask
  task grab;
    integer seen; idle(); seen=0;
    repeat(850000) begin @(negedge clk); if(vga_active) begin fb[py*640+px]={r,g,b}; seen++; end end
    if (seen<640*480) begin fail++; $display("[FAIL] incomplete VGA frame"); end
  endtask
  task pix(input string name, input integer x, input integer y, input [31:0] exp);
    check($sformatf("%s (%0d,%0d)", name, x, y), {8'hFF, fb[y*640+x]}, exp);
  endtask

  integer i, bad; reg [31:0] v, c0, z0;
  initial begin
    repeat(5) @(negedge clk); rst_n=1;
    $display("=== PhoenixGPU v1.0 standalone testbench ===");

    $display("--- 1. Control block");
    rd(16'h0F00,v); check("ID register", v, 32'h50485831);
    rd(16'h0F04,v); check("VERSION register", v, 32'h00000100);
    wr(16'h0F0C,32'd3); rd(16'h0F0C,v); check("IRQ_EN read-back", v, 32'd3);

    $display("--- 2. Screen clear");
    wr(16'h78,BG); grab(); bad=0;
    for(i=0;i<640*480;i++) if(fb[i]!==BG[23:0]) bad++;
    check("wrong pixels after clear", bad, 0);

    $display("--- 3. 2D: point, line, triangle");
    wr(16'h94,32'd0);                                  // z, texture, lighting off
    vtx(0,10,10,100); wr(16'h38,WHT); wr(16'h110,1);
    vtx(0,400,50,100); vtx(1,500,50,100); wr(16'h38,YEL); wr(16'h114,1);
    vtx(0,100,100,100); vtx(1,200,100,100); vtx(2,100,200,100); wr(16'h38,GRN); wr(16'h3C,1);
    grab();
    pix("point", 10,10, WHT);
    pix("beside point", 11,10, BG);
    pix("line start", 400,50, YEL);
    pix("line middle", 450,50, YEL);
    pix("line end", 500,50, YEL);
    pix("below line", 450,51, BG);
    pix("inside 2D triangle", 120,120, GRN);
    pix("outside 2D triangle", 190,190, BG);

    $display("--- 4. 3D: projection and Z-buffer");
    wr(16'h78,BG); wr(16'h94,32'd1); wr(16'h9C,32'd3); // z on, identity matrices
    z0=zfail;
    wr(16'h38,RED); vtx(0,-100,-100,512); vtx(1,0,100,512); vtx(2,100,-100,512); wr(16'h5C,0);
    wr(16'h38,GRN); vtx(0,-200,-200,1024); vtx(1,0,200,1024); vtx(2,200,-200,1024); wr(16'h5C,0);
    grab();
    pix("near triangle stays in front", 320,230, RED);
    pix("background", 320,320, BG);
    check("far pixels rejected by Z test", zfail>z0, 1);

    $display("--- 5. 3D: culling and near-plane clip");
    idle(); c0=culled;
    vtx(0,-100,-100,512); vtx(1,100,-100,512); vtx(2,0,100,512); wr(16'h5C,1); idle();
    check("back face culled", culled-c0, 1);
    c0=nearclip;
    vtx(0,-100,-100,512); vtx(1,0,100,32); vtx(2,100,-100,512); wr(16'h5C,0); idle();
    check("near-plane clip counted", nearclip-c0, 1);

    $display("--- Statistics");
    $display("triangles drawn=%0d culled=%0d pixels written=%0d z-fail=%0d", drawn,culled,written,zfail);
    $display("=== RESULT: %0d passed, %0d failed : %s ===", pass, fail, fail==0 ? "PASS" : "FAIL");
    $finish;
  end
  initial begin #2_000_000_000; $display("[FAIL] timeout"); $finish; end
endmodule
