`timescale 1ns/1ps
// Plays a host-write list into phoenixgpu_v1_top, then captures one VGA frame to a PPM.
module tb_gpu_image;
  reg clk=0, rst_n=0; always #20 clk=~clk;          // 25 MHz
  reg host_valid=0; reg [15:0] host_addr=0; reg [31:0] host_data=0;
  wire host_ready, vga_active, gpu_busy;
  wire [7:0] r,g,b; wire [9:0] px,py;
  wire [31:0] drawn,culled,clipped,written,zfail;
  phoenixgpu_v1_top dut(.clk(clk),.rst_n(rst_n),.host_valid(host_valid),.host_ready(host_ready),
    .host_addr(host_addr),.host_data(host_data),.host_rd_req(1'b0),.host_rd_addr(16'd0),
    .vga_red(r),.vga_green(g),.vga_blue(b),.vga_active(vga_active),.vga_pixel_x(px),.vga_pixel_y(py),
    .gpu_busy(gpu_busy),.stat_tri_drawn(drawn),.stat_tri_culled(culled),.stat_tri_clipped(clipped),
    .stat_pix_written(written),.stat_pix_zfail(zfail),
    .m_axi_awready(1'b0),.m_axi_wready(1'b0),.m_axi_bresp(2'b0),.m_axi_bvalid(1'b0),
    .m_axi_arready(1'b0),.m_axi_rdata(32'd0),.m_axi_rresp(2'b0),.m_axi_rlast(1'b0),.m_axi_rvalid(1'b0));
  reg [23:0] img[0:640*480-1];
  string cmds, outp; integer f,n,i,o,seen; reg [15:0] a; reg [31:0] d;
  initial begin
    if(!$value$plusargs("cmds=%s",cmds) || !$value$plusargs("out=%s",outp)) $fatal(1,"need +cmds +out");
    repeat(5) @(negedge clk); rst_n=1;
    f=$fopen(cmds,"r"); if(f==0) $fatal(1,"no command file"); n=0;
    while($fscanf(f,"%h %h",a,d)==2) begin
      @(negedge clk); host_valid=1; host_addr=a; host_data=d;
      #1; while(!host_ready) begin @(negedge clk); #1; end
      @(posedge clk); #1 host_valid=0; n=n+1;
    end
    repeat(5) @(negedge clk); while(gpu_busy) @(negedge clk);
    seen=0;
    repeat(850000) begin @(negedge clk); if(vga_active) begin img[py*640+px]={r,g,b}; seen++; end end
    if(seen<640*480) $fatal(1,"incomplete frame");
    o=$fopen(outp,"w"); $fwrite(o,"P3\n640 480\n255\n");
    for(i=0;i<640*480;i++) $fwrite(o,"%0d %0d %0d\n",img[i][23:16],img[i][15:8],img[i][7:0]);
    $fclose(o);
    $display("DONE writes=%0d tri_drawn=%0d culled=%0d clipped=%0d pix_written=%0d zfail=%0d",n,drawn,culled,clipped,written,zfail);
    $finish;
  end
endmodule
