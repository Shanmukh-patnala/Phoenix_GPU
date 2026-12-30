`timescale 1ns/1ps
// ============================================================================
//  PHOENIXGPU v1.0  -  top level
//
//      host bus ---> address decode ---+--> gpu_vga_display_final  (Stage 6, graphics)
//                                      +--> phoenix_ai_engine      (Stage 25, AI compute)
//                                      +--> v1 control block       (ID / status / IRQ / stats)
//
//  The two engines are SIBLINGS.  Neither is modified; this file only adds the
//  address decode, the unified read path, the combined interrupt and a small
//  control block.  Compile with phoenixgpu_stage6.v + phoenixgpu_stage25_ai.v.
//
//  HOST ADDRESS MAP (16-bit byte addresses)
//     0x0000-0x0EFF  Stage 6 graphics registers          (write only, unchanged)
//     0x0F00-0x0FFF  v1 control block                    (this file)
//     0x1000-0x1FFF  AI engine registers                 (unchanged)
//     0x2000-0x3FFC  AI scratchpad window                (unchanged)
//
//  v1 CONTROL BLOCK (read: host_rd_req/host_rd_addr, write: host_valid)
//     0x0F00  ID          (R)   0x50485831 = "PHX1"
//     0x0F04  VERSION     (R)   [15:8] major=1  [7:0] minor=0
//     0x0F08  GFX_STATUS  (R)   [0] gfx busy   [1] gfx done (latched, W1C via IRQ_STATUS[0])
//     0x0F0C  IRQ_EN      (RW)  [0] graphics done   [1] AI irq
//     0x0F10  IRQ_STATUS  (R/W1C) [0] graphics done (latched)  [1] AI irq (live, cleared via AI IRQ_STATUS)
//     0x0F14  STAT_TRI_DRAWN   0x0F18 STAT_TRI_CULLED   0x0F1C STAT_TRI_CLIPPED
//     0x0F20  STAT_TRI_LIT     0x0F24 STAT_PIX_WRITTEN  0x0F28 STAT_PIX_ZFAIL
//     0x0F2C  STAT_TRI_RASTER  0x0F30 STAT_TRI_NEARCLIP
//
//  Reads: 1-cycle latency, host_rd_valid pulses with host_rd_data.  Reads of
//  the graphics register window (0x0000-0x0EFF) return 0.
//
//  Note: there is ONE host bus.  While the graphics command processor is
//  mid-command it deasserts host_ready for graphics addresses; AI/control
//  writes are always accepted, so the host can overlap AI jobs with drawing
//  as long as it issues a graphics command and then moves on to AI writes.
// ============================================================================
module phoenixgpu_v1_top #(
    parameter AI_NCOL = 4, parameter AI_NV = 4, parameter AI_MR = 4, parameter AI_NB = 8,
    parameter [1:0] IRQ_EN_RESET = 2'b00   // SoC v12 sets 2'b10 so the AI interrupt works from reset exactly as in SoC v10/v11
) (
    input  wire        clk,            // 25 MHz pixel/system clock
    input  wire        rst_n,

    // ---- host bus
    input  wire        host_valid,
    output wire        host_ready,
    input  wire [15:0] host_addr,
    input  wire [31:0] host_data,
    input  wire        host_rd_req,
    input  wire [15:0] host_rd_addr,
    output wire        host_rd_valid,
    output wire [31:0] host_rd_data,
    output wire        irq,            // combined interrupt (level)

    // ---- video
    output wire        vga_hsync, vga_vsync,
    output wire [7:0]  vga_red, vga_green, vga_blue,
    output wire        vga_active,
    output wire [9:0]  vga_pixel_x, vga_pixel_y,

    // ---- graphics status / debug (also readable through the control block)
    output wire        gpu_busy, gpu_done,
    output wire [31:0] stat_tri_drawn, stat_tri_culled, stat_tri_clipped, stat_tri_lit,
    output wire [31:0] stat_pix_written, stat_pix_zfail, stat_tri_raster, stat_tri_nearclip,

    // ---- AXI4 master (AI DMA -> external memory)
    output wire [31:0] m_axi_awaddr, output wire [7:0] m_axi_awlen,
    output wire [2:0]  m_axi_awsize, output wire [1:0] m_axi_awburst,
    output wire        m_axi_awvalid, input wire m_axi_awready,
    output wire [31:0] m_axi_wdata, output wire [3:0] m_axi_wstrb,
    output wire        m_axi_wlast, output wire m_axi_wvalid, input wire m_axi_wready,
    input  wire [1:0]  m_axi_bresp, input wire m_axi_bvalid, output wire m_axi_bready,
    output wire [31:0] m_axi_araddr, output wire [7:0] m_axi_arlen,
    output wire [2:0]  m_axi_arsize, output wire [1:0] m_axi_arburst,
    output wire        m_axi_arvalid, input wire m_axi_arready,
    input  wire [31:0] m_axi_rdata, input wire [1:0] m_axi_rresp,
    input  wire        m_axi_rlast, input wire m_axi_rvalid, output wire m_axi_rready
);
    // ------------------------------------------------------------ decode
    wire ctl_sel = (host_addr[15:8]    == 8'h0F);
    wire ai_sel  = (host_addr[15:12]   == 4'h1) || (host_addr[15:13] == 3'b001);
    wire gfx_sel = !ctl_sel && !ai_sel;

    wire gfx_ready, ai_ready;
    assign host_ready = ctl_sel ? 1'b1 : ai_sel ? ai_ready : gfx_ready;

    // ------------------------------------------------------- Stage 6 graphics
    wire [7:0] dbg_dummy_i;
    wire signed [7:0] dbg_nx, dbg_ny, dbg_nz;
    gpu_vga_display_final u_graphics (
        .clk_25mhz(clk), .rst_n(rst_n),
        .host_valid(host_valid && gfx_sel), .host_ready(gfx_ready),
        .host_addr(host_addr), .host_data(host_data),
        .gpu_busy(gpu_busy), .gpu_done(gpu_done),
        .vga_hsync(vga_hsync), .vga_vsync(vga_vsync),
        .vga_red(vga_red), .vga_green(vga_green), .vga_blue(vga_blue),
        .vga_pixel_x(vga_pixel_x), .vga_pixel_y(vga_pixel_y), .vga_active(vga_active),
        .stat_tri_drawn(stat_tri_drawn), .stat_tri_culled(stat_tri_culled),
        .stat_tri_clipped(stat_tri_clipped), .stat_tri_lit(stat_tri_lit),
        .stat_pix_written(stat_pix_written), .stat_pix_zfail(stat_pix_zfail),
        .stat_tri_raster(stat_tri_raster), .stat_tri_nearclip(stat_tri_nearclip),
        .dbg_normal_x(dbg_nx), .dbg_normal_y(dbg_ny), .dbg_normal_z(dbg_nz),
        .dbg_intensity(dbg_dummy_i));

    // ------------------------------------------------------- Stage 25 AI
    wire        ai_irq, ai_rd_valid;
    wire [31:0] ai_rd_data;
    wire        ai_rd_req = host_rd_req && !(host_rd_addr[15:8] == 8'h0F);
    phoenix_ai_engine #(.NCOL(AI_NCOL), .NV(AI_NV), .MR(AI_MR), .NB(AI_NB)) u_ai (
        .clk(clk), .rst_n(rst_n),
        .host_valid(host_valid && ai_sel), .host_ready(ai_ready),
        .host_addr(host_addr), .host_data(host_data),
        .host_rd_req(ai_rd_req), .host_rd_addr(host_rd_addr),
        .host_rd_valid(ai_rd_valid), .host_rd_data(ai_rd_data), .irq(ai_irq),
        .m_axi_awaddr(m_axi_awaddr), .m_axi_awlen(m_axi_awlen), .m_axi_awsize(m_axi_awsize),
        .m_axi_awburst(m_axi_awburst), .m_axi_awvalid(m_axi_awvalid), .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata), .m_axi_wstrb(m_axi_wstrb), .m_axi_wlast(m_axi_wlast),
        .m_axi_wvalid(m_axi_wvalid), .m_axi_wready(m_axi_wready),
        .m_axi_bresp(m_axi_bresp), .m_axi_bvalid(m_axi_bvalid), .m_axi_bready(m_axi_bready),
        .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen), .m_axi_arsize(m_axi_arsize),
        .m_axi_arburst(m_axi_arburst), .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata), .m_axi_rresp(m_axi_rresp), .m_axi_rlast(m_axi_rlast),
        .m_axi_rvalid(m_axi_rvalid), .m_axi_rready(m_axi_rready));

    // ------------------------------------------------------- control block
    reg [1:0] irq_en;
    reg       gfx_done_l;              // latched graphics-done
    wire      ctl_wr = host_valid && ctl_sel;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin irq_en <= IRQ_EN_RESET; gfx_done_l <= 1'b0; end
        else begin
            if (gpu_done) gfx_done_l <= 1'b1;                       // set wins over clear
            else if (ctl_wr && host_addr[7:0] == 8'h10 && host_data[0]) gfx_done_l <= 1'b0;
            if (ctl_wr && host_addr[7:0] == 8'h0C) irq_en <= host_data[1:0];
        end
    end
    assign irq = (gfx_done_l & irq_en[0]) | (ai_irq & irq_en[1]);

    reg [31:0] ctl_mux;
    always @(*) begin
        case (host_rd_addr[7:0])
            8'h00: ctl_mux = 32'h5048_5831;
            8'h04: ctl_mux = 32'h0000_0100;
            8'h08: ctl_mux = {30'd0, gfx_done_l, gpu_busy};
            8'h0C: ctl_mux = {30'd0, irq_en};
            8'h10: ctl_mux = {30'd0, ai_irq, gfx_done_l};
            8'h14: ctl_mux = stat_tri_drawn;
            8'h18: ctl_mux = stat_tri_culled;
            8'h1C: ctl_mux = stat_tri_clipped;
            8'h20: ctl_mux = stat_tri_lit;
            8'h24: ctl_mux = stat_pix_written;
            8'h28: ctl_mux = stat_pix_zfail;
            8'h2C: ctl_mux = stat_tri_raster;
            8'h30: ctl_mux = stat_tri_nearclip;
            default: ctl_mux = 32'd0;
        endcase
    end
    reg        ctl_rv;
    reg [31:0] ctl_rd;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin ctl_rv <= 1'b0; ctl_rd <= 32'd0; end
        else begin
            ctl_rv <= host_rd_req && (host_rd_addr[15:8] == 8'h0F);
            ctl_rd <= ctl_mux;
        end
    end
    assign host_rd_valid = ai_rd_valid | ctl_rv;
    assign host_rd_data  = ctl_rv ? ctl_rd : ai_rd_data;
endmodule
