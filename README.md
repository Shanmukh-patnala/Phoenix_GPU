# PhoenixGPU v1.0, standalone

Extracted from Phoenix-SoC v15. RTL and testbenches are unchanged copies.

Top module: `phoenixgpu_v1_top`

| File | Contents |
|---|---|
| rtl/phoenixgpu_v1_top.v | Address decode, control/status/IRQ block |
| rtl/phoenixgpu_stage6.v | 2D/3D graphics pipeline and VGA output |
| rtl/phoenixgpu_stage25_ai.v | AI engine, scratchpad, AXI4 DMA master |

## Interfaces
- `clk` (25 MHz for standard 640x480 VGA timing), `rst_n` (active low)
- Simple host read/write bus (not AXI)
- VGA output, `irq`
- AXI4 master for AI DMA (tie off the inputs only if no AI DMA jobs are issued)

## Address map
| Range | Block |
|---|---|
| 0x0000-0x0EFF | Graphics registers (write only) |
| 0x0F00-0x0FFF | Control/status |
| 0x1000-0x1FFF | AI registers |
| 0x2000-0x3FFC | AI scratchpad |

Drive graphics writes with the `host_valid`/`host_ready` handshake.
The SoC's command FIFO is not included.

## Test
    ./run_tests.sh      (Verilator 5)
