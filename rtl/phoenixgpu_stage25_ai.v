`timescale 1ns/1ps
// ============================================================================
//  PHOENIXGPU-AI  (Stage 7 .. Stage 25: tiling, DMA/compute overlap, GRUN lists, GARGMAX, wide MAC, wide SIMD, tensor engine, banked scratchpad, scheduler, GPING, fused activation, INT4/quant, depthwise, pooling/normalisation/transpose, softmax, sparse, performance)
//
//  Adds an AI compute engine NEXT TO the untouched Stage 6 graphics core.
//  Compile together with phoenixgpu_stage6.v; the graphics modules are not
//  modified. Use  phoenixgpu_ai_top  as the new top level.
//
//  Stage 7 : 4-lane INT8 / 2-lane INT16 SIMD, saturating vector add, ReLU,
//            MAC (dot-product) unit, 8 KB local scratchpad, requantiser
//  Stage 8 : 4x4-style matrix engine (GMATMUL, any MxK*KxN up to 255x255),
//            DMA engine + AXI4 master (bursts, 4 KB-boundary safe),
//            command registers, 4-deep job queue, interrupt,
//            GPREP (RGBA -> INT8 gray, decimating) for GPU->AI cooperation
//
//  Host address map (host_addr, 16 bit, byte addresses)
//     0x0000-0x0FFF  legacy Stage 6 graphics registers (unchanged)
//     0x1000  CTRL        bit0 = soft reset (self clearing)
//     0x1004  STATUS (R)  [0]busy [1]q_full [2]q_empty [6:4]q_count
//                         [10:8]last error code  [31:16]jobs completed
//     0x1008  IRQ_EN      bit0 job done, bit1 queue drained, bit2 error
//     0x100C  IRQ_STATUS  read; write 1 to clear (W1C)
//     0x1010  D_CMD       job descriptor: command word
//     0x1014  D_A         source A  (scratch word addr / ext byte addr)
//     0x1018  D_B         source B  (scratch word addr)
//     0x101C  D_C         destination
//     0x1020  D_BIAS      INT32 bias vector (scratch word addr)
//     0x1024  D_DIM       dimensions (op dependent, see below)
//     0x1028  D_QUANT     [15:0] signed scale, [20:16] shift
//     0x102C  PUSH        any write enqueues the descriptor
//     0x1030  PERF_CYC (R) cycles with a job active
//     0x1034  PERF_MAC (R) multiply-accumulates performed
//     0x2000-0x3FFC  scratchpad window (2048 words); only while idle
//
//  D_CMD:  [7:0] opcode  [8] prec (0=INT8 x4, 1=INT16 x2)  [9] relu
//          [10] use_bias  [12:11] out_fmt (0=INT32 1=INT8 2=INT16)
//          [13] irq_on_done  [14] center (GPREP: subtract 128)
//
//  Opcodes / D_DIM:
//    01 DMA_LD   ext(A)->scratch(C)   len words        DIM[15:0]=words
//    02 DMA_ST   scratch(A)->ext(C)   len words        DIM[15:0]=words
//    03 GVADD    C=sat(A+B)[,relu]    len words        DIM[15:0]=words
//    04 GRELU    C=relu(A)            len words        DIM[15:0]=words
//    05 GMAC     C=quant(dot(A,B))    K elements       DIM[31:16]=K
//    06 GMATMUL  C=quant(A*B^T)       M,N,K elements   DIM={K[15:0],N,M}
//                A is MxK row-major, B is stored TRANSPOSED (N rows of K)
//    07 GQUANT   requantise INT32 vector A (+bias vec) -> C   DIM[15:0]=count
//    08 GPREP    RGBA(0x00RRGGBB) pixels A -> INT8 gray C
//                DIM={stride[15:0],count[15:0]}  (stride = decimation)
//    09 GCONV3   INT8 3x3 convolution, 9 parallel MACs (line-window), multi
//                input/output channels, stride 1|2, zero pad 0|1, INT32 psum
//                across input channels, bias + scale/shift + ReLU + INT8 out.
//                D_A  = input  CHW bytes   (scratch word addr)
//                D_B  = weights [oc][ic][3x3] bytes (scratch word addr)
//                D_C  = output CHW bytes   (scratch word addr)
//                D_BIAS = INT32 bias[oc]; D_AUX = INT32 psum scratch (OHxOW
//                words, only touched when IC>1)
//                DIM = {OC[31:24], IC[23:16], W[15:8], H[7:0]}
//                CMD[15] = stride 2, CMD[16] = pad 1, out_fmt must be 1 (INT8)
//    0A GPOOL2   2x2 stride-2 INT8 max-pool (floor), CHW bytes
//                DIM = {C[23:16], W[15:8], H[7:0]}
//  Extra register: 0x1038 D_AUX.
//  Stage 10/11 additions
//    CMD[17] ASYNC    (DMA jobs) start the transfer and retire the job at once;
//                     the sequencer goes on while the DMA runs.  The DMA engine
//                     holds 1 running + 1 pending transfer; a 3rd waits.
//    CMD[18] WAITDMA  (any job) do not start until the DMA is completely idle
//                     (a NOP with this flag is a barrier).
//    CMD[19] NOPADY   (GCONV3) with CMD[16]: pad left/right only (row bands
//                     of a tiled layer carry real halo rows or zero rows).
//    0x103C PERF_DMA  cycles with a DMA transfer in flight
//    0x1040 PERF_OVL  cycles a compute job ran while a DMA was in flight
//    STATUS[3] = DMA busy (running or pending); STATUS[0] includes it.
//  DMA uses its own scratchpad read/write ports, so the CPU/driver must keep
//  the DMA and the compute job on DIFFERENT scratchpad regions (ping-pong).
//  Stage 12 additions (autonomous network execution)
//    0B GRUN     run a descriptor list.  A = ext byte addr of the table (word
//                aligned), DIM[15:0] = number of descriptors (1..32), CMD[13] =
//                irq when the whole list is done.  Each descriptor is 8 words in
//                register order {CMD,A,B,C,BIAS,DIM,QUANT,AUX} (32 bytes).  The
//                table is DMA'd into the DESCRIPTOR AREA = scratch words
//                1792..2047 (top 1 KB); programs using GRUN must not touch it.
//                The list executes in order with no CPU involvement; ASYNC DMA,
//                WAITDMA etc. work inside a list, so tile loads of step n+1 can
//                be overlapped with compute of step n (ping-pong).  Nested GRUN
//                is rejected (ERR_PARAM); any error aborts the rest of the list.
//    0C GARGMAX  index/value of the maximum element (first one wins on ties).
//                A = vector (scratch word addr), DIM[15:0] = count,
//                CMD[8] = 0 INT8 elements, 1 INT32 elements.
//                writes C+0 = index, C+1 = max value (sign extended INT32)
//  Stage 13 additions (wide INT8 MAC array)
//    0D GMATMULW  same operands/D_DIM/quant/bias/out_fmt as GMATMUL, but NCOL output
//                columns are computed in parallel: every cycle one A word (4 x INT8
//                or 2 x INT16) is multiplied with NCOL different B-row words ->
//                NCOL*4 INT8 MACs/cycle (NCOL=4: 16, NCOL=8: 32), NCOL parallel
//                32-bit saturating accumulators.  The requantise/pack of a finished
//                tile overlaps with the compute of the next tile.  N need not be a
//                multiple of NCOL.  GMATMUL (06) is unchanged.
//    0x1044 CAPS (R)  [7:0]=NCOL  [15:8]=INT8 MACs/cycle  [31:16]=stage (13)
//  Stage 14 additions (wide SIMD / vector engine)
//    0E GVEC     element-wise vector op, NV words per cycle (NV=2/4/8 -> 8/16/32 INT8
//                lanes, or 4/8/16 INT16 lanes).  A,B,C = scratch word addrs,
//                DIM[15:0] = words.  CMD[22:20] = vector op:
//                   0 add  1 sub  2 mul ((a*b+round)>>>QUANT[20:16])  3 max  4 min  5 copy
//                CMD[8] prec (0 = INT8 x4/word, 1 = INT16 x2/word), CMD[9] = ReLU on result.
//                All results saturate to the element width.  Length need not be a
//                multiple of NV.  GVADD/GRELU (03/04) are unchanged.
//    0x1048 CAPS2 (R)  [7:0]=NV  [15:8]=INT8 lanes per cycle (NV*4)
//  Stage 15 additions (2-D tensor engine, tiled GEMM with operand reuse)
//    0F GTENSOR  C = quant(A * B^T), same operands/D_DIM/bias/quant/relu/out_fmt as
//                GMATMUL, computed as an MR x NCOL output tile: every cycle MR A words
//                and NCOL B words are read and each is reused across the whole tile
//                (A word -> NCOL columns, B word -> MR rows): MR*NCOL*4 INT8 MACs per
//                cycle from only MR+NCOL scratch reads.  MR*NCOL INT32 saturating
//                accumulators (INT8->INT32 or INT16->INT32).  Results are requantised and
//                stored with byte-strobe writes, so any M, N (<=255) and any out_fmt work;
//                bytes of a word that belong to no element are left untouched.  The tile
//                store overlaps the next tile's compute (full speed for K >= MR*NCOL*4).
//    0x104C CAPS3 (R)  [7:0]=MR  [31:16]=tensor INT8 MACs per cycle
//  Stage 16 additions (banked scratchpad)
//    The 8 KB scratchpad is now NB word-interleaved banks (bank = word_addr mod NB, NB>=NV,
//    power of two, default 8).  Each bank (ai_sp_bank) has exactly ONE byte-strobed write
//    port and its own copy of the read ports (replicated reads), i.e. it maps onto
//    byte-enable BRAMs.  NV-word vector writes and the other compute writers hit
//    different banks in parallel.  DMA writes go through a 4-entry write FIFO and are
//    committed to a bank in any cycle where compute is not writing that bank;
//    the FIFO back-pressures the AXI read channel (RREADY) when it fills.  The DMA and
//    compute jobs may therefore use ANY (non overlapping) scratch regions again - the old
//    "different physical RAM" assumption is no longer needed.
//    DMA completion (sync DMA, GRUN table fetch, STATUS busy, WAITDMA) now also waits for
//    the write FIFO to drain, so data is always visible when a DMA is reported done.
//    0x1050 PERF_BCONF (R)  cycles a DMA write was held back by a bank conflict
//    CAPS3 [15:8] = NB
//  Stage 17 additions (hardware scheduler)
//    0x1000 CTRL bit1 = SCHED_EN (level).  With the scheduler off everything behaves as
//    before (strict program order, software places WAITDMA barriers).  With it on:
//     * every job is decoded into the scratch word ranges it reads/writes (all opcodes);
//     * a job is held in DECODE while a RAW/WAW (DMA load) or WAR (DMA store) hazard against
//       the running or pending async DMA exists - no WAITDMA needed, also inside GRUN lists;
//     * the 4-entry queue becomes an out-of-order issue window: the oldest job that has no
//       RAW/WAR/WAW dependency on any OLDER queued job and no DMA hazard is issued first.
//       DMA jobs keep their order among themselves (external memory is not tracked), and
//       GRUN / WAITDMA jobs are full barriers (nothing passes them, they pass nothing);
//     * the DMA engine launches the next transfer only after the previous load drained from
//       the scratch write FIFO, so its range stays valid for hazard checks.
//    0x1054 PERF_HAZ (R)  cycles a job was held in DECODE by a DMA hazard
//    0x1058 PERF_OOO (R)  jobs issued ahead of an older queued job
//  Stage 18 additions (automatic ping-pong / double-buffer engine)
//    10 GPING    streams a whole tiled workload with no software in the loop.
//                A = external BYTE address of a 16-word control block (PCB), CMD[13] = IRQ when
//                the last output tile is stored, AUX = aux operand of the compute template.
//                PCB (little-endian words):
//                  0 ntiles        1 ext_in (byte)   2 in_stride (byte)   3 ext_out (byte)
//                  4 out_stride    5 in_words/tile   6 out_words/tile
//                  7 in_buf0       8 in_buf1         9 out_buf0          10 out_buf1   (scratch words)
//                  11 cmd  12 B  13 BIAS  14 DIM  15 QUANT          <- compute template
//                The template is any compute opcode (03..0A, 0C..0F); A/C are filled in per tile with
//                the ping/pong buffers (ASYNC/WAITDMA/IRQ bits of the template are ignored).
//                Schedule: load(0); then for every tile t: [load(t+1) and store(t-1) run on the DMA
//                while tile t computes]; the swap waits only for whatever DMA time was NOT hidden
//                behind compute (PERF_PP counts exactly those cycles); after the last tile its
//                output is stored.  Buffers swap automatically (tile parity).  GPING is a barrier for
//                the scheduler and may not be nested in GRUN.  JOBS_DONE counts every tile.
//    0x105C PERF_PP (R)  cycles the ping-pong controller waited for DMA (un-hidden DMA latency)
//  Stage 18.1 fixes (found by the Stage 18 verification suite)
//    * tile-0 load error in GPING now aborts with ERR_AXI (was silently ignored)
//    * error on the final output store aborts with ERR_AXI instead of reporting "done"
//    * PCB buffer validation: the four scratch ranges must fit in 2048 words and be pairwise disjoint
//      (buffer 1 is only checked when ntiles > 1)  -> ERR_PARAM
//    * IRQ_STATUS W1C of bit 2 also clears the STATUS last-error code
//    * JOBS_DONE after GPING = ntiles + 1 (every tile plus the GPING job itself)
//  Stage 19 (fused activation)
//    11 GACT     like GQUANT (INT32 vector A [+bias vec] -> C, DIM[15:0] = count), plus activation:
//                CMD[23:21] act: 0 none  1 ReLU  2 leaky (v<0: v >>>= AUX[4:0], before scaling)
//                                3 clamp [AUX[15:0], AUX[31:16]] (signed, output domain, after zero-point)
//                                4 ReLU6-style clamp [0, AUX[31:16]]          (5..7 -> ERR_PARAM)
//                out_fmt 0 INT32 (raw, unscaled)  1 INT8  2 INT16  3 INT4 (8 nibbles per word)
//                CMD[9] ReLU, CMD[10] bias vector, QUANT scale/shift as GQUANT.
//    GVEC ops 6 = leaky ReLU (slope 2^-QUANT[20:16]),  7 = clamp [AUX[15:0], AUX[31:16]]  (A only)
//  Stage 20 (advanced quantisation)
//    Extension fields apply to GACT always, and to every requantising op (GQUANT, GMATMUL, GMATMULW,
//    GTENSOR, GCONV3) when CMD[27] = 1; otherwise they are ignored (Stage 18 behaviour):
//      CMD[25:24] rounding: 0 half-up  1 floor  2 half-away-from-zero  3 half-to-even
//      QUANT[28:21] signed output zero-point (added after rounding/ReLU, before clamp/saturation)
//    INT4 output (out_fmt 3) is supported by GQUANT and GACT only (matmul/conv reject it).
//    12 GUNP4    INT4 -> INT8:  A = packed words (8 nibbles), DIM[15:0] = input words (1..1024),
//                C = 2*DIM INT8 words, out = sat8(nibble - QUANT[28:21]); CMD[8] = 1 UINT4 nibbles.
//    INT4 weights are used by unpacking to INT8 and running the existing MAC arrays.
//  Stage 21 (depthwise)
//    GCONV3 CMD[20] = depthwise: plane c is convolved with kernel c (weights [c][3x3]) into output plane c;
//    requires IC == OC, no psum scratch.  1x1 convolution = GTENSOR/GMATMULW on HWC tiles (K = IC, N = OC,
//    M = pixels per tile, <= 255) driven by GPING; depthwise-separable = depthwise GCONV3 then 1x1.
//    0x1060 FEATURES (R)  [0] GACT/leaky/clamp  [1] INT4+zero-point+rounding  [2] depthwise
//    CAPS[31:16] = 21.
//  Stage 22 (pooling, normalisation, layout)
//    13 GPOOL    generalised INT8 pooling, CHW bytes.  DIM = {C[23:16], W[15:8], H[7:0]}, A = in, C = out.
//                CMD[21:20] mode: 0 max  1 average  2 adaptive max  3 adaptive average
//                AUX[3:0] = K (window KxK), AUX[7:4] = stride S         (modes 0/1: out = (H-K)/S+1, no padding)
//                AUX[15:8] = OH, AUX[23:16] = OW                        (modes 2/3: PyTorch adaptive windows
//                           start = floor(i*H/OH), end = ceil((i+1)*H/OH); OH=OW=1 is global average pool)
//                Average = round-half-away-from-zero(sum/count), exact integer division.  Output INT8 CHW.
//                C*H*W <= 8192 bytes.  GPOOL2 (0A) is unchanged.
//    14 GNORM    per-channel affine normalisation (inference batch-norm, folded), fused with activation:
//                y[c][i] = requant( x[c][i]*M[c] + B[c] ),  A = input (CHW, INT8; CMD[8]=1: INT32 words)
//                DIM = {C[31:16], HW[15:0]}, BIAS = table of 2 words per channel {M (INT16, bits[15:0]), B (INT32,
//                product domain, i.e. carries QUANT[20:16] fractional bits)}, QUANT[20:16] shift, QUANT[28:21] zero point,
//                CMD[25:24] rounding, CMD[23:21] act (0 none 1 ReLU 3 clamp[AUX] 4 ReLU6-style; 2 -> ERR_PARAM),
//                out_fmt 1 INT8 / 2 INT16 / 3 INT4 (0 -> ERR_PARAM).  Works as per-tensor affine with C = 1.
//    15 GLNORM   statistics normalisation over rows (layer-norm / instance-norm / group-norm by choosing the row):
//                DIM = {R[31:16], N[15:0]} (N multiple of 4, <= 1024, R*N <= 8192), INT8 rows, A = in, C = out,
//                B = eps (variance units, bits[15:0]), BIAS = table of {M,B} word pairs, indexed by element
//                (CMD[8]=0, 2N words) or by row (CMD[8]=1, 2R words).  Integer pipeline per row:
//                  mean16 = round(16*mean); var_q8 = floor((N*sumsq - sum^2)*256 / N^2);
//                  s4 = max(isqrt(var_q8 + eps*256), 16); r = floor(2^20 / s4);
//                  d = 16*x - mean16; z = d*r   (normalised value in Q20)  ->  requant(z*M + B) as GNORM.
//    16 GTRANS   byte transpose of a ROWS x COLS INT8 matrix (CHW <-> HWC, K^T for attention):
//                DIM = {ROWS[31:16], COLS[15:0]}, out[c][r] = in[r][c], ROWS*COLS <= 8192.
//    0x1060 FEATURES bit3 = pooling/normalisation/transpose.  CAPS[31:16] = 22.
//  Stage 23 (softmax; attention = recipe of existing ops)
//    17 GSOFTMAX row-wise softmax, bit-exact and deterministic.  A = logits, C = probabilities (rows contiguous, row length
//                need not be a multiple of 4), DIM = {R[31:16], N[15:0]}: R rows of N elements, 1 <= N <= 1024.
//                Input  CMD[9:8]: 0 signed INT8, 1 signed INT16, 2 signed INT32 (e.g. raw GTENSOR accumulators); 3 -> ERR_PARAM.
//                Limits R*N <= 8192 (INT8) / 4096 (INT16) / 2048 (INT32).
//                Output CMD[12:11]: 1 = Q0.7 in INT8 (0..127), 2 = Q0.15 in INT16 (0..32767); others -> ERR_PARAM.
//                Both are non-negative so they feed GTENSOR / GMATMULW directly as signed operands.
//                The softmax is BASE 2 (fold log2(e) and the logit scale into QUANT): QUANT[15:0] = scale (unsigned),
//                QUANT[20:16] = shift.  Per row:
//                  mx  = max(x)                                   (signed compare, exact)
//                  k   = floor(((mx - x) * scale + (shift ? 2^(shift-1) : 0)) / 2^shift)   (exponent in units of 1/16, >= 0)
//                  e   = (k >= 272) ? 0 : LUT[k & 15] >> (k >> 4)     (17-bit; LUT[j] = round(65536 * 2^(-j/16)))
//                  sum = sum of e                                 (32-bit unsigned; max 1024 * 65536 = 2^26, cannot overflow)
//                  R   = floor(2^46 / sum)                        (sum >= 65536 always: the max element has e = 65536)
//                  p   = min(2^B - 1, (e * R + 2^(45-B)) >> (46-B)),  B = 7 (INT8) or 15 (INT16)   (round half up)
//                LUT: 65536 62757 60097 57549 55109 52773 50535 48393 46341 44376 42495 40693 38968 37316 35734 34219.
//                Underflow: e = 0 gives p = 0.  Equal logits give p = round(2^B / N) (saturated at 2^B-1, so N = 1 -> 127 / 32767).
//                scale = 0 makes every logit equal.  No divide-by-zero is possible.
//    Attention recipe (all existing ops, chained by the scheduler):  S = GTENSOR(Q, K) [K stored as rows, scale folded in requant]
//                -> P = GSOFTMAX(S) -> Vt = GTRANS(V) -> O = GTENSOR(P, Vt) (requant shift 7).  Needs D % 4 == 0 and N % 4 == 0.
//    0x1060 FEATURES bit4 = softmax.  CAPS[31:16] = 23.
//  Stage 24 (sparse AI: zero-skipping tensor engine)
//    18 GZMAP    builds a zero-word bitmap ("sparsity map") of a row-major matrix.  A = matrix, C = map,
//                DIM = {K[31:16], ROWS[15:0]}: ROWS rows of K elements (INT8, CMD[8]=1: INT16); a "word" is the 32-bit
//                scratchpad word (4 INT8 or 2 INT16 elements); kw = K/4 (K/2).  kw <= 256, ROWS*kw <= 2048 words.
//                Output per row: mw = ceil(kw/32) words; bit w (LSB first) = 1 iff word w of the row is NON-zero.
//                Unused high bits of the last map word are 0.  ROWS is limited only by ROWS*kw <= 2048.
//    0F GTENSOR + CMD[29] = SPARSE: identical result to dense GTENSOR, but K-steps (one word = 4 INT8 MACs per output
//                element) are skipped when they cannot contribute.  Needs the maps of BOTH operands:
//                AUX[15:0] = scratch word address of the map of A (M rows), AUX[31:16] = map of B (N rows),
//                row stride mw = ceil(kw/32) words.  For each MR x NCOL output tile the engine ORs the map words of the
//                tile's valid A rows and of its valid B rows, ANDs the two, and executes only the set steps.  A step with
//                every A word of the tile zero, or every B word of the tile zero, adds exactly 0 to every accumulator,
//                so the result is bit-identical to dense (including saturation).  CONTRACT: a map bit may be 1 for a zero
//                word (only slower) but must never be 0 for a non-zero word (that would change the result).
//                Limits: kw <= 256 (K <= 1024 INT8 / 512 INT16); CMD[27] (rounding/zero-point extension) allowed.
//                Cost per tile: ceil(kw/32)*2 + 2 cycles of map processing + number of active steps (dense: kw).
//    0x1064 PERF_SKIP  MAC operations skipped by sparse GTENSOR, counted in the same unit as PERF_MAC (MR*NCOL*lanes per
//                skipped step), so  PERF_MAC(sparse) + PERF_SKIP == PERF_MAC(dense)  for the same job.
//    0x1068 PERF_STEPS K-steps skipped (tile granularity).  FEATURES bit5 = sparse, CAPS[31:16] = 24.
//  Stage 25 (performance; every change is bit-identical to Stage 24 results, verified by the unchanged regression)
//    * ai_div is now RADIX-4 (2 quotient bits per cycle, W/2 cycles): GSOFTMAX / GLNORM / adaptive GPOOL dividers halve.
//    * ai_isqrt retires 2 iterations per cycle (8 cycles).
//    * GPOOL fixed-window average (mode 1) no longer divides per output: count = K*K is constant, so
//          q = (num * M) >> 32,  M = ceil(2^32 / (K*K)),  num = |sum| + count/2
//      is EXACTLY floor(num / count) for every K = 1..15 and every reachable sum (exhaustively proven: 159351 cases).
//      One divider run per job computes M.  Cost per output: count + 3 cycles (was count + 29).
//    Measured on the default configuration (MR=NCOL=NV=4); see the BENCH section of the Stage 25 testbench:
//      GPOOL avg 2x2/2 8x16x16 ....... 16914 -> see bench     GSOFTMAX 16x64 ... 3954 -> see bench
//      GLNORM 8x64 ................... 2010  -> see bench     GPOOL adaptive ... 15273 -> see bench
//    Known remaining limits (documented, not changed here):
//      * GTENSOR output writer retires 1 element/cycle, so small K (K=16: 20 % MAC utilisation) is writer bound; K=64: 79 %,
//        K=256: 94 %.  Fix needs parallel requant units (area trade-off) or a 4-wide INT8 writer.
//      * GTRANS and the softmax passes move 1 element/cycle.
//  MR is the parameter MR of phoenix_ai_engine (AI_MR on phoenixgpu_ai_top), 1..8.
//  NV is the parameter NV of phoenix_ai_engine (AI_NV on phoenixgpu_ai_top), 1..8.
//  NCOL is the parameter NCOL of phoenix_ai_engine (AI_NCOL on phoenixgpu_ai_top), 1..16.
//  Element packing: little endian, lane0 = bits[7:0].
// ============================================================================

// ---------------------------------------------------------------- SIMD lanes
// INT8 : 4 lanes per 32-bit word.  INT16 : 2 lanes per word.
module ai_simd_lanes (
    input  wire        prec,
    input  wire [31:0] a, b,
    input  wire        do_relu,
    output wire signed [32:0] dot,
    output wire [31:0] vadd_out,
    output wire [31:0] relu_out
);
    wire signed [7:0] a0=a[7:0],  a1=a[15:8], a2=a[23:16], a3=a[31:24];
    wire signed [7:0] b0=b[7:0],  b1=b[15:8], b2=b[23:16], b3=b[31:24];
    wire signed [15:0] p0=a0*b0, p1=a1*b1, p2=a2*b2, p3=a3*b3;
    wire signed [15:0] h0=a[15:0],  h1=a[31:16];
    wire signed [15:0] g0=b[15:0],  g1=b[31:16];
    wire signed [31:0] q0=h0*g0, q1=h1*g1;
    wire signed [32:0] dot8  = p0 + p1 + p2 + p3;
    wire signed [32:0] dot16 = q0 + q1;
    assign dot = prec ? dot16 : dot8;

    function [7:0] add_sat8; input [7:0] x, y; reg signed [8:0] s;
        begin
            s = $signed({x[7],x}) + $signed({y[7],y});
            if (s > 9'sd127) add_sat8 = 8'h7F;
            else if (s < -9'sd128) add_sat8 = 8'h80;
            else add_sat8 = s[7:0];
        end
    endfunction
    function [15:0] add_sat16; input [15:0] x, y; reg signed [16:0] s;
        begin
            s = $signed({x[15],x}) + $signed({y[15],y});
            if (s > 17'sd32767) add_sat16 = 16'h7FFF;
            else if (s < -17'sd32768) add_sat16 = 16'h8000;
            else add_sat16 = s[15:0];
        end
    endfunction
    function [31:0] relu_vec; input p; input [31:0] w;
        begin
            if (p) relu_vec = {w[31] ? 16'd0 : w[31:16], w[15] ? 16'd0 : w[15:0]};
            else   relu_vec = {w[31] ? 8'd0 : w[31:24], w[23] ? 8'd0 : w[23:16],
                               w[15] ? 8'd0 : w[15:8],  w[7]  ? 8'd0 : w[7:0]};
        end
    endfunction

    wire [31:0] s8  = {add_sat8(a[31:24],b[31:24]), add_sat8(a[23:16],b[23:16]),
                       add_sat8(a[15:8], b[15:8]),  add_sat8(a[7:0],  b[7:0])};
    wire [31:0] s16 = {add_sat16(a[31:16],b[31:16]), add_sat16(a[15:0],b[15:0])};
    wire [31:0] vs  = prec ? s16 : s8;
    assign vadd_out = do_relu ? relu_vec(prec, vs) : vs;
    assign relu_out = relu_vec(prec, a);
endmodule

// ------------------------------------------------- Stage 13: one MAC-array column
//  prec 0: 4 INT8 products summed (4 MACs)   prec 1: 2 INT16 products summed
module ai_dot_lane (
    input  wire prec, input wire [31:0] a, b,
    output wire signed [32:0] dot
);
    wire signed [15:0] p0 = $signed(a[7:0])   * $signed(b[7:0]);
    wire signed [15:0] p1 = $signed(a[15:8])  * $signed(b[15:8]);
    wire signed [15:0] p2 = $signed(a[23:16]) * $signed(b[23:16]);
    wire signed [15:0] p3 = $signed(a[31:24]) * $signed(b[31:24]);
    wire signed [31:0] q0 = $signed(a[15:0])  * $signed(b[15:0]);
    wire signed [31:0] q1 = $signed(a[31:16]) * $signed(b[31:16]);
    wire signed [32:0] d8  = p0 + p1 + p2 + p3;
    wire signed [32:0] d16 = q0 + q1;
    assign dot = prec ? d16 : d8;
endmodule

// ------------------------------------------------- Stage 14: one SIMD word (4xINT8 | 2xINT16)
//  op 0 add 1 sub 2 mul(>>shift, rounded) 3 max 4 min 5 copy; saturating; optional ReLU
module ai_vec_word (
    input  wire prec, input wire [2:0] op, input wire relu, input wire [4:0] shift,
    input  wire [15:0] clo, input wire [15:0] chi,
    input  wire [31:0] a, b, output wire [31:0] y
);
    function [15:0] lane; input p; input [2:0] o; input r; input [4:0] sh; input [15:0] xa, xb; input [15:0] cl, ch;
        reg signed [39:0] x, z, t; reg signed [39:0] lo, hi;
        begin
            if (p) begin x = $signed(xa); z = $signed(xb); lo = -40'sd32768; hi = 40'sd32767; end
            else   begin x = $signed(xa[7:0]); z = $signed(xb[7:0]); lo = -40'sd128; hi = 40'sd127; end
            case (o)
                3'd0: t = x + z;
                3'd1: t = x - z;
                3'd2: begin t = x * z; if (sh != 5'd0) t = (t + (40'sd1 <<< (sh - 5'd1))) >>> sh; end
                3'd3: t = (x > z) ? x : z;
                3'd4: t = (x < z) ? x : z;
                3'd6: t = (x < 0) ? (x >>> sh) : x;                       // leaky ReLU, slope 2^-sh
                3'd7: begin t = x; if (t < $signed(cl)) t = $signed(cl); if (t > $signed(ch)) t = $signed(ch); end  // clamp
                default: t = x;
            endcase
            if (r && t < 0) t = 40'sd0;
            if (t > hi) t = hi; else if (t < lo) t = lo;
            lane = t[15:0];
        end
    endfunction
    wire [15:0] l0 = lane(prec, op, relu, shift, prec ? a[15:0]  : {8'd0, a[7:0]},   prec ? b[15:0]  : {8'd0, b[7:0]}, clo, chi);
    wire [15:0] l1 = lane(prec, op, relu, shift, prec ? a[31:16] : {8'd0, a[15:8]},  prec ? b[31:16] : {8'd0, b[15:8]}, clo, chi);
    wire [15:0] l2 = lane(1'b0, op, relu, shift, {8'd0, a[23:16]}, {8'd0, b[23:16]}, clo, chi);
    wire [15:0] l3 = lane(1'b0, op, relu, shift, {8'd0, a[31:24]}, {8'd0, b[31:24]}, clo, chi);
    assign y = prec ? {l1, l0} : {l3[7:0], l2[7:0], l1[7:0], l0[7:0]};
endmodule

// ------------------------------------------------- Stage 17: scheduler helpers
//  A "range bundle" is 6 ranges of 26 bits {end[12:0], start[12:0]}, word addresses, half open,
//  empty = 0.  Index 0..3 = reads, 4..5 = writes.  Over-long ranges are widened to the whole RAM.
module ai_job_ranges (
    input  wire [255:0] d,                    // {aux,quant,dim,bias,c,b,a,cmd}
    output reg  [155:0] rg, output reg bar, output reg isdma
);
    function [25:0] mk; input [31:0] st; input [31:0] len; reg [31:0] e;
        begin
            if (len == 32'd0) mk = 26'd0;
            else begin
                e = {21'd0, st[10:0]} + len;
                if (e > 32'd2048) mk = {13'd2048, 13'd0};
                else mk = {e[12:0], 2'b00, st[10:0]};
            end
        end
    endfunction
    function [31:0] nw; input [31:0] e; input [1:0] f;
        begin nw = (f == 2'd1) ? ((e + 32'd3) >> 2) : (f == 2'd2) ? ((e + 32'd1) >> 1) : (f == 2'd3) ? ((e + 32'd7) >> 3) : e; end
    endfunction
    wire [31:0] cmd = d[31:0], a = d[63:32], b = d[95:64], c = d[127:96], bias = d[159:128],
                dim = d[191:160], aux = d[255:224];
    wire [7:0] op = cmd[7:0];
    wire prec = cmd[8], ub = cmd[10]; wire [1:0] fmt = cmd[12:11];
    wire [31:0] n   = {16'd0, dim[15:0]};
    wire [31:0] kel = {16'd0, dim[31:16]};
    wire [31:0] kw  = prec ? (kel >> 1) : (kel >> 2);
    wire [31:0] Mm  = {24'd0, dim[7:0]};
    wire [31:0] Nn  = {24'd0, dim[15:8]};
    wire [31:0] Cc  = {24'd0, dim[23:16]};
    wire [31:0] Oc  = {24'd0, dim[31:24]};
    wire [31:0] stride = (dim[31:16] == 16'd0) ? 32'd1 : kel;
    wire [31:0] hw  = Mm * Nn;                 // H*W for conv/pool (H=dim[7:0], W=dim[15:8])
    always @(*) begin
        rg = 156'd0; bar = cmd[18]; isdma = 1'b0;
        case (op)
            8'h01: begin isdma = 1'b1; rg[4*26 +: 26] = mk(c, n); end
            8'h02: begin isdma = 1'b1; rg[0*26 +: 26] = mk(a, n); end
            8'h03: begin rg[0*26 +: 26] = mk(a, n); rg[1*26 +: 26] = mk(b, n); rg[4*26 +: 26] = mk(c, n); end
            8'h04: begin rg[0*26 +: 26] = mk(a, n); rg[4*26 +: 26] = mk(c, n); end
            8'h05: begin rg[0*26 +: 26] = mk(a, kw); rg[1*26 +: 26] = mk(b, kw);
                         rg[2*26 +: 26] = mk(bias, ub ? 32'd1 : 32'd0); rg[4*26 +: 26] = mk(c, nw(32'd1, fmt)); end
            8'h06, 8'h0D, 8'h0F: begin
                         rg[0*26 +: 26] = mk(a, Mm * kw); rg[1*26 +: 26] = mk(b, Nn * kw);
                         rg[2*26 +: 26] = mk(bias, ub ? Nn : 32'd0); rg[4*26 +: 26] = mk(c, nw(Mm * Nn, fmt));
                         if (op == 8'h0F && cmd[29]) begin    // sparse maps: one conservative range covering both
                             rg[3*26 +: 26] = mk((aux[15:0] < aux[31:16]) ? {16'd0, aux[15:0]} : {16'd0, aux[31:16]},
                                 (({16'd0, aux[15:0]} + Mm * ((kw + 32'd31) >> 5)) > ({16'd0, aux[31:16]} + Nn * ((kw + 32'd31) >> 5)) ?
                                   ({16'd0, aux[15:0]} + Mm * ((kw + 32'd31) >> 5)) : ({16'd0, aux[31:16]} + Nn * ((kw + 32'd31) >> 5)))
                                 - ((aux[15:0] < aux[31:16]) ? {16'd0, aux[15:0]} : {16'd0, aux[31:16]}));
                         end end
            8'h18: begin rg[0*26 +: 26] = mk(a, n * kw); rg[4*26 +: 26] = mk(c, n * ((kw + 32'd31) >> 5)); end
            8'h07, 8'h11: begin rg[0*26 +: 26] = mk(a, n); rg[2*26 +: 26] = mk(bias, ub ? n : 32'd0);
                         rg[4*26 +: 26] = mk(c, nw(n, fmt)); end
            8'h12: begin rg[0*26 +: 26] = mk(a, n); rg[4*26 +: 26] = mk(c, n << 1); end
            8'h08: begin rg[0*26 +: 26] = mk(a, (n - 32'd1) * stride + 32'd1); rg[4*26 +: 26] = mk(c, nw(n, 2'd1)); end
            8'h09: begin rg[0*26 +: 26] = mk(a, (Cc * hw + 32'd3) >> 2);
                         rg[1*26 +: 26] = mk(b, (Oc * (cmd[20] ? 32'd1 : Cc) * 32'd9 + 32'd3) >> 2);
                         rg[2*26 +: 26] = mk(bias, Oc);
                         rg[4*26 +: 26] = mk(c, (Oc * hw + 32'd3) >> 2);
                         if (Cc > 32'd1 && !cmd[20]) begin rg[3*26 +: 26] = mk(aux, hw); rg[5*26 +: 26] = mk(aux, hw); end end
            8'h0A: begin rg[0*26 +: 26] = mk(a, (Cc * hw + 32'd3) >> 2);
                         rg[4*26 +: 26] = mk(c, (Cc * {1'b0, Mm[31:1]} * {1'b0, Nn[31:1]} + 32'd3) >> 2); end
            8'h0C: begin rg[0*26 +: 26] = mk(a, prec ? n : ((n + 32'd3) >> 2)); rg[4*26 +: 26] = mk(c, 32'd2); end
            8'h0E: begin rg[0*26 +: 26] = mk(a, n); rg[1*26 +: 26] = mk(b, n); rg[4*26 +: 26] = mk(c, n); end
            8'h13: begin rg[0*26 +: 26] = mk(a, (Cc * hw + 32'd3) >> 2);
                         rg[4*26 +: 26] = mk(c, (Cc * (cmd[21] ? ({24'd0, aux[15:8]} * {24'd0, aux[23:16]}) : hw) + 32'd3) >> 2); end
            8'h14: begin rg[0*26 +: 26] = mk(a, prec ? (n * kel) : ((n * kel + 32'd3) >> 2));
                         rg[1*26 +: 26] = mk(bias, kel << 1);
                         rg[4*26 +: 26] = mk(c, nw(n * kel, fmt)); end
            8'h15: begin rg[0*26 +: 26] = mk(a, (n * kel + 32'd3) >> 2);
                         rg[1*26 +: 26] = mk(bias, (prec ? kel : n) << 1);
                         rg[4*26 +: 26] = mk(c, nw(n * kel, fmt)); end
            8'h16: begin rg[0*26 +: 26] = mk(a, (n * kel + 32'd3) >> 2); rg[4*26 +: 26] = mk(c, (n * kel + 32'd3) >> 2); end
            8'h17: begin rg[0*26 +: 26] = mk(a, (cmd[9:8] == 2'd0) ? ((n * kel + 32'd3) >> 2) : (cmd[9:8] == 2'd1) ? ((n * kel + 32'd1) >> 1) : (n * kel));
                         rg[4*26 +: 26] = mk(c, nw(n * kel, fmt)); end
            8'h0B, 8'h10: bar = 1'b1;
            default: ;
        endcase
    end
endmodule

module ai_range_ovl (input wire [25:0] p, input wire [25:0] q, output wire o);
    assign o = (p[25:13] > p[12:0]) && (q[25:13] > q[12:0]) && (p[12:0] < q[25:13]) && (q[12:0] < p[25:13]);
endmodule

//  y (younger) must not pass x (older): RAW, WAR or WAW overlap, or both are DMA jobs
module ai_job_conflict (input wire [155:0] y, input wire ydma, input wire [155:0] x, input wire xdma, output wire c);
    wire [5:0] ov [0:5];       // y range i (0..5) against x range j: only read/write pairs that matter
    wire [35:0] m;
    genvar i, j;
    generate for (i = 0; i < 6; i = i + 1) begin : gy
        for (j = 0; j < 6; j = j + 1) begin : gx
            wire o;
            ai_range_ovl u (.p(y[i*26 +: 26]), .q(x[j*26 +: 26]), .o(o));
            // conflict unless both are reads (indices 0..3 are reads, 4..5 writes)
            assign m[i*6 + j] = o && !(i < 4 && j < 4);
        end
    end endgenerate
    assign c = (|m) || (ydma && xdma);
endmodule

//  does a job (range bundle) collide with the running / pending async DMA?
//  DMA load writes scratch -> conflicts with any access; DMA store reads scratch -> conflicts with writes
module ai_dma_haz (
    input wire [155:0] rg, input wire is_dma_job,
    input wire run_v, input wire run_st, input wire [25:0] run_r,
    input wire pend_v, input wire pend_st, input wire [25:0] pend_r,
    output wire hz
);
    wire [5:0] orun, opend;
    genvar i;
    generate for (i = 0; i < 6; i = i + 1) begin : g
        wire o1, o2;
        ai_range_ovl u1 (.p(rg[i*26 +: 26]), .q(run_r),  .o(o1));
        ai_range_ovl u2 (.p(rg[i*26 +: 26]), .q(pend_r), .o(o2));
        assign orun[i]  = o1 && (run_st  ? (i >= 4) : 1'b1);
        assign opend[i] = o2 && (pend_st ? (i >= 4) : 1'b1);
    end endgenerate
    assign hz = !is_dma_job && ((run_v && (|orun)) || (pend_v && (|opend)));
endmodule

// ----------------------------------------------------------------- requantiser
//  v = acc (+ bias);  [act==2: leaky on v (v<0 -> v >>> lsh)]
//  fmt 0: raw INT32 (relu optional, no scaling)
//  fmt 1/2/3: q = round(v*scale >> shift) by rmode, relu, + zp, optional clamp (act 3/4),
//             saturate to INT8 / INT16 / INT4.
//  rmode 0 half-up (Stage 18 behaviour)  1 floor  2 half-away-from-zero  3 half-to-even
//  act   0 none  1 relu  2 leaky(2^-lsh)  3 clamp[clo,chi]  4 relu6-style clamp[0,chi]
module ai_requant (
    input  wire signed [31:0] acc, bias,
    input  wire        use_bias,
    input  wire signed [15:0] scale,
    input  wire [4:0]  shift,
    input  wire        relu,
    input  wire [1:0]  fmt,
    input  wire [2:0]  act, input wire [4:0] lsh,
    input  wire signed [15:0] clo, input wire signed [15:0] chi,
    input  wire [1:0]  rmode, input wire signed [7:0] zp,
    input  wire signed [31:0] pbias,          // Stage 22: bias added in the product domain (0 for all older ops)
    output reg  signed [31:0] result
);
    reg signed [33:0] v;
    reg signed [49:0] prod, half, q, rem, t, lo, hi;
    always @(*) begin
        v = acc;
        if (use_bias) v = v + bias;
        if (act == 3'd2 && v < 0) v = v >>> lsh;
        prod = v * scale + pbias;
        half = (shift == 5'd0) ? 50'sd0 : (50'sd1 <<< (shift - 5'd1));
        rem = 50'sd0;
        case (rmode)
            2'd0:    q = (prod + half) >>> shift;
            2'd1:    q = prod >>> shift;
            2'd2:    q = (prod < 0) ? -((-prod + half) >>> shift) : ((prod + half) >>> shift);
            default: begin
                q   = prod >>> shift;
                rem = prod - (q <<< shift);
                if (shift != 5'd0 && (rem > half || (rem == half && q[0]))) q = q + 50'sd1;
            end
        endcase
        if (fmt != 2'd0) t = q; else t = v;
        if ((relu || act == 3'd1) && t < 0) t = 50'sd0;
        if (fmt != 2'd0) t = t + zp;
        if (act == 3'd3 || act == 3'd4) begin
            lo = (act == 3'd4) ? 50'sd0 : clo; hi = chi;
            if (t < lo) t = lo;
            if (t > hi) t = hi;
        end
        case (fmt)
            2'd1:    result = (t > 50'sd127)   ? 32'sd127   : (t < -50'sd128)   ? -32'sd128   : t[31:0];
            2'd2:    result = (t > 50'sd32767) ? 32'sd32767 : (t < -50'sd32768) ? -32'sd32768 : t[31:0];
            2'd3:    result = (t > 50'sd7)     ? 32'sd7     : (t < -50'sd8)     ? -32'sd8     : t[31:0];
            default: result = (t > 50'sd2147483647) ? 32'sh7FFFFFFF :
                              (t < -50'sd2147483648) ? 32'sh80000000 : t[31:0];
        endcase
    end
endmodule

// ------------------------------------------------------------- local scratchpad
//  One bank: 1 byte-strobed write port, NR synchronous read ports (replicated copies).
module ai_sp_bank #(parameter IW = 8, parameter NR = 9) (
    input  wire clk,
    input  wire we, input wire [IW-1:0] widx, input wire [31:0] wdata, input wire [3:0] wstrb,
    input  wire [NR*IW-1:0] ridx, output reg [NR*32-1:0] rdat
);
    reg [31:0] m [0:(1<<IW)-1];
    reg [31:0] t;
    integer i, p, bb;
    initial for (i = 0; i < (1<<IW); i = i + 1) m[i] = 32'd0;
    always @(posedge clk) begin
        if (we) begin
            t = m[widx];
            for (bb = 0; bb < 4; bb = bb + 1) if (wstrb[bb]) t[bb*8 +: 8] = wdata[bb*8 +: 8];
            m[widx] <= t;
        end
        for (p = 0; p < NR; p = p + 1) rdat[p*32 +: 32] <= m[ridx[p*IW +: IW]];
    end
endmodule

//  Banked scratchpad: NB interleaved banks, 5 classic read ports + NW wide read ports.
//  Writers: engine/host (we), vector (we_v, NV consecutive words), tensor (we_t, byte strobe)
//  - these are never active together - and the DMA (we_d) which is queued in a 4-entry FIFO
//  and committed to its bank whenever compute is not writing that bank in the same cycle.
module ai_scratchpad #(parameter AW = 11, parameter NW = 4, parameter NV = 4,
                       parameter NB = 8, parameter LB = 3) (
    input  wire clk, input wire rst_n,
    input  wire we, input wire [AW-1:0] waddr, input wire [31:0] wdata,
    input  wire we_d, input wire [AW-1:0] waddr_d, input wire [31:0] wdata_d,
    input  wire [AW-1:0] raddr0, output reg [31:0] rdata0,
    input  wire [AW-1:0] raddr1, output reg [31:0] rdata1,
    input  wire [AW-1:0] raddr2, output reg [31:0] rdata2,
    input  wire [AW-1:0] raddr3, output reg [31:0] rdata3,
    input  wire [AW-1:0] raddr4, output reg [31:0] rdata4,
    input  wire [NW*AW-1:0] raddr_w, output reg [NW*32-1:0] rdata_w,
    input  wire we_v, input wire [AW-1:0] waddr_v, input wire [NV*32-1:0] wdata_v, input wire [NV-1:0] wmask_v,
    input  wire we_t, input wire [AW-1:0] waddr_t, input wire [31:0] wdata_t, input wire [3:0] wstrb_t,
    output wire dma_stall, output wire dma_wpend, output reg [31:0] bconf_cnt
);
    localparam IW = AW - LB;
    localparam NR = 5 + NW;
    // ---------------- read side: every bank answers every port, the registered low bits pick the bank
    wire [NR*AW-1:0] ra_all = {raddr_w, raddr4, raddr3, raddr2, raddr1, raddr0};
    wire [NR*IW-1:0] ridx_all;
    reg  [NR*LB-1:0] rsel;
    wire [NB*NR*32-1:0] bo;
    wire [NR*32-1:0] rd_all;
    genvar gp, gb;
    generate for (gp = 0; gp < NR; gp = gp + 1) begin : g_rp
        assign ridx_all[gp*IW +: IW] = ra_all[gp*AW + LB +: IW];
        wire [LB-1:0] sl = rsel[gp*LB +: LB];
        assign rd_all[gp*32 +: 32] = bo[(sl*NR + gp)*32 +: 32];
    end endgenerate
    integer q;
    always @(posedge clk) for (q = 0; q < NR; q = q + 1) rsel[q*LB +: LB] <= ra_all[q*AW +: LB];
    always @(*) begin
        rdata0 = rd_all[0*32 +: 32]; rdata1 = rd_all[1*32 +: 32]; rdata2 = rd_all[2*32 +: 32];
        rdata3 = rd_all[3*32 +: 32]; rdata4 = rd_all[4*32 +: 32];
        rdata_w = rd_all[NR*32-1 : 5*32];
    end
    // ---------------- DMA write FIFO
    reg [AW-1:0] fa [0:3];
    reg [31:0]   fd [0:3];
    reg [1:0]    fw, fr;
    reg [2:0]    fcnt;
    assign dma_stall = (fcnt >= 3'd2);
    assign dma_wpend = (fcnt != 3'd0);
    // ---------------- write side: one write per bank per cycle
    reg [NB-1:0]    bwe;
    reg [NB*IW-1:0] bidx;
    reg [NB*32-1:0] bdat;
    reg [NB*4-1:0]  bstr;
    reg             fire;
    reg [AW-1:0]    wk, fh;
    integer b, k;
    always @(*) begin
        bwe = {NB{1'b0}}; bidx = {NB*IW{1'b0}}; bdat = {NB*32{1'b0}}; bstr = {NB*4{1'b0}}; fire = 1'b0;
        b = 0; wk = {AW{1'b0}}; fh = {AW{1'b0}};
        if (we) begin
            b = waddr[LB-1:0]; bwe[b] = 1'b1; bidx[b*IW +: IW] = waddr[AW-1:LB];
            bdat[b*32 +: 32] = wdata; bstr[b*4 +: 4] = 4'hF;
        end
        for (k = 0; k < NV; k = k + 1) if (we_v && wmask_v[k]) begin
            wk = waddr_v + k; b = wk[LB-1:0]; bwe[b] = 1'b1; bidx[b*IW +: IW] = wk[AW-1:LB];
            bdat[b*32 +: 32] = wdata_v[k*32 +: 32]; bstr[b*4 +: 4] = 4'hF;
        end
        if (we_t) begin
            b = waddr_t[LB-1:0]; bwe[b] = 1'b1; bidx[b*IW +: IW] = waddr_t[AW-1:LB];
            bdat[b*32 +: 32] = wdata_t; bstr[b*4 +: 4] = wstrb_t;
        end
        if (fcnt != 3'd0) begin
            fh = fa[fr]; b = fh[LB-1:0];
            if (!bwe[b]) begin
                fire = 1'b1; bwe[b] = 1'b1; bidx[b*IW +: IW] = fh[AW-1:LB];
                bdat[b*32 +: 32] = fd[fr]; bstr[b*4 +: 4] = 4'hF;
            end
        end
    end
    generate for (gb = 0; gb < NB; gb = gb + 1) begin : g_bank
        ai_sp_bank #(.IW(IW), .NR(NR)) u_bank (.clk(clk),
            .we(bwe[gb]), .widx(bidx[gb*IW +: IW]), .wdata(bdat[gb*32 +: 32]), .wstrb(bstr[gb*4 +: 4]),
            .ridx(ridx_all), .rdat(bo[gb*NR*32 +: NR*32]));
    end endgenerate
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin fw <= 2'd0; fr <= 2'd0; fcnt <= 3'd0; end
        else begin
            if (we_d) begin fa[fw] <= waddr_d; fd[fw] <= wdata_d; fw <= fw + 2'd1; end
            if (fire) fr <= fr + 2'd1;
            fcnt <= fcnt + (we_d ? 3'd1 : 3'd0) - (fire ? 3'd1 : 3'd0);
        end
    end
    initial bconf_cnt = 32'd0;
    always @(posedge clk) if (fcnt != 3'd0 && !fire) bconf_cnt <= bconf_cnt + 32'd1;
endmodule

// ----------------------------------------------------------------- output packer
//  Collects 1 element per `en` and writes a full word when its lanes are full
//  (or on `last`). fmt: 0 = INT32, 1 = INT8, 2 = INT16.
module ai_packer (
    input  wire clk, input wire rst_n, input wire clear,
    input  wire en, input wire [31:0] data, input wire [1:0] fmt, input wire last,
    input  wire [10:0] base,
    output wire we, output wire [10:0] waddr, output wire [31:0] wdata
);
    reg [16:0] idx;
    reg [31:0] pk;
    reg [31:0] nw; reg full; reg [10:0] wa;
    always @(*) begin
        nw = data; full = 1'b1; wa = base + idx[10:0];
        case (fmt)
        2'd1: begin
            full = (idx[1:0] == 2'd3);
            wa   = base + idx[12:2];
            case (idx[1:0])
                2'd0: nw = {24'd0, data[7:0]};
                2'd1: nw = {16'd0, data[7:0], pk[7:0]};
                2'd2: nw = {8'd0,  data[7:0], pk[15:0]};
                default: nw = {data[7:0], pk[23:0]};
            endcase
        end
        2'd2: begin
            full = idx[0];
            wa   = base + idx[11:1];
            nw   = idx[0] ? {data[15:0], pk[15:0]} : {16'd0, data[15:0]};
        end
        2'd3: begin                                   // INT4: 8 nibbles per word
            full = (idx[2:0] == 3'd7);
            wa   = base + idx[13:3];
            nw   = ((idx[2:0] == 3'd0) ? 32'd0 : pk) | ({28'd0, data[3:0]} << {idx[2:0], 2'b00});
        end
        default: ;
        endcase
    end
    assign we = en && (full || last);
    assign waddr = wa;
    assign wdata = nw;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin idx <= 17'd0; pk <= 32'd0; end
        else if (clear) begin idx <= 17'd0; pk <= 32'd0; end
        else if (en) begin pk <= nw; idx <= idx + 17'd1; end
    end
endmodule

// ----------------------------------------------------------- DMA + AXI4 master
//  Scratch <-> external memory. Bursts of up to 16 beats, never crossing a
//  4 KB boundary. Loads run at 1 beat/cycle, stores at 1 beat per 2 cycles.
module ai_dma_axi (
    input  wire clk, input wire rst_n, input wire wr_stall,
    input  wire start, input wire dir,            // dir 0 = load, 1 = store
    input  wire [31:0] ext_addr, input wire [10:0] sp_addr, input wire [15:0] nwords,
    output wire busy, output reg done, output reg err,
    output reg  sp_we, output reg [10:0] sp_waddr, output reg [31:0] sp_wdata,
    output reg  [10:0] sp_raddr, input wire [31:0] sp_rdata,
    output reg  [31:0] m_axi_awaddr, output reg [7:0] m_axi_awlen,
    output wire [2:0]  m_axi_awsize, output wire [1:0] m_axi_awburst,
    output reg  m_axi_awvalid, input wire m_axi_awready,
    output wire [31:0] m_axi_wdata, output wire [3:0] m_axi_wstrb,
    output wire m_axi_wlast, output reg m_axi_wvalid, input wire m_axi_wready,
    input  wire [1:0] m_axi_bresp, input wire m_axi_bvalid, output reg m_axi_bready,
    output reg  [31:0] m_axi_araddr, output reg [7:0] m_axi_arlen,
    output wire [2:0]  m_axi_arsize, output wire [1:0] m_axi_arburst,
    output reg  m_axi_arvalid, input wire m_axi_arready,
    input  wire [31:0] m_axi_rdata, input wire [1:0] m_axi_rresp,
    input  wire m_axi_rlast, input wire m_axi_rvalid, output wire m_axi_rready
);
    reg rready_q;
    assign m_axi_rready = rready_q & ~wr_stall;   // hold off the R channel while the scratch write FIFO is filling
    assign m_axi_awsize = 3'd2; assign m_axi_arsize = 3'd2;
    assign m_axi_awburst = 2'b01; assign m_axi_arburst = 2'b01;
    assign m_axi_wstrb = 4'hF;

    localparam S_IDLE=4'd0, S_LD_AR=4'd1, S_LD_R=4'd2,
               S_ST_AW=4'd3, S_ST_RD=4'd4, S_ST_W=4'd5, S_ST_B=4'd6, S_DONE=4'd7;
    reg [3:0]  state;
    reg [31:0] ext; reg [10:0] spa; reg [15:0] remaining; reg [4:0] beat; reg rerr;
    reg [7:0]  cur_len;      // beats-1 of current burst
    assign busy = (state != S_IDLE);

    // beats for the next burst: min(remaining, 16, words left in 4 KB page)
    wire [12:0] page_words = (13'd4096 - {1'b0, ext[11:0]}) >> 2;
    wire [15:0] cap16  = (remaining > 16'd16) ? 16'd16 : remaining;
    wire [15:0] nbeats = (cap16 > {3'd0, page_words}) ? {3'd0, page_words} : cap16;

    assign m_axi_wdata = sp_rdata;
    assign m_axi_wlast = (beat[4:0] == cur_len[4:0]);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; done<=0; err<=0; sp_we<=0; sp_waddr<=0; sp_wdata<=0; sp_raddr<=0;
            m_axi_awaddr<=0; m_axi_awlen<=0; m_axi_awvalid<=0; m_axi_wvalid<=0; m_axi_bready<=0;
            m_axi_araddr<=0; m_axi_arlen<=0; m_axi_arvalid<=0; rready_q<=0;
            ext<=0; spa<=0; remaining<=0; beat<=0; cur_len<=0; rerr<=0;
        end else begin
            done <= 1'b0; err <= 1'b0; sp_we <= 1'b0;
            case (state)
            S_IDLE: if (start) begin
                ext <= ext_addr; spa <= sp_addr; remaining <= nwords;
                state <= dir ? S_ST_AW : S_LD_AR;
            end
            // ------------------------------------------------------ load
            S_LD_AR: begin
                m_axi_araddr <= ext; m_axi_arlen <= nbeats[7:0] - 8'd1;
                cur_len <= nbeats[7:0] - 8'd1;
                m_axi_arvalid <= 1'b1;
                if (m_axi_arvalid && m_axi_arready) begin
                    m_axi_arvalid <= 1'b0; rready_q <= 1'b1; state <= S_LD_R;
                end
            end
            S_LD_R: if (m_axi_rvalid && m_axi_rready) begin
                // an error response must not abort mid-burst: keep draining until RLAST (AXI rule)
                sp_we <= !(rerr || m_axi_rresp[1]); sp_waddr <= spa; sp_wdata <= m_axi_rdata;
                spa <= spa + 11'd1; ext <= ext + 32'd4; remaining <= remaining - 16'd1;
                if (m_axi_rresp[1]) rerr <= 1'b1;
                if (m_axi_rlast) begin
                    rready_q <= 1'b0;
                    if (rerr || m_axi_rresp[1]) begin err <= 1'b1; rerr <= 1'b0; state <= S_IDLE; end
                    else state <= (remaining == 16'd1) ? S_DONE : S_LD_AR;
                end
            end
            // ------------------------------------------------------ store
            S_ST_AW: begin
                m_axi_awaddr <= ext; m_axi_awlen <= nbeats[7:0] - 8'd1;
                cur_len <= nbeats[7:0] - 8'd1; beat <= 5'd0;
                m_axi_awvalid <= 1'b1;
                if (m_axi_awvalid && m_axi_awready) begin
                    m_axi_awvalid <= 1'b0; state <= S_ST_RD;
                end
            end
            S_ST_RD: begin sp_raddr <= spa; state <= S_ST_W; end  // data valid in S_ST_W
            S_ST_W: begin
                m_axi_wvalid <= 1'b1;
                if (m_axi_wvalid && m_axi_wready) begin
                    m_axi_wvalid <= 1'b0;
                    spa <= spa + 11'd1; ext <= ext + 32'd4; remaining <= remaining - 16'd1;
                    beat <= beat + 5'd1;
                    if (m_axi_wlast) begin m_axi_bready <= 1'b1; state <= S_ST_B; end
                    else state <= S_ST_RD;
                end
            end
            S_ST_B: if (m_axi_bvalid && m_axi_bready) begin
                m_axi_bready <= 1'b0;
                if (m_axi_bresp[1]) begin err <= 1'b1; state <= S_IDLE; end
                else state <= (remaining == 16'd0) ? S_DONE : S_ST_AW;
            end
            S_DONE: begin done <= 1'b1; state <= S_IDLE; end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule

// ============================================================================
//  AI engine: registers, 4-deep job queue, sequencer, datapath, IRQ
// ============================================================================

// ------------------------------------------------- Stage 22: sequential restoring divider (W cycles)
module ai_div #(parameter W = 24) (       // radix-4 restoring divider: 2 quotient bits per cycle, W/2 cycles (W even)
    input  wire clk, input wire rst_n, input wire start,
    input  wire [W-1:0] num, input wire [W-1:0] den,
    output reg busy, output reg done, output wire [W-1:0] quo
);
    reg [W-1:0] q, d; reg [W:0] r; reg [7:0] cnt;
    wire [W:0] t1  = {r[W-1:0], q[W-1]};
    wire       ge1 = (t1 >= {1'b0, d});
    wire [W:0] r1  = ge1 ? (t1 - {1'b0, d}) : t1;
    wire [W:0] t2  = {r1[W-1:0], q[W-2]};
    wire       ge2 = (t2 >= {1'b0, d});
    wire [W:0] r2  = ge2 ? (t2 - {1'b0, d}) : t2;
    assign quo = q;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin q <= 0; d <= 0; r <= 0; cnt <= 0; busy <= 1'b0; done <= 1'b0; end
        else begin
            done <= 1'b0;
            if (start) begin q <= num; d <= den; r <= {(W+1){1'b0}}; cnt <= W; busy <= 1'b1; end
            else if (busy) begin
                r <= r2;
                q <= {q[W-3:0], ge1, ge2};
                cnt <= cnt - 8'd2;
                if (cnt == 8'd2) begin busy <= 1'b0; done <= 1'b1; end
            end
        end
    end
endmodule

// ------------------------------------------------- Stage 22: sequential integer square root (16 cycles)
module ai_isqrt (                         // integer square root, 2 iterations per cycle (8 cycles)
    input  wire clk, input wire rst_n, input wire start, input wire [31:0] x,
    output reg busy, output reg done, output wire [15:0] root
);
    reg [31:0] n, res, bt;
    reg [31:0] n1, r1, n2, r2, b2;
    always @(*) begin
        if (n >= res + bt) begin n1 = n - (res + bt); r1 = (res >> 1) + bt; end
        else begin n1 = n; r1 = res >> 1; end
        b2 = bt >> 2;
        if (n1 >= r1 + b2) begin n2 = n1 - (r1 + b2); r2 = (r1 >> 1) + b2; end
        else begin n2 = n1; r2 = r1 >> 1; end
    end
    assign root = res[15:0];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin n <= 0; res <= 0; bt <= 0; busy <= 1'b0; done <= 1'b0; end
        else begin
            done <= 1'b0;
            if (start) begin n <= x; res <= 32'd0; bt <= 32'h4000_0000; busy <= 1'b1; end
            else if (busy) begin
                n <= n2; res <= r2; bt <= bt >> 4;
                if (bt == 32'd4) begin busy <= 1'b0; done <= 1'b1; end
            end
        end
    end
endmodule

module phoenix_ai_engine #(parameter NCOL = 4, parameter NV = 4, parameter MR = 4, parameter NB = 8) (
    input  wire clk, input wire rst_n,
    input  wire host_valid, output wire host_ready,
    input  wire [15:0] host_addr, input wire [31:0] host_data,
    input  wire host_rd_req, input wire [15:0] host_rd_addr,
    output wire host_rd_valid, output wire [31:0] host_rd_data,
    output wire irq,
    output wire [31:0] m_axi_awaddr, output wire [7:0] m_axi_awlen,
    output wire [2:0]  m_axi_awsize, output wire [1:0] m_axi_awburst,
    output wire m_axi_awvalid, input wire m_axi_awready,
    output wire [31:0] m_axi_wdata, output wire [3:0] m_axi_wstrb,
    output wire m_axi_wlast, output wire m_axi_wvalid, input wire m_axi_wready,
    input  wire [1:0] m_axi_bresp, input wire m_axi_bvalid, output wire m_axi_bready,
    output wire [31:0] m_axi_araddr, output wire [7:0] m_axi_arlen,
    output wire [2:0]  m_axi_arsize, output wire [1:0] m_axi_arburst,
    output wire m_axi_arvalid, input wire m_axi_arready,
    input  wire [31:0] m_axi_rdata, input wire [1:0] m_axi_rresp,
    input  wire m_axi_rlast, input wire m_axi_rvalid, output wire m_axi_rready
);
    localparam OP_NOP=8'h00, OP_DMA_LD=8'h01, OP_DMA_ST=8'h02, OP_GVADD=8'h03, OP_GRELU=8'h04,
               OP_GMAC=8'h05, OP_GMATMUL=8'h06, OP_GQUANT=8'h07, OP_GPREP=8'h08,
               OP_GCONV3=8'h09, OP_GPOOL2=8'h0A, OP_GRUN=8'h0B, OP_GARGMAX=8'h0C,
               OP_GMATMULW=8'h0D, OP_GVEC=8'h0E, OP_GTENSOR=8'h0F, OP_GPING=8'h10,
               OP_GACT=8'h11, OP_GUNP4=8'h12, OP_GPOOL=8'h13, OP_GNORM=8'h14, OP_GLNORM=8'h15, OP_GTRANS=8'h16, OP_GSOFTMAX=8'h17, OP_GZMAP=8'h18;
    localparam ERR_NONE=3'd0, ERR_OP=3'd1, ERR_PARAM=3'd2, ERR_AXI=3'd3, ERR_QFULL=3'd4;

    // ------------------------------------------------------------ host decode
    wire reg_region = (host_addr[15:12] == 4'h1);
    wire sp_region  = (host_addr[15:13] == 3'b001);
    wire reg_wr     = host_valid && reg_region;
    wire [11:0] roff = host_addr[11:0];

    // ------------------------------------------------------- job-state forward decl
    localparam J_IDLE=5'd0, J_DECODE=5'd1, J_DMA=5'd2, J_STREAM=5'd3, J_QSTREAM=5'd4,
               J_PSTREAM=5'd5, J_MM_RUN=5'd6, J_MM_EMIT=5'd7, J_FINISH=5'd8, J_ERROR=5'd9,
               J_CV_WLD=5'd10, J_CV_PLANE=5'd11, J_POOL=5'd12,
               J_RUN_DMA=5'd13, J_RF=5'd14, J_AM=5'd15, J_AM_WR=5'd16,
               J_WM_RUN=5'd17, J_WM_NEXT=5'd18, J_WM_DRAIN=5'd19, J_VW_RUN=5'd20, J_TN_RUN=5'd21, J_TN_NEXT=5'd22, J_TN_DRAIN=5'd23,
               J_PP_DMA=5'd24, J_PP_RF=5'd25, J_PP_PRO=5'd26, J_PP_WAIT0=5'd27,
               J_PP_ISSUE=5'd28, J_PP_NEXT=5'd29, J_PP_END=5'd30,
               J_U4=6'd31,
               J_GP_TBL=6'd32, J_GP_INIT=6'd33, J_GP_RUN=6'd34, J_GP_EM=6'd35, J_GP_DW=6'd36,
               J_BN_RUN=6'd37, J_BN_FL=6'd38, J_LN_ST=6'd39, J_LN_D=6'd40, J_LN_P2=6'd41, J_LN_FL=6'd42,
               J_TR_RUN=6'd43, J_SM_MX=6'd44, J_SM_SUM=6'd45, J_SM_DV=6'd46, J_SM_OUT=6'd47, J_TN_SM0=6'd48, J_TN_SM1=6'd49, J_TN_SM2=6'd50, J_ZM_RUN=6'd51, J_GP_RC0=6'd52, J_GP_RC1=6'd53;
    localparam [7:0] CAP_NCOL = NCOL, CAP_MACS = NCOL*4, CAP_NV = NV, CAP_LANES = NV*4, CAP_MR = MR;
    localparam [15:0] CAP_TMACS = MR*NCOL*4;
    localparam [7:0]  CAP_NB = NB;
    localparam LB = (NB == 2) ? 1 : (NB == 4) ? 2 : (NB == 8) ? 3 : (NB == 16) ? 4 : 3;
    localparam NWP = (NCOL + MR > 2*NV) ? (NCOL + MR) : 2*NV;   // wide read ports actually built
    localparam [10:0] DESC_BASE = 11'd1792;      // descriptor area (32 descriptors x 8 words)
    reg [5:0] jstate;
    wire job_active = (jstate != J_IDLE);
    reg  dma_inflight, pd_valid;                  // running / pending DMA transfers
    wire dma_wpend, dma_stall; wire [31:0] perf_bconf;
    wire dma_any = dma_inflight | pd_valid | dma_wpend;
    assign host_ready = sp_region ? (!job_active && !dma_any) : 1'b1;

    // --------------------------------------------------- soft reset / core reset
    reg soft_rst;
    wire core_rst_n = rst_n & ~soft_rst;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) soft_rst <= 1'b0;
        else        soft_rst <= reg_wr && (roff == 12'h000) && host_data[0];

    // -------------------------------------------------------- descriptor regs
    reg [31:0] d_cmd, d_a, d_b, d_c, d_bias, d_dim, d_quant, d_aux;
    reg [2:0]  irq_en;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            d_cmd<=0; d_a<=0; d_b<=0; d_c<=0; d_bias<=0; d_dim<=0; d_quant<=0; d_aux<=0; irq_en<=0; sched_en<=0;
        end else if (reg_wr) begin
            case (roff)
                12'h000: sched_en <= host_data[1];
                12'h008: irq_en <= host_data[2:0];
                12'h010: d_cmd  <= host_data;
                12'h014: d_a    <= host_data;
                12'h018: d_b    <= host_data;
                12'h01C: d_c    <= host_data;
                12'h020: d_bias <= host_data;
                12'h024: d_dim  <= host_data;
                12'h028: d_quant<= host_data;
                12'h038: d_aux  <= host_data;
                default: ;
            endcase
        end
    end
    wire push_req = reg_wr && (roff == 12'h02C);

    // ---------------------------------------------------------- job FIFO (4 deep)
    reg [255:0] q [0:3];                         // out-of-order issue window (index 0 = oldest)
    reg [2:0]   f_cnt;
    wire f_full  = (f_cnt == 3'd4);
    wire f_empty = (f_cnt == 3'd0);
    wire push_ok = push_req && !f_full;
    reg  pop;
    reg  sched_en;

    // ---------------------------------------------------------- active job regs
    reg [31:0] j_cmd, j_a, j_b, j_c, j_bias, j_dim, j_quant, j_aux;
    wire [7:0] j_op      = j_cmd[7:0];
    wire       j_prec    = j_cmd[8];
    wire       j_relu    = j_cmd[9];
    wire       j_usebias = j_cmd[10];
    wire [1:0] j_fmt     = j_cmd[12:11];
    wire       j_irq     = j_cmd[13];
    wire       j_center  = j_cmd[14];
    wire       j_async   = j_cmd[17];
    wire       j_waitdma = j_cmd[18];
    wire       j_nopady  = j_cmd[19];

    // ------------------------------------------------------------ scratchpad
    wire [10:0] eng_ra0, eng_ra1, eng_ra2, eng_ra3, dma_ra, host_ra;
    wire        dma_busy, dma_done, dma_err, dma_we;
    wire [10:0] dma_wa; wire [31:0] dma_wd;
    wire        eng_we; wire [10:0] eng_wa; wire [31:0] eng_wd;
    wire        host_sp_we = host_valid && sp_region && !job_active && !dma_any;
    wire [31:0] rdata0, rdata1, rdata2, rdata3, rdata4;

    wire        sp_we    = job_active ? eng_we : host_sp_we;
    wire [10:0] sp_wa    = job_active ? eng_wa : host_addr[12:2];
    wire [31:0] sp_wd    = job_active ? eng_wd : host_data;
    wire [10:0] sp_ra0   = job_active ? eng_ra0 : host_rd_addr[12:2];

    wire [NWP*11-1:0] wide_ra; wire [NWP*32-1:0] wide_rd;
    reg tw_v; reg [10:0] tw_wa; reg [31:0] tw_wd; reg [3:0] tw_ws;
    wire vw_we; wire [10:0] vw_wa; wire [NV*32-1:0] vw_wd; wire [NV-1:0] vw_wm;
    ai_scratchpad #(.AW(11), .NW(NWP), .NV(NV), .NB(NB), .LB(LB)) u_sp (.clk(clk), .rst_n(core_rst_n), .we(sp_we), .waddr(sp_wa), .wdata(sp_wd),
        .we_d(dma_we), .waddr_d(dma_wa), .wdata_d(dma_wd),
        .raddr0(sp_ra0), .rdata0(rdata0), .raddr1(eng_ra1), .rdata1(rdata1),
        .raddr2(eng_ra2), .rdata2(rdata2), .raddr3(eng_ra3), .rdata3(rdata3),
        .raddr4(dma_ra), .rdata4(rdata4),
        .raddr_w(wide_ra), .rdata_w(wide_rd),
        .we_v(vw_we), .waddr_v(vw_wa), .wdata_v(vw_wd), .wmask_v(vw_wm),
        .we_t(tw_v), .waddr_t(tw_wa), .wdata_t(tw_wd), .wstrb_t(tw_ws),
        .dma_stall(dma_stall), .dma_wpend(dma_wpend), .bconf_cnt(perf_bconf));

    // ------------------------------------------------------------ DMA
    reg dma_start;
    reg d_dir; reg [31:0] d_ext; reg [10:0] d_sp; reg [15:0] d_n; reg dma_irq;       // running transfer
    reg pd_dir; reg [31:0] pd_ext; reg [10:0] pd_sp; reg [15:0] pd_n; reg pd_irq;    // pending transfer
    ai_dma_axi u_dma (.clk(clk), .rst_n(core_rst_n), .wr_stall(dma_stall),
        .start(dma_start), .dir(d_dir),
        .ext_addr(d_ext), .sp_addr(d_sp), .nwords(d_n),
        .busy(dma_busy), .done(dma_done), .err(dma_err),
        .sp_we(dma_we), .sp_waddr(dma_wa), .sp_wdata(dma_wd),
        .sp_raddr(dma_ra), .sp_rdata(rdata4),
        .m_axi_awaddr(m_axi_awaddr), .m_axi_awlen(m_axi_awlen), .m_axi_awsize(m_axi_awsize),
        .m_axi_awburst(m_axi_awburst), .m_axi_awvalid(m_axi_awvalid), .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata), .m_axi_wstrb(m_axi_wstrb), .m_axi_wlast(m_axi_wlast),
        .m_axi_wvalid(m_axi_wvalid), .m_axi_wready(m_axi_wready),
        .m_axi_bresp(m_axi_bresp), .m_axi_bvalid(m_axi_bvalid), .m_axi_bready(m_axi_bready),
        .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen), .m_axi_arsize(m_axi_arsize),
        .m_axi_arburst(m_axi_arburst), .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata), .m_axi_rresp(m_axi_rresp), .m_axi_rlast(m_axi_rlast),
        .m_axi_rvalid(m_axi_rvalid), .m_axi_rready(m_axi_rready));

    // ------------------------------------------------------------ SIMD + requant
    wire signed [32:0] simd_dot;
    wire [31:0] simd_vadd, simd_relu;
    ai_simd_lanes u_simd (.prec(j_prec), .a(rdata0), .b(rdata1), .do_relu(j_relu),
        .dot(simd_dot), .vadd_out(simd_vadd), .relu_out(simd_relu));

    // ---- sequencer counters used by the wide engines (declared early)
    reg  [15:0] cnt_issue;           // elements/words issued
    reg  [7:0]  mm_i, mm_j, mm_M, mm_N;
    reg  [15:0] mm_kw;               // K in words
    wire [15:0] vlen   = j_dim[15:0];
    wire [3:0]  lanes  = j_prec ? 4'd2 : 4'd4;
    // ------------------------------------------------------------ Stage 13 wide MAC array
    reg  [NCOL*32-1:0] acc_f, out_f;          // NCOL running accumulators / finished tile
    reg  [NCOL*33-1:0] dotw_r;                // registered per-column dot products
    reg  [7:0]  wm_j0;  reg [10:0] wm_tileB;  // current tile: first column, B base word
    reg         em_pre, em_busy, em_final;    // tile emit sequencer
    reg  [4:0]  em_idx, em_n;  reg [7:0] em_j0;
    reg         wv1, wlast1, wv2, wlast2;
    wire [NCOL*33-1:0] dotw;
    genvar gc;
    generate for (gc = 0; gc < NCOL; gc = gc + 1) begin : g_mac
        ai_dot_lane u_dl (.prec(j_prec), .a(rdata0), .b(wide_rd[gc*32 +: 32]), .dot(dotw[gc*33 +: 33]));
    end endgenerate
    // ---- Stage 14 vector datapath (shares the wide read ports with the MAC array)
    reg         vw_v1, vw_last1;  reg [10:0] vw_base1;  reg [4:0] vw_n1;
    wire [15:0] vw_rem  = vlen - cnt_issue;
    wire [4:0]  vw_n    = (vw_rem > NV) ? NV : vw_rem[4:0];
    wire [NV*32-1:0] vw_y;
    reg [10:0] sp_ma, sp_mb; reg [3:0] sp_mw, sp_c;
    genvar gv;
    generate for (gv = 0; gv < NV; gv = gv + 1) begin : g_vec
        ai_vec_word u_vw (.prec(j_prec), .op(j_cmd[22:20]), .relu(j_relu), .shift(j_quant[20:16]), .clo(j_aux[15:0]), .chi(j_aux[31:16]),
                          .a(wide_rd[gv*32 +: 32]), .b(wide_rd[(NV+gv)*32 +: 32]), .y(vw_y[gv*32 +: 32]));
        assign vw_wm[gv] = vw_v1 && (gv < vw_n1);
    end endgenerate
    assign vw_we = (jstate == J_VW_RUN) && vw_v1;
    assign vw_wa = j_c[10:0] + vw_base1;
    assign vw_wd = vw_y;
    genvar gr;
    generate for (gr = 0; gr < NWP; gr = gr + 1) begin : g_ra
        wire [10:0] mm_ra = wm_tileB + (mm_kw[10:0] * gr) + cnt_issue[10:0];
        wire [10:0] vec_ra = (gr < NV)   ? (j_a[10:0] + cnt_issue[10:0] + gr) :
                             (gr < 2*NV) ? (j_b[10:0] + cnt_issue[10:0] + (gr - NV)) : 11'd0;
        wire [10:0] tn_ra  = (gr < NCOL)      ? (wm_tileB + (mm_kw[10:0] * gr) + cnt_issue[10:0]) :
                             (gr < NCOL + MR) ? (tn_tileA + (mm_kw[10:0] * (gr - NCOL)) + cnt_issue[10:0]) : 11'd0;
        wire [10:0] sm_ra  = (gr < NCOL)      ? (sp_mb + ((wm_j0 + gr) * sp_mw) + sp_c) :
                             (gr < NCOL + MR) ? (sp_ma + ((tn_i0 + (gr - NCOL)) * sp_mw) + sp_c) : 11'd0;
        assign wide_ra[gr*11 +: 11] = (jstate == J_VW_RUN) ? vec_ra : (jstate == J_TN_RUN) ? tn_ra : (jstate == J_TN_SM0) ? sm_ra : mm_ra;
    end endgenerate
    wire [7:0]  wm_rem  = mm_N - wm_j0;
    wire [4:0]  wm_n    = (wm_rem > NCOL) ? NCOL : wm_rem[4:0];
    wire        wm_rowend = ({1'b0, wm_j0} + NCOL >= {1'b0, mm_N});
    wire        wm_final  = wm_rowend && (mm_i == mm_M - 8'd1);
    wire        em_busy_any = em_pre | em_busy;
    wire signed [31:0] em_acc = out_f[{em_idx, 5'b0} +: 32];
    function [31:0] sat_add33; input [31:0] x; input [32:0] y; reg signed [33:0] t;
        begin
            t = $signed({x[31], x}) + $signed({y[32], y});
            sat_add33 = (t >  34'sd2147483647) ? 32'h7FFFFFFF :
                        (t < -34'sd2147483648) ? 32'h80000000 : t[31:0];
        end
    endfunction
    integer wc;

    // ------------------------------------------------------------ Stage 15 tensor array
    reg  [MR*NCOL*32-1:0] acc_t, out_t;
    reg  [MR*NCOL*33-1:0] dot_t_r;
    wire [MR*NCOL*33-1:0] dot_t;
    reg  [10:0] tn_tileA;  reg [7:0] tn_i0;
    reg         tm_pre, tm_busy, tm_final;
    reg  [3:0]  tm_er, tm_ec, tm_nr, tm_nc;  reg [7:0] tm_i0, tm_j0;
    genvar tr, tc;
    generate for (tr = 0; tr < MR; tr = tr + 1) begin : g_tr
        for (tc = 0; tc < NCOL; tc = tc + 1) begin : g_tc
            ai_dot_lane u_t (.prec(j_prec), .a(wide_rd[(NCOL+tr)*32 +: 32]), .b(wide_rd[tc*32 +: 32]),
                             .dot(dot_t[(tr*NCOL+tc)*33 +: 33]));
        end
    end endgenerate
    wire [7:0] tn_remr = mm_M - tn_i0;
    wire [7:0] tn_remc = mm_N - wm_j0;
    wire [3:0] tn_nr   = (tn_remr > MR)   ? MR   : tn_remr[3:0];
    wire [3:0] tn_nc   = (tn_remc > NCOL) ? NCOL : tn_remc[3:0];
    wire       tn_rowend = ({1'b0, wm_j0} + NCOL >= {1'b0, mm_N});
    wire       tn_final  = tn_rowend && ({1'b0, tn_i0} + MR >= {1'b0, mm_M});
    wire       tm_any    = tm_pre | tm_busy;
    wire       tm_lastr  = (tm_er + 4'd1 >= tm_nr);
    wire [3:0] tm_nxtc   = tm_lastr ? (tm_ec + 4'd1) : tm_ec;
    wire signed [31:0] tm_acc = out_t[(tm_er*NCOL + tm_ec)*32 +: 32];
    wire [7:0]  tm_i    = tm_i0 + {4'd0, tm_er};
    wire [7:0]  tm_j    = tm_j0 + {4'd0, tm_ec};
    wire [15:0] tm_eidx = tm_i * mm_N + tm_j;
    wire [15:0] tm_wsel = (j_fmt == 2'd1) ? {2'b00, tm_eidx[15:2]} : (j_fmt == 2'd2) ? {1'b0, tm_eidx[15:1]} : tm_eidx;
    integer tq;

    // ------------------------------------------------------------ Stage 17 scheduler
    reg [31:0] perf_haz, perf_ooo;
    wire [255:0] jdesc = {j_aux, j_quant, j_dim, j_bias, j_c, j_b, j_a, j_cmd};
    wire [155:0] jrg; wire jbar, jdma;
    ai_job_ranges u_jr (.d(jdesc), .rg(jrg), .bar(jbar), .isdma(jdma));
    wire [155:0] qrg0, qrg1, qrg2, qrg3; wire [3:0] qbar, qdma;
    ai_job_ranges u_qr0 (.d(q[0]), .rg(qrg0), .bar(qbar[0]), .isdma(qdma[0]));
    ai_job_ranges u_qr1 (.d(q[1]), .rg(qrg1), .bar(qbar[1]), .isdma(qdma[1]));
    ai_job_ranges u_qr2 (.d(q[2]), .rg(qrg2), .bar(qbar[2]), .isdma(qdma[2]));
    ai_job_ranges u_qr3 (.d(q[3]), .rg(qrg3), .bar(qbar[3]), .isdma(qdma[3]));
    // running / pending async DMA as ranges
    wire dm_run_v  = dma_inflight | dma_wpend;
    wire [25:0] dm_run_r  = (d_n  == 16'd0) ? 26'd0 : (({2'b0,d_sp}  + {1'b0,d_n[10:0]}  > 13'd2048 || d_n  > 16'd2048) ? {13'd2048,13'd0} : {({2'b0,d_sp}  + {2'b0,d_n[10:0]}),  2'b00, d_sp});
    wire [25:0] dm_pend_r = (pd_n == 16'd0) ? 26'd0 : (({2'b0,pd_sp} + {1'b0,pd_n[10:0]} > 13'd2048 || pd_n > 16'd2048) ? {13'd2048,13'd0} : {({2'b0,pd_sp} + {2'b0,pd_n[10:0]}), 2'b00, pd_sp});
    wire jhz; wire [3:0] qhz;
    ai_dma_haz u_hj (.rg(jrg),  .is_dma_job(jdma),    .run_v(dm_run_v), .run_st(d_dir),  .run_r(dm_run_r),
                     .pend_v(pd_valid), .pend_st(pd_dir), .pend_r(dm_pend_r), .hz(jhz));
    ai_dma_haz u_h0 (.rg(qrg0), .is_dma_job(qdma[0]), .run_v(dm_run_v), .run_st(d_dir),  .run_r(dm_run_r),
                     .pend_v(pd_valid), .pend_st(pd_dir), .pend_r(dm_pend_r), .hz(qhz[0]));
    ai_dma_haz u_h1 (.rg(qrg1), .is_dma_job(qdma[1]), .run_v(dm_run_v), .run_st(d_dir),  .run_r(dm_run_r),
                     .pend_v(pd_valid), .pend_st(pd_dir), .pend_r(dm_pend_r), .hz(qhz[1]));
    ai_dma_haz u_h2 (.rg(qrg2), .is_dma_job(qdma[2]), .run_v(dm_run_v), .run_st(d_dir),  .run_r(dm_run_r),
                     .pend_v(pd_valid), .pend_st(pd_dir), .pend_r(dm_pend_r), .hz(qhz[2]));
    ai_dma_haz u_h3 (.rg(qrg3), .is_dma_job(qdma[3]), .run_v(dm_run_v), .run_st(d_dir),  .run_r(dm_run_r),
                     .pend_v(pd_valid), .pend_st(pd_dir), .pend_r(dm_pend_r), .hz(qhz[3]));
    wire sched_hold = sched_en && jhz;
    // pairwise "younger y cannot pass older x"
    wire c10, c20, c21, c30, c31, c32;
    ai_job_conflict u_c10 (.y(qrg1), .ydma(qdma[1]), .x(qrg0), .xdma(qdma[0]), .c(c10));
    ai_job_conflict u_c20 (.y(qrg2), .ydma(qdma[2]), .x(qrg0), .xdma(qdma[0]), .c(c20));
    ai_job_conflict u_c21 (.y(qrg2), .ydma(qdma[2]), .x(qrg1), .xdma(qdma[1]), .c(c21));
    ai_job_conflict u_c30 (.y(qrg3), .ydma(qdma[3]), .x(qrg0), .xdma(qdma[0]), .c(c30));
    ai_job_conflict u_c31 (.y(qrg3), .ydma(qdma[3]), .x(qrg1), .xdma(qdma[1]), .c(c31));
    ai_job_conflict u_c32 (.y(qrg3), .ydma(qdma[3]), .x(qrg2), .xdma(qdma[2]), .c(c32));
    wire [3:0] rdy;
    assign rdy[0] = (f_cnt > 3'd0) && !qhz[0];
    assign rdy[1] = (f_cnt > 3'd1) && !qhz[1] && !qbar[1] && !qbar[0] && !c10;
    assign rdy[2] = (f_cnt > 3'd2) && !qhz[2] && !qbar[2] && !qbar[1] && !qbar[0] && !c20 && !c21;
    assign rdy[3] = (f_cnt > 3'd3) && !qhz[3] && !qbar[3] && !qbar[2] && !qbar[1] && !qbar[0] && !c30 && !c31 && !c32;
    wire        sel_v = sched_en ? (|rdy) : (f_cnt != 3'd0);
    wire [1:0]  sel_i = !sched_en ? 2'd0 : rdy[0] ? 2'd0 : rdy[1] ? 2'd1 : rdy[2] ? 2'd2 : 2'd3;
    wire [255:0] q_sel = q[sel_i];
    wire issue_now = (jstate == J_IDLE) && sel_v && !soft_rst;
    reg [255:0] nq0, nq1, nq2, nq3; reg [2:0] cnt_after;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin f_cnt <= 3'd0; q[0] <= 256'd0; q[1] <= 256'd0; q[2] <= 256'd0; q[3] <= 256'd0; end
        else if (soft_rst) f_cnt <= 3'd0;
        else begin
            nq0 = q[0]; nq1 = q[1]; nq2 = q[2]; nq3 = q[3];
            if (issue_now) begin                       // remove entry sel_i, compact younger ones
                if (sel_i == 2'd0) begin nq0 = q[1]; nq1 = q[2]; nq2 = q[3]; end
                else if (sel_i == 2'd1) begin nq1 = q[2]; nq2 = q[3]; end
                else if (sel_i == 2'd2) begin nq2 = q[3]; end
            end
            cnt_after = f_cnt - (issue_now ? 3'd1 : 3'd0);
            if (push_ok) begin
                case (cnt_after)
                    3'd0: nq0 = {d_aux, d_quant, d_dim, d_bias, d_c, d_b, d_a, d_cmd};
                    3'd1: nq1 = {d_aux, d_quant, d_dim, d_bias, d_c, d_b, d_a, d_cmd};
                    3'd2: nq2 = {d_aux, d_quant, d_dim, d_bias, d_c, d_b, d_a, d_cmd};
                    default: nq3 = {d_aux, d_quant, d_dim, d_bias, d_c, d_b, d_a, d_cmd};
                endcase
            end
            q[0] <= nq0; q[1] <= nq1; q[2] <= nq2; q[3] <= nq3;
            f_cnt <= cnt_after + (push_ok ? 3'd1 : 3'd0);
        end
    end

    // ------------------------------------------------------------ Stage 9 state
    function [7:0] sel_byte; input [31:0] w; input [1:0] l;
        begin case (l) 2'd0: sel_byte = w[7:0];  2'd1: sel_byte = w[15:8];
                       2'd2: sel_byte = w[23:16]; default: sel_byte = w[31:24]; endcase end
    endfunction
    function [8:0] conv_out; input [7:0] d; input pad; input s2; integer n;
        begin n = d + (pad ? 2 : 0) - 3;
              if (n < 0) conv_out = 9'd0; else conv_out = s2 ? (n/2 + 1) : (n + 1); end
    endfunction
    reg signed [7:0]  cw  [0:8];           // 3x3 weights
    reg signed [7:0]  win [0:8];           // window, win[row*3+col], col2 newest
    reg signed [31:0] bias_r, sum_r;
    reg [7:0]  cv_oc, cv_ic, cv_H, cv_W, cv_IC, cv_OC, cv_OH, cv_OW;
    reg        cv_s2, cv_p1, cv_py;
    reg [15:0] cv_HW, wptr, plane_byte, rowaddr, pix, p1, p2, p3;
    reg [3:0]  wk;   reg [1:0] wl;
    reg signed [10:0] rtop;
    reg [9:0]  cf, ncols;   reg [7:0] cy;
    reg        issuing, f1, e1, e2, e3, last1c, last2c, last3c;
    reg        e4, last4p;  reg signed [31:0] total_q;   // stage 4: registered psum before requant
    reg [2:0]  pv1;  reg [1:0] ln0, ln1, ln2;
    // pooling (reuses cv_H/cv_W/cv_IC(=C)/cv_OH/cv_OW/cv_HW)
    reg [7:0]  pc, poy, pox;  reg pkk, pk1, plast1, ppv1;
    reg [15:0] prow, chbase;  reg [1:0] pln0, pln1;  reg signed [7:0] pm;


    // ------------------------------------------------------------ Stage 22 state
    // GPOOL
    reg [7:0]  gp_H, gp_W, gp_C, gp_K, gp_S, gp_OH, gp_OW, gp_c, gp_oy, gp_ox, gp_wy, gp_wx, gp_y1, gp_x1, gp_x0;
    reg        gp_avg, gp_ad, gp_iss, gp_neg;
    reg [15:0] gp_cb, gp_hw, gp_cnt;
    reg [1:0]  gp_ln;
    reg signed [7:0]  gp_pm;
    reg signed [31:0] gp_sum;
    reg [7:0]  gy0 [0:255];  reg [7:0] gy1 [0:255];  reg [7:0] gx0 [0:255];  reg [7:0] gx1 [0:255];
    reg [8:0]  tg_i, tg_max;  reg tg_ph;  reg [15:0] tg_fix;
    reg [8:0]  tgy0q, tgy1q, tgx0q, tgx1q;
    reg [15:0] tgy0r, tgy1r, tgx0r, tgx1r;
    reg        dv24_start;  reg [23:0] dv24_num, dv24_den;
    wire       dv24_busy, dv24_done;  wire [23:0] dv24_quo;
    ai_div #(.W(24)) u_dv24 (.clk(clk), .rst_n(core_rst_n), .start(dv24_start), .num(dv24_num), .den(dv24_den),
                             .busy(dv24_busy), .done(dv24_done), .quo(dv24_quo));
    wire [15:0] gp_pa  = gp_cb + gp_wy * gp_W + gp_wx;
    wire signed [7:0] gp_px = sel_byte(rdata0, gp_ln);
    wire [7:0]  gp_avg8 = gp_neg ? (~dv24_quo[7:0] + 8'd1) : dv24_quo[7:0];
    wire        gp_lastout = (gp_c == gp_C - 8'd1) && (gp_oy == gp_OH - 8'd1) && (gp_ox == gp_OW - 8'd1);
    wire [3:0]  gp_kk = j_aux[3:0], gp_ss = j_aux[7:4];
    wire [7:0]  gp_ohf = (gp_ss == 4'd0) ? 8'd0 : ((j_dim[7:0]  - {4'd0, gp_kk}) / {4'd0, gp_ss}) + 8'd1;
    wire [7:0]  gp_owf = (gp_ss == 4'd0) ? 8'd0 : ((j_dim[15:8] - {4'd0, gp_kk}) / {4'd0, gp_ss}) + 8'd1;
    wire [7:0]  gp_oh_w = j_cmd[21] ? j_aux[15:8]  : gp_ohf;
    wire [7:0]  gp_ow_w = j_cmd[21] ? j_aux[23:16] : gp_owf;
    wire [23:0] gp_tot  = j_dim[23:16] * j_dim[7:0] * j_dim[15:8];
    wire        gp_y0a = (tgy0r >= {8'd0, gp_OH}), gp_y1a = (tgy1r >= {8'd0, gp_OH});
    wire        gp_x0a = (tgx0r >= {8'd0, gp_OW}), gp_x1a = (tgx1r >= {8'd0, gp_OW});
    reg  [32:0] gp_rcp;                                       // ceil(2^32 / (K*K)) for fixed-window average
    wire [15:0] gp_k2   = gp_K * gp_K;
    wire        gp_fix  = gp_avg && !gp_ad;
    wire [23:0] gp_mag  = (gp_sum < 0) ? -gp_sum[23:0] : gp_sum[23:0];
    wire [23:0] gp_num  = gp_mag + {9'd0, gp_cnt[15:1]};
    wire [56:0] gp_qf   = gp_num * gp_rcp;
    wire [7:0]  gp_q8   = gp_qf[39:32];
    wire [7:0]  gp_fix8 = (gp_sum < 0) ? (~gp_q8 + 8'd1) : gp_q8;
    wire        gp_emit = ((jstate == J_GP_EM) && !(gp_avg && gp_ad)) || ((jstate == J_GP_DW) && dv24_done);
    // GNORM
    reg [15:0] bn_hw, bn_C, bn_c, bn_g;  reg [1:0] bn_ln;
    wire [31:0] bn_tot = j_dim[15:0] * j_dim[31:16];
    wire [7:0]  bn_b    = sel_byte(rdata0, bn_ln);
    wire signed [31:0] bn_elem = j_prec ? $signed(rdata0) : {{24{bn_b[7]}}, bn_b};
    // GLNORM
    reg [15:0] ln_N, ln_R, ln_row, ln_rb, ln_nw, ln_w;  reg [1:0] ln_ln;  reg [2:0] ln_k;
    reg signed [31:0] ln_sum;  reg [31:0] ln_sq;  reg signed [15:0] ln_mean;  reg [15:0] ln_s4;  reg [16:0] ln_r;
    reg        dv48_start, sq_start;  reg [47:0] dv48_num, dv48_den;  reg [31:0] sq_x;
    wire       dv48_busy, dv48_done, sq_busy, sq_done;  wire [47:0] dv48_quo;  wire [15:0] sq_root;
    ai_div #(.W(48)) u_dv48 (.clk(clk), .rst_n(core_rst_n), .start(dv48_start), .num(dv48_num), .den(dv48_den),
                             .busy(dv48_busy), .done(dv48_done), .quo(dv48_quo));
    ai_isqrt u_sq (.clk(clk), .rst_n(core_rst_n), .start(sq_start), .x(sq_x), .busy(sq_busy), .done(sq_done), .root(sq_root));
    wire signed [7:0] lb0 = rdata0[7:0], lb1 = rdata0[15:8], lb2 = rdata0[23:16], lb3 = rdata0[31:24];
    wire signed [31:0] ln_sum4 = lb0 + lb1 + lb2 + lb3;
    wire [15:0] lq0 = lb0 * lb0, lq1 = lb1 * lb1, lq2 = lb2 * lb2, lq3 = lb3 * lb3;
    wire [31:0] ln_sq4 = {16'd0, lq0} + {16'd0, lq1} + {16'd0, lq2} + {16'd0, lq3};
    wire signed [47:0] ln_sum48 = {{16{ln_sum[31]}}, ln_sum};
    wire signed [47:0] ln_N48   = {32'd0, ln_N};
    wire signed [47:0] ln_sq48  = {16'd0, ln_sq};
    wire signed [47:0] ln_numA  = (ln_sum48 <<< 4) + (ln_N48 <<< 11) + (ln_N48 >>> 1);
    wire signed [47:0] ln_numV  = ((ln_N48 * ln_sq48) - (ln_sum48 * ln_sum48)) <<< 8;
    wire [47:0] ln_N2 = ln_N48 * ln_N48;
    wire signed [7:0]  ln_xs = sel_byte(rdata0, ln_ln);
    wire signed [15:0] ln_d  = ({{8{ln_xs[7]}}, ln_xs} <<< 4) - ln_mean;
    wire signed [31:0] ln_z  = ln_d * $signed({1'b0, ln_r});
    wire [15:0] ln_pi = j_cmd[8] ? ln_row : cnt_issue;           // parameter index (row or element)
    wire [31:0] ln_tot = j_dim[15:0] * j_dim[31:16];
    // GTRANS
    reg [15:0] tr_R, tr_C, tr_i, tr_j, tr_p;  reg tr_iss;  reg [1:0] tr_ln;

    // ------------------------------------------------------------ Stage 23 GSOFTMAX
    reg [15:0] sm_N, sm_R, sm_row, sm_rb;
    reg        sm_iss, sm_v1, sm_l1, sm_v2, sm_l2;
    reg [1:0]  sm_ln;
    reg signed [33:0] sm_mx;
    reg [16:0] sm_e;  reg [31:0] sm_sum, sm_rcp;
    localparam signed [33:0] SM_NEG = -34'sd8589934592;
    function [16:0] sm_lut; input [3:0] j;
        begin
            case (j)
                4'd0: sm_lut = 17'd65536;  4'd1: sm_lut = 17'd62757;  4'd2: sm_lut = 17'd60097;  4'd3: sm_lut = 17'd57549;
                4'd4: sm_lut = 17'd55109;  4'd5: sm_lut = 17'd52773;  4'd6: sm_lut = 17'd50535;  4'd7: sm_lut = 17'd48393;
                4'd8: sm_lut = 17'd46341;  4'd9: sm_lut = 17'd44376;  4'd10: sm_lut = 17'd42495; 4'd11: sm_lut = 17'd40693;
                4'd12: sm_lut = 17'd38968; 4'd13: sm_lut = 17'd37316; 4'd14: sm_lut = 17'd35734; default: sm_lut = 17'd34219;
            endcase
        end
    endfunction
    wire [1:0]  sm_if  = j_cmd[9:8];
    wire [7:0]  sm_b8  = sel_byte(rdata0, sm_ln);
    wire [15:0] sm_h16 = sm_ln[0] ? rdata0[31:16] : rdata0[15:0];
    wire signed [33:0] sm_x = (sm_if == 2'd0) ? {{26{sm_b8[7]}}, sm_b8} : (sm_if == 2'd1) ? {{18{sm_h16[15]}}, sm_h16} : {{2{rdata0[31]}}, rdata0};
    wire signed [34:0] sm_diff = sm_mx - sm_x;
    wire [33:0] sm_nd  = sm_diff[33:0];
    wire [4:0]  sm_sh  = j_quant[20:16];
    wire [49:0] sm_a   = sm_nd * j_quant[15:0];
    wire [50:0] sm_ah  = {1'b0, sm_a} + ((sm_sh == 5'd0) ? 51'd0 : (51'd1 << (sm_sh - 5'd1)));
    wire [50:0] sm_k   = sm_ah >> sm_sh;
    wire [16:0] sm_ec  = (sm_k >= 51'd272) ? 17'd0 : (sm_lut(sm_k[3:0]) >> sm_k[8:4]);
    wire        sm_o16 = (j_fmt == 2'd2);
    wire [5:0]  sm_B   = sm_o16 ? 6'd15 : 6'd7;
    wire [63:0] sm_prod = {47'd0, sm_e} * {32'd0, sm_rcp};
    wire [63:0] sm_pr  = (sm_prod + (64'd1 << (6'd45 - sm_B))) >> (6'd46 - sm_B);
    wire [15:0] sm_p   = (sm_pr > ((64'd1 << sm_B) - 64'd1)) ? ((16'd1 << sm_B) - 16'd1) : sm_pr[15:0];
    wire [15:0] sm_gi  = sm_rb + cnt_issue;
    wire [31:0] sm_tot = j_dim[15:0] * j_dim[31:16];

    // ------------------------------------------------------------ Stage 24: sparse tensor / zero map
    reg         sp_en;  reg [255:0] sp_mask;  reg [3:0] sp_nch;
    reg [31:0]  perf_skip, perf_steps;
    reg [15:0]  zm_R, zm_kw, zm_w, zm_row;  reg [31:0] zm_acc;
    wire [15:0] zm_kwc  = j_prec ? {1'b0, kelem[15:1]} : {2'b00, kelem[15:2]};
    wire [31:0] zm_tot  = j_dim[15:0] * zm_kwc;
    wire [3:0]  sp_mwc  = (zm_kwc[8:0] + 9'd31) >> 5;
    wire        zm_emit = (zm_w[4:0] == 5'd31) || (zm_w == zm_kw - 16'd1);
    wire [31:0] zm_accn = zm_acc | ((rdata0 != 32'd0) ? (32'd1 << zm_w[4:0]) : 32'd0);
    wire [255:0] sp_nx  = sp_mask & (sp_mask - 256'd1);
    wire [255:0] sp_mk  = sp_mask & ((256'd1 << mm_kw[8:0]) - 256'd1);
    function [8:0] sp_ctz; input [255:0] m; integer q; reg f;
        begin sp_ctz = 9'd0; f = 1'b0; for (q = 0; q < 256; q = q + 1) if (!f && m[q]) begin sp_ctz = q; f = 1'b1; end end
    endfunction
    function [8:0] sp_pop; input [255:0] m; integer q;
        begin sp_pop = 9'd0; for (q = 0; q < 256; q = q + 1) sp_pop = sp_pop + m[q]; end
    endfunction
    reg [31:0] sp_word;
    integer spq;
    always @(*) begin
        sp_word = 32'd0;
        begin : sp_or
            reg [31:0] oa, ob;
            oa = 32'd0; ob = 32'd0;
            for (spq = 0; spq < NCOL; spq = spq + 1) if ({1'b0, wm_j0} + spq < {1'b0, mm_N}) ob = ob | wide_rd[spq*32 +: 32];
            for (spq = 0; spq < MR; spq = spq + 1)   if ({1'b0, tn_i0} + spq < {1'b0, mm_M}) oa = oa | wide_rd[(NCOL + spq)*32 +: 32];
            sp_word = oa & ob;
        end
    end
    // shared normalisation requant controls
    wire nrm_op  = (j_op == OP_GNORM) || (j_op == OP_GLNORM);
    wire nrm_run = (jstate == J_BN_RUN) || (jstate == J_BN_FL) || (jstate == J_LN_P2) || (jstate == J_LN_FL);
    wire signed [31:0] nrm_acc = (j_op == OP_GNORM) ? bn_elem : ln_z;
    wire signed [15:0] rq_scale = nrm_run ? $signed(rdata1[15:0]) : $signed(j_quant[15:0]);
    wire signed [31:0] rq_pb    = nrm_run ? $signed(rdata3) : 32'sd0;

    wire signed [10:0] cv_col  = $signed({1'b0, cf}) - $signed({10'd0, cv_p1});
    wire        cv_colv = (cv_col >= 11'sd0) && (cv_col < $signed({3'd0, cv_W}));
    wire signed [10:0] cv_r1 = rtop + 11'sd1;
    wire signed [10:0] cv_r2 = rtop + 11'sd2;
    wire cv_rv0 = (rtop  >= 11'sd0) && (rtop  < $signed({3'd0, cv_H}));
    wire cv_rv1 = (cv_r1 >= 11'sd0) && (cv_r1 < $signed({3'd0, cv_H}));
    wire cv_rv2 = (cv_r2 >= 11'sd0) && (cv_r2 < $signed({3'd0, cv_H}));
    wire [15:0] cv_a0 = rowaddr + {{5{cv_col[10]}}, cv_col};
    wire [15:0] cv_a1 = cv_a0 + {8'd0, cv_W};
    wire [15:0] cv_a2 = cv_a1 + {8'd0, cv_W};
    wire cv_e0    = (cf >= 10'd2) && (cv_s2 ? !cf[0] : 1'b1);
    wire cv_last0 = cv_e0 && (cy == cv_OH - 8'd1) && (cf == ncols - 10'd1);
    wire [7:0] cb0 = pv1[0] ? sel_byte(rdata0, ln0) : 8'd0;
    wire [7:0] cb1 = pv1[1] ? sel_byte(rdata1, ln1) : 8'd0;
    wire [7:0] cb2 = pv1[2] ? sel_byte(rdata2, ln2) : 8'd0;
    wire signed [31:0] conv_sum =
          win[0]*cw[0] + win[1]*cw[1] + win[2]*cw[2]
        + win[3]*cw[3] + win[4]*cw[4] + win[5]*cw[5]
        + win[6]*cw[6] + win[7]*cw[7] + win[8]*cw[8];
    wire signed [31:0] cv_total = sum_r + ((cv_ic == 8'd0) ? 32'sd0 : $signed(rdata3));
    wire cv_dw = (j_op == OP_GCONV3) && j_cmd[20];             // Stage 21: depthwise (plane oc -> kernel oc -> plane oc)
    wire cv_last_ic = cv_dw || (cv_ic == cv_IC - 8'd1);

    wire [15:0] pl_a0 = prow + {7'd0, pox, 1'b0} + {15'd0, pkk};
    wire [15:0] pl_a1 = pl_a0 + {8'd0, cv_W};
    wire pl_last = (pc == cv_IC - 8'd1) && (poy == cv_OH - 8'd1) && (pox == cv_OW - 8'd1) && pkk;
    wire signed [7:0] pd0 = sel_byte(rdata0, pln0);
    wire signed [7:0] pd1 = sel_byte(rdata1, pln1);
    wire signed [7:0] pcur = (pd0 > pd1) ? pd0 : pd1;
    wire signed [7:0] pool_out = (pcur > pm) ? pcur : pm;

    wire [8:0] dc_OH = conv_out(j_dim[7:0],  j_cmd[16] && !j_cmd[19], j_cmd[15]);
    wire [8:0] dc_OW = conv_out(j_dim[15:8], j_cmd[16], j_cmd[15]);

    reg  signed [31:0] acc;
    wire signed [31:0] rq_acc  = nrm_run ? nrm_acc : tm_busy ? tm_acc :
                                 em_busy ? em_acc :
                                 (jstate == J_MM_EMIT) ? acc :
                                 (jstate == J_CV_PLANE) ? total_q : rdata0;
    wire signed [31:0] rq_bias = (jstate == J_CV_PLANE) ? bias_r : rdata1;
    wire signed [31:0] rq_res;
    wire        qext    = j_cmd[27] || (j_op == OP_GACT) || nrm_op;    // Stage 19/20 extension fields enabled
    wire [2:0]  rq_act  = (j_op == OP_GACT || nrm_op) ? j_cmd[23:21] : 3'd0;
    wire [1:0]  rq_rmode = qext ? j_cmd[25:24] : 2'd0;
    wire signed [7:0] rq_zp = qext ? j_quant[28:21] : 8'sd0;
    ai_requant u_rq (.acc(rq_acc), .bias(rq_bias), .use_bias(j_usebias && !nrm_op),
        .scale(rq_scale), .shift(j_quant[20:16]), .relu(j_relu),
        .fmt(j_fmt), .act(rq_act), .lsh(j_aux[4:0]), .clo(j_aux[15:0]), .chi(j_aux[31:16]),
        .rmode(rq_rmode), .zp(rq_zp), .pbias(rq_pb), .result(rq_res));

    // ------------------------------------------------------------ packer
    reg         rq_push, rq_lastc, rqq_en, rqq_last;   // requant -> register -> packer (cuts the critical path)
    reg  [31:0] rqq_data;
    reg         pk_clear, pk_en, pk_last;
    reg  [31:0] pk_data;
    reg  [1:0]  pk_fmt;
    wire        pk_we; wire [10:0] pk_wa; wire [31:0] pk_wd;
    ai_packer u_pk (.clk(clk), .rst_n(core_rst_n), .clear(pk_clear),
        .en(pk_en), .data(pk_data), .fmt(pk_fmt), .last(pk_last), .base(j_c[10:0]),
        .we(pk_we), .waddr(pk_wa), .wdata(pk_wd));

    // ------------------------------------------------------------ sequencer
    reg         v1, last1; reg [10:0] w1; reg u4h;
    reg         v2, last2; reg signed [32:0] dot_r;
    reg  [10:0] rowA, rowB;
    reg  [15:0] ptr;                 // GPREP running pixel offset
    reg  [2:0]  err_code, last_err;
    reg  [2:0]  irq_stat;
    reg  [15:0] jobs_done;
    reg  [31:0] perf_cyc, perf_mac, perf_dma, perf_ovl;
    integer ci;
    // Stage 11: descriptor-list runner + argmax
    reg        run_active, run_irq;
    reg [5:0]  run_cnt, run_idx;
    reg [3:0]  rf_k;
    // Stage 18 ping-pong controller
    reg        pp_active, pp_irq, pp_derr;
    reg [4:0]  pp_k;
    reg [15:0] pp_nt, pp_t, pp_iw, pp_ow;
    reg [31:0] pp_ein, pp_eout, pp_ist, pp_ost, pp_lin, pp_sout;
    reg [10:0] pp_ib0, pp_ib1, pp_ob0, pp_ob1;
    reg [31:0] pp_cmd, pp_b, pp_bias, pp_dim, pp_quant, perf_pp;
    wire [7:0] pp_op = pp_cmd[7:0];
    wire pp_op_ok = (pp_op >= 8'h03 && pp_op <= 8'h0A) || (pp_op >= 8'h0C && pp_op <= 8'h0F) || pp_op == OP_GACT || pp_op == OP_GUNP4 ||
                     (pp_op >= 8'h13 && pp_op <= 8'h18);
    // Stage 18.1: ping/pong buffer sanity.  All four scratch ranges must fit in the RAM and be pairwise
    // disjoint (buffer 1 only matters when there is more than one tile).
    wire [16:0] pp_ib0s = {6'd0, pp_ib0}, pp_ib1s = {6'd0, pp_ib1}, pp_ob0s = {6'd0, pp_ob0}, pp_ob1s = {6'd0, pp_ob1};
    wire [16:0] pp_ib0e = pp_ib0s + {1'b0, pp_iw}, pp_ib1e = pp_ib1s + {1'b0, pp_iw};
    wire [16:0] pp_ob0e = pp_ob0s + {1'b0, pp_ow}, pp_ob1e = pp_ob1s + {1'b0, pp_ow};
    wire pp_two = (pp_nt > 16'd1);
    wire pp_rng_bad = (pp_ib0e > 17'd2048) || (pp_ob0e > 17'd2048) ||
                      (pp_two && ((pp_ib1e > 17'd2048) || (pp_ob1e > 17'd2048)));
    wire pp_ov_bad  = (pp_ib0s < pp_ob0e && pp_ob0s < pp_ib0e) ||
                      (pp_two && ((pp_ib0s < pp_ib1e && pp_ib1s < pp_ib0e) || (pp_ob0s < pp_ob1e && pp_ob1s < pp_ob0e) ||
                                  (pp_ib0s < pp_ob1e && pp_ob1s < pp_ib0e) || (pp_ib1s < pp_ob0e && pp_ob0s < pp_ib1e) ||
                                  (pp_ib1s < pp_ob1e && pp_ob1s < pp_ib1e)));
    wire pp_bad = (pp_nt == 16'd0) || (pp_iw == 16'd0) || (pp_ow == 16'd0) || !pp_op_ok ||
                  (pp_ein[1:0] != 2'b00) || (pp_ist[1:0] != 2'b00) || (pp_eout[1:0] != 2'b00) || (pp_ost[1:0] != 2'b00) ||
                  pp_rng_bad || pp_ov_bad;
    wire pp_dma_idle = !dma_inflight && !pd_valid && !dma_wpend;
    reg [15:0] am_i, am_idx1, am_bidx;
    reg        am_v1, am_last1, am_first;
    reg [1:0]  am_ln, am_wr;
    reg signed [31:0] am_best;

    wire        is_dma = (j_op == OP_DMA_LD) || (j_op == OP_DMA_ST);
    wire        dma_hold = (is_dma && (j_async ? pd_valid : dma_any)) || (j_waitdma && dma_any) ||
                           ((j_op == OP_GRUN || j_op == OP_GPING) && dma_any) || sched_hold;
    wire [15:0] kelem  = j_dim[31:16];
    wire        is_mm  = (j_op == OP_GMATMUL) || (j_op == OP_GMAC);

    wire        [7:0]  am_b   = sel_byte(rdata0, am_ln);
    wire signed [31:0] am_val = j_prec ? $signed(rdata0) : {{24{am_b[7]}}, am_b};
    // read addressing
    wire mm_run = (jstate == J_MM_RUN);
    wire [15:0] wbyte = wptr + {12'd0, wk};
    assign eng_ra0 = (jstate == J_STREAM || jstate == J_QSTREAM) ? (j_a[10:0] + cnt_issue[10:0]) :
                     (jstate == J_PSTREAM)  ? (j_a[10:0] + ptr[10:0])         :
                     (jstate == J_CV_WLD)   ? (j_b[10:0] + wbyte[12:2])       :
                     (jstate == J_CV_PLANE) ? (j_a[10:0] + cv_a0[12:2])       :
                     (jstate == J_POOL)     ? (j_a[10:0] + pl_a0[12:2])      :
                     (jstate == J_RF)       ? (DESC_BASE + {run_idx[4:0], 3'b000} + {8'd0, rf_k[2:0]}) :
                     (jstate == J_PP_RF)    ? (DESC_BASE + {7'd0, pp_k[3:0]}) :
                     (jstate == J_AM)       ? (j_a[10:0] + (j_prec ? am_i[10:0] : am_i[12:2])) :
                     (jstate == J_U4)       ? (j_a[10:0] + cnt_issue[11:1]) :
                     (jstate == J_GP_RUN)   ? (j_a[10:0] + gp_pa[12:2]) :
                     (jstate == J_BN_RUN)   ? (j_a[10:0] + (j_prec ? bn_g[10:0] : bn_g[12:2])) :
                     (jstate == J_LN_ST)    ? (j_a[10:0] + ln_rb[10:0] + ln_w[10:0]) :
                     (jstate == J_LN_P2)    ? (j_a[10:0] + ln_rb[10:0] + cnt_issue[12:2]) :
                     (jstate == J_TR_RUN)   ? (j_a[10:0] + tr_p[12:2]) :
                     (jstate == J_ZM_RUN)   ? (j_a[10:0] + cnt_issue[10:0]) :
                     (jstate == J_SM_MX || jstate == J_SM_SUM || jstate == J_SM_OUT) ?
                         (j_a[10:0] + ((sm_if == 2'd0) ? sm_gi[12:2] : (sm_if == 2'd1) ? sm_gi[11:1] : sm_gi[10:0])) :
                                              (rowA + cnt_issue[10:0]);
    assign eng_ra1 = tm_any                 ? (j_bias[10:0] + {3'd0, tm_j0} + (tm_pre ? 11'd0 : {7'd0, tm_nxtc})) :
                     em_busy_any            ? (j_bias[10:0] + {3'd0, em_j0} + (em_pre ? 11'd0 : {6'd0, em_idx} + 11'd1)) :
                     (jstate == J_BN_RUN || jstate == J_BN_FL) ? (j_bias[10:0] + {bn_c[9:0], 1'b0}) :
                     (jstate == J_LN_P2  || jstate == J_LN_FL) ? (j_bias[10:0] + {ln_pi[9:0], 1'b0}) :
                     (jstate == J_STREAM)   ? (j_b[10:0]    + cnt_issue[10:0]) :
                     (jstate == J_QSTREAM)  ? (j_bias[10:0] + cnt_issue[10:0]) :
                     (jstate == J_CV_WLD)   ? (j_bias[10:0] + {3'd0, cv_oc})   :
                     (jstate == J_CV_PLANE) ? (j_a[10:0] + cv_a1[12:2])        :
                     (jstate == J_POOL)     ? (j_a[10:0] + pl_a1[12:2])        :
                     (mm_run && cnt_issue < mm_kw) ? (rowB + cnt_issue[10:0])  :
                                              (j_bias[10:0] + {3'd0, mm_j});  // bias is fetched while the MAC pipe drains
    assign eng_ra2 = j_a[10:0] + cv_a2[12:2];
    assign eng_ra3 = (jstate == J_BN_RUN || jstate == J_BN_FL) ? (j_bias[10:0] + {bn_c[9:0], 1'b0} + 11'd1) :
                     (jstate == J_LN_P2  || jstate == J_LN_FL) ? (j_bias[10:0] + {ln_pi[9:0], 1'b0} + 11'd1) :
                                                                  (j_aux[10:0] + p2[10:0]);

    // write path
    wire vec_we = (jstate == J_STREAM) && v1;
    wire cv_psum_we = (jstate == J_CV_PLANE) && e3 && !cv_last_ic;
    wire am_we = (jstate == J_AM_WR);
    wire u4_we = (jstate == J_U4) && v1;
    function [31:0] u4_word; input [31:0] w; input half; input uns; input signed [7:0] z;
        integer k; reg [3:0] nb; reg signed [9:0] x;
        begin
            for (k = 0; k < 4; k = k + 1) begin
                nb = half ? w[16 + 4*k +: 4] : w[4*k +: 4];
                x  = uns ? {6'd0, nb} : {{6{nb[3]}}, nb};
                x  = x - z;
                if (x > 10'sd127) x = 10'sd127; else if (x < -10'sd128) x = -10'sd128;
                u4_word[8*k +: 8] = x[7:0];
            end
        end
    endfunction
    wire [31:0] u4_out = u4_word(rdata0, u4h, j_cmd[8], j_quant[28:21]);
    assign eng_we = vec_we | pk_we | cv_psum_we | am_we | u4_we;
    assign eng_wa = (vec_we | u4_we) ? (j_c[10:0] + w1) : cv_psum_we ? (j_aux[10:0] + p3[10:0]) :
                    am_we ? (j_c[10:0] + {9'd0, am_wr}) : pk_wa;
    assign eng_wd = u4_we ? u4_out : vec_we ? ((j_op == OP_GRELU) ? simd_relu : simd_vadd) :
                    cv_psum_we ? cv_total :
                    am_we ? (am_wr[0] ? am_best : {16'd0, am_bidx}) : pk_wd;

    // GPREP gray conversion on pipeline-stage-1 pixel
    wire [15:0] gray_sum = rdata0[23:16]*8'd77 + rdata0[15:8]*8'd150 + rdata0[7:0]*8'd29;
    wire [7:0]  gray8    = gray_sum[15:8];
    wire [7:0]  gray_o   = j_center ? {~gray8[7], gray8[6:0]} : gray8;   // -128 mod 256

    // packer control (combinational from sequencer state)
    always @(*) begin
        pk_en = 1'b0; pk_data = 32'd0; pk_last = 1'b0; pk_fmt = j_fmt; rq_push = 1'b0; rq_lastc = 1'b0;
        case (jstate)
            J_MM_EMIT: begin
                rq_push = 1'b1;
                rq_lastc = (mm_i == mm_M - 8'd1) && (mm_j == mm_N - 8'd1);
            end
            J_QSTREAM: if (v1) begin rq_push = 1'b1; rq_lastc = last1; end
            J_CV_PLANE: if (e4) begin
                rq_push = 1'b1; rq_lastc = last4p && (cv_oc == cv_OC - 8'd1);
            end
            J_POOL: if (ppv1 && pk1) begin
                pk_en = 1'b1; pk_data = {{24{pool_out[7]}}, pool_out}; pk_last = plast1; pk_fmt = 2'd1;
            end
            J_PSTREAM: if (v1) begin
                pk_en = 1'b1; pk_data = {24'd0, gray_o}; pk_last = last1; pk_fmt = 2'd1;
            end
            J_GP_EM:  if (!(gp_avg && gp_ad)) begin pk_en = 1'b1; pk_data = gp_fix ? {{24{gp_fix8[7]}}, gp_fix8} : {{24{gp_pm[7]}}, gp_pm}; pk_last = gp_lastout; pk_fmt = 2'd1; end
            J_GP_DW:  if (dv24_done) begin pk_en = 1'b1; pk_data = {{24{gp_avg8[7]}}, gp_avg8}; pk_last = gp_lastout; pk_fmt = 2'd1; end
            J_BN_RUN: if (v1) begin rq_push = 1'b1; rq_lastc = 1'b0; end
            J_BN_FL:  if (v1) begin rq_push = 1'b1; rq_lastc = (bn_c == bn_C - 16'd1); end
            J_LN_P2:  if (v1) begin rq_push = 1'b1; rq_lastc = 1'b0; end
            J_LN_FL:  if (v1) begin rq_push = 1'b1; rq_lastc = (ln_row == ln_R - 16'd1); end
            J_ZM_RUN: if (v1 && zm_emit) begin pk_en = 1'b1; pk_data = zm_accn; pk_last = last1; pk_fmt = 2'd0; end
            J_SM_OUT: if (sm_v2) begin pk_en = 1'b1; pk_data = {16'd0, sm_p}; pk_last = sm_l2 && (sm_row == sm_R - 16'd1); pk_fmt = j_fmt; end
            J_TR_RUN: if (v1) begin pk_en = 1'b1; pk_data = {24'd0, sel_byte(rdata0, tr_ln)}; pk_last = last1; pk_fmt = 2'd1; end
            default: ;
        endcase
        if (em_busy) begin rq_push = 1'b1; rq_lastc = em_final && (em_idx == em_n - 5'd1); end
        if (rqq_en) begin pk_en = 1'b1; pk_data = rqq_data; pk_last = rqq_last; pk_fmt = j_fmt; end
    end

    wire signed [33:0] acc_sum = $signed({acc[31], acc}) + $signed({dot_r[32], dot_r});
    wire signed [31:0] acc_nxt = (acc_sum >  34'sd2147483647) ? 32'sh7FFFFFFF :
                                 (acc_sum < -34'sd2147483648) ? 32'sh80000000 : acc_sum[31:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            jstate<=J_IDLE; pop<=0; dma_start<=0; pk_clear<=0; rqq_en<=0; rqq_data<=0; rqq_last<=0;
            dma_inflight<=0; pd_valid<=0; d_dir<=0; d_ext<=0; d_sp<=0; d_n<=0; dma_irq<=0;
            pd_dir<=0; pd_ext<=0; pd_sp<=0; pd_n<=0; pd_irq<=0; perf_dma<=0; perf_ovl<=0;
            j_cmd<=0; j_a<=0; j_b<=0; j_c<=0; j_bias<=0; j_dim<=0; j_quant<=0; j_aux<=0;
            cnt_issue<=0; v1<=0; last1<=0; w1<=0; v2<=0; last2<=0; dot_r<=0; acc<=0;
            mm_i<=0; mm_j<=0; mm_M<=0; mm_N<=0; mm_kw<=0; rowA<=0; rowB<=0; ptr<=0;
            err_code<=0; last_err<=0; irq_stat<=0; jobs_done<=0; perf_cyc<=0; perf_mac<=0; perf_haz<=0; perf_ooo<=0;
            bias_r<=0; sum_r<=0; cv_oc<=0; cv_ic<=0; cv_H<=0; cv_W<=0; cv_IC<=0; cv_OC<=0; cv_OH<=0; cv_OW<=0;
            cv_s2<=0; cv_p1<=0; cv_py<=0; cv_HW<=0; wptr<=0; plane_byte<=0; rowaddr<=0; pix<=0; p1<=0; p2<=0; p3<=0;
            wk<=0; wl<=0; rtop<=0; cf<=0; ncols<=0; cy<=0; issuing<=0; f1<=0; e1<=0; e2<=0; e3<=0;
            last1c<=0; last2c<=0; last3c<=0; pv1<=0; ln0<=0; ln1<=0; ln2<=0;
            e4<=0; last4p<=0; total_q<=0; pc<=0; poy<=0; pox<=0; pkk<=0; pk1<=0; plast1<=0; ppv1<=0; prow<=0; chbase<=0; pln0<=0; pln1<=0; pm<=0;
            for (ci = 0; ci < 9; ci = ci + 1) begin cw[ci] <= 8'sd0; win[ci] <= 8'sd0; end
            run_active<=0; run_irq<=0; run_cnt<=0; run_idx<=0; rf_k<=0;
            pp_active<=0; pp_irq<=0; pp_derr<=0; pp_k<=0; pp_nt<=0; pp_t<=0; pp_iw<=0; pp_ow<=0; pp_ein<=0; pp_eout<=0;
            pp_ist<=0; pp_ost<=0; pp_lin<=0; pp_sout<=0; pp_ib0<=0; pp_ib1<=0; pp_ob0<=0; pp_ob1<=0;
            pp_cmd<=0; pp_b<=0; pp_bias<=0; pp_dim<=0; pp_quant<=0; perf_pp<=0;
            acc_t<=0; out_t<=0; dot_t_r<=0; tn_tileA<=0; tn_i0<=0; tm_pre<=0; tm_busy<=0; tm_final<=0;
            tm_er<=0; tm_ec<=0; tm_nr<=0; tm_nc<=0; tm_i0<=0; tm_j0<=0; tw_v<=0; tw_wa<=0; tw_wd<=0; tw_ws<=0;
            vw_v1<=0; vw_last1<=0; vw_base1<=0; vw_n1<=0;
            acc_f<=0; out_f<=0; dotw_r<=0; wm_j0<=0; wm_tileB<=0; em_pre<=0; em_busy<=0; em_final<=0;
            em_idx<=0; em_n<=0; em_j0<=0; wv1<=0; wlast1<=0; wv2<=0; wlast2<=0;
            gp_H<=0; gp_W<=0; gp_C<=0; gp_K<=0; gp_S<=0; gp_OH<=0; gp_OW<=0; gp_c<=0; gp_oy<=0; gp_ox<=0; gp_wy<=0; gp_wx<=0;
            gp_y1<=0; gp_x1<=0; gp_x0<=0; gp_avg<=0; gp_ad<=0; gp_iss<=0; gp_neg<=0; gp_cb<=0; gp_hw<=0; gp_cnt<=0; gp_ln<=0;
            gp_rcp<=0; gp_pm<=0; gp_sum<=0; tg_i<=0; tg_max<=0; tg_ph<=0; tg_fix<=0; tgy0q<=0; tgy1q<=0; tgx0q<=0; tgx1q<=0;
            tgy0r<=0; tgy1r<=0; tgx0r<=0; tgx1r<=0; dv24_start<=0; dv24_num<=0; dv24_den<=0;
            bn_hw<=0; bn_C<=0; bn_c<=0; bn_g<=0; bn_ln<=0;
            ln_N<=0; ln_R<=0; ln_row<=0; ln_rb<=0; ln_nw<=0; ln_w<=0; ln_ln<=0; ln_k<=0; ln_sum<=0; ln_sq<=0; ln_mean<=0; ln_s4<=0; ln_r<=0;
            dv48_start<=0; sq_start<=0; dv48_num<=0; dv48_den<=0; sq_x<=0;
            sp_en<=0; sp_mask<=0; sp_c<=0; sp_ma<=0; sp_mb<=0; sp_mw<=0; sp_nch<=0; perf_skip<=0; perf_steps<=0; zm_R<=0; zm_kw<=0; zm_w<=0; zm_row<=0; zm_acc<=0;
            sm_N<=0; sm_R<=0; sm_row<=0; sm_rb<=0; sm_iss<=0; sm_v1<=0; sm_l1<=0; sm_v2<=0; sm_l2<=0; sm_ln<=0; sm_mx<=0; sm_e<=0; sm_sum<=0; sm_rcp<=0;
            tr_R<=0; tr_C<=0; tr_i<=0; tr_j<=0; tr_p<=0; tr_iss<=0; tr_ln<=0;
            u4h<=0; am_i<=0; am_idx1<=0; am_bidx<=0; am_v1<=0; am_last1<=0; am_first<=0; am_ln<=0; am_wr<=0; am_best<=0;
        end else begin
            pop <= 1'b0; dma_start <= 1'b0; pk_clear <= 1'b0; dv24_start <= 1'b0; dv48_start <= 1'b0; sq_start <= 1'b0;
            rqq_en <= rq_push && !soft_rst; rqq_data <= rq_res; rqq_last <= rq_lastc;
            // host W1C of IRQ status
            if (reg_wr && roff == 12'h00C) begin irq_stat <= irq_stat & ~host_data[2:0]; if (host_data[2]) last_err <= ERR_NONE; end
            // queue overflow
            if (push_req && f_full) begin irq_stat[2] <= 1'b1; last_err <= ERR_QFULL; end
            if (job_active) perf_cyc <= perf_cyc + 32'd1;
            if (dma_inflight) perf_dma <= perf_dma + 32'd1;
            if (jstate == J_DECODE && sched_hold) perf_haz <= perf_haz + 32'd1;
            if (dma_inflight && jstate != J_IDLE && jstate != J_DECODE && jstate != J_DMA &&
                jstate != J_FINISH && jstate != J_ERROR && jstate != J_RUN_DMA && jstate != J_RF && (jstate < J_PP_DMA || jstate >= J_U4))
                perf_ovl <= perf_ovl + 32'd1;
            // ---- DMA completion / launch of the pending transfer
            if (dma_done || dma_err) begin
                dma_inflight <= 1'b0;
                if (dma_done && dma_irq) irq_stat[0] <= 1'b1;
            end
            if (dma_err && pp_active) pp_derr <= 1'b1;
            if (dma_err && jstate != J_DMA && jstate != J_RUN_DMA && jstate != J_PP_DMA && jstate != J_PP_WAIT0) begin irq_stat[2] <= 1'b1; last_err <= ERR_AXI; end
            if (!dma_inflight && !dma_wpend && pd_valid) begin
                d_dir <= pd_dir; d_ext <= pd_ext; d_sp <= pd_sp; d_n <= pd_n; dma_irq <= pd_irq;
                dma_start <= 1'b1; dma_inflight <= 1'b1; pd_valid <= 1'b0;
            end

            // ---- Stage 15: tensor tile store sequencer (requant + byte-strobe write)
            tw_v <= tm_busy && !soft_rst;
            if (tm_busy) begin
                tw_wa <= j_c[10:0] + tm_wsel[10:0];
                case (j_fmt)
                    2'd1:    begin tw_wd <= {4{rq_res[7:0]}};  tw_ws <= 4'b0001 << tm_eidx[1:0]; end
                    2'd2:    begin tw_wd <= {2{rq_res[15:0]}}; tw_ws <= tm_eidx[0] ? 4'b1100 : 4'b0011; end
                    default: begin tw_wd <= rq_res;            tw_ws <= 4'b1111; end
                endcase
            end
            if (tm_pre) begin tm_pre <= 1'b0; tm_busy <= 1'b1; tm_er <= 4'd0; tm_ec <= 4'd0; end
            else if (tm_busy) begin
                if (!tm_lastr) tm_er <= tm_er + 4'd1;
                else begin
                    tm_er <= 4'd0;
                    if (tm_ec + 4'd1 < tm_nc) tm_ec <= tm_ec + 4'd1; else tm_busy <= 1'b0;
                end
            end
            // ---- Stage 13: tile emit sequencer (requant + pack, overlaps next tile)
            if (em_pre) begin em_pre <= 1'b0; em_busy <= 1'b1; em_idx <= 5'd0; end
            else if (em_busy) begin
                if (em_idx == em_n - 5'd1) em_busy <= 1'b0; else em_idx <= em_idx + 5'd1;
            end
            if (soft_rst) begin
                jstate <= J_IDLE; v1<=0; v2<=0; dma_inflight<=0; pd_valid<=0; run_active<=0; am_v1<=0; pp_active<=0; pp_derr<=0;
                em_pre<=0; em_busy<=0; wv1<=0; wv2<=0; vw_v1<=0; tm_pre<=0; tm_busy<=0;
            end else case (jstate)
            // ---------------------------------------------------------- IDLE
            J_IDLE: if (sel_v) begin
                {j_aux, j_quant, j_dim, j_bias, j_c, j_b, j_a, j_cmd} <= q_sel;
                jstate <= J_DECODE;
                if (sel_i != 2'd0) perf_ooo <= perf_ooo + 32'd1;
            end
            // -------------------------------------------------------- DECODE
            J_DECODE: begin
                cnt_issue <= 16'd0; v1 <= 1'b0; v2 <= 1'b0; ptr <= 16'd0; acc <= 32'sd0;
                pk_clear <= 1'b1; err_code <= ERR_NONE;
                if (dma_hold) begin end else case (j_op)
                OP_NOP: jstate <= J_FINISH;
                OP_DMA_LD, OP_DMA_ST: begin
                    if (vlen == 16'd0 || (j_op == OP_DMA_LD ? j_a[1:0] : j_c[1:0]) != 2'b00) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else if (j_async) begin
                        if (!dma_inflight && !dma_wpend) begin     // DMA free (and nothing pending): launch now
                            d_dir <= (j_op == OP_DMA_ST); d_ext <= (j_op == OP_DMA_ST) ? j_c : j_a;
                            d_sp  <= (j_op == OP_DMA_ST) ? j_a[10:0] : j_c[10:0]; d_n <= vlen;
                            dma_irq <= j_irq; dma_start <= 1'b1; dma_inflight <= 1'b1;
                        end else begin               // park it in the pending slot
                            pd_dir <= (j_op == OP_DMA_ST); pd_ext <= (j_op == OP_DMA_ST) ? j_c : j_a;
                            pd_sp  <= (j_op == OP_DMA_ST) ? j_a[10:0] : j_c[10:0]; pd_n <= vlen;
                            pd_irq <= j_irq; pd_valid <= 1'b1;
                        end
                        jstate <= J_FINISH;
                    end else begin                   // synchronous: DMA is idle (see dma_hold)
                        d_dir <= (j_op == OP_DMA_ST); d_ext <= (j_op == OP_DMA_ST) ? j_c : j_a;
                        d_sp  <= (j_op == OP_DMA_ST) ? j_a[10:0] : j_c[10:0]; d_n <= vlen;
                        dma_irq <= 1'b0; dma_start <= 1'b1; dma_inflight <= 1'b1; jstate <= J_DMA;
                    end
                end
                OP_GVADD, OP_GRELU: begin
                    if (vlen == 16'd0) begin err_code <= ERR_PARAM; jstate <= J_ERROR; end
                    else jstate <= J_STREAM;
                end
                OP_GQUANT: begin
                    if (vlen == 16'd0) begin err_code <= ERR_PARAM; jstate <= J_ERROR; end
                    else jstate <= J_QSTREAM;
                end
                OP_GACT: begin                       // Stage 19: bias + activation + quantise (+INT4 pack)
                    if (vlen == 16'd0 || j_cmd[23:21] > 3'd4) begin err_code <= ERR_PARAM; jstate <= J_ERROR; end
                    else jstate <= J_QSTREAM;
                end
                OP_GUNP4: begin                      // Stage 20: INT4 -> INT8 unpack with zero point
                    if (vlen == 16'd0 || vlen > 16'd1024) begin err_code <= ERR_PARAM; jstate <= J_ERROR; end
                    else jstate <= J_U4;
                end
                OP_GPREP: begin
                    if (vlen == 16'd0) begin err_code <= ERR_PARAM; jstate <= J_ERROR; end
                    else jstate <= J_PSTREAM;
                end
                OP_GMAC, OP_GMATMUL: begin
                    mm_M <= (j_op == OP_GMAC) ? 8'd1 : j_dim[7:0];
                    mm_N <= (j_op == OP_GMAC) ? 8'd1 : j_dim[15:8];
                    mm_kw <= j_prec ? {1'b0, kelem[15:1]} : {2'b00, kelem[15:2]};
                    mm_i <= 8'd0; mm_j <= 8'd0; rowA <= j_a[10:0]; rowB <= j_b[10:0];
                    if (kelem == 16'd0 || (j_prec ? kelem[0] : (kelem[1:0] != 2'b00)) ||
                        (j_op == OP_GMATMUL && (j_dim[7:0] == 8'd0 || j_dim[15:8] == 8'd0)) ||
                        j_fmt == 2'd3) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else jstate <= J_MM_RUN;
                end
                OP_GTENSOR: begin
                    mm_M <= j_dim[7:0]; mm_N <= j_dim[15:8];
                    mm_kw <= j_prec ? {1'b0, kelem[15:1]} : {2'b00, kelem[15:2]};
                    tn_i0 <= 8'd0; wm_j0 <= 8'd0; tn_tileA <= j_a[10:0]; wm_tileB <= j_b[10:0];
                    acc_t <= {MR*NCOL*32{1'b0}}; wv1 <= 1'b0; wv2 <= 1'b0;
                    sp_en <= j_cmd[29]; sp_ma <= j_aux[10:0]; sp_mb <= j_aux[26:16]; sp_mw <= sp_mwc; sp_nch <= sp_mwc; sp_c <= 4'd0; sp_mask <= 256'd0;
                    if (kelem == 16'd0 || (j_prec ? kelem[0] : (kelem[1:0] != 2'b00)) ||
                        j_dim[7:0] == 8'd0 || j_dim[15:8] == 8'd0 || j_fmt == 2'd3 || (j_cmd[29] && zm_kwc > 16'd256)) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else jstate <= j_cmd[29] ? J_TN_SM0 : J_TN_RUN;
                end
                OP_GVEC: begin
                    vw_v1 <= 1'b0;
                    if (vlen == 16'd0) begin err_code <= ERR_PARAM; jstate <= J_ERROR; end
                    else jstate <= J_VW_RUN;
                end
                OP_GMATMULW: begin
                    mm_M <= j_dim[7:0]; mm_N <= j_dim[15:8];
                    mm_kw <= j_prec ? {1'b0, kelem[15:1]} : {2'b00, kelem[15:2]};
                    mm_i <= 8'd0; wm_j0 <= 8'd0; rowA <= j_a[10:0]; wm_tileB <= j_b[10:0];
                    acc_f <= {NCOL*32{1'b0}}; wv1 <= 1'b0; wv2 <= 1'b0;
                    if (kelem == 16'd0 || (j_prec ? kelem[0] : (kelem[1:0] != 2'b00)) ||
                        j_dim[7:0] == 8'd0 || j_dim[15:8] == 8'd0 || j_fmt == 2'd3) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else jstate <= J_WM_RUN;
                end
                OP_GCONV3: begin
                    cv_H <= j_dim[7:0]; cv_W <= j_dim[15:8]; cv_IC <= j_dim[23:16]; cv_OC <= j_dim[31:24];
                    cv_s2 <= j_cmd[15]; cv_p1 <= j_cmd[16]; cv_py <= j_cmd[16] && !j_cmd[19];
                    cv_OH <= dc_OH[7:0]; cv_OW <= dc_OW[7:0];
                    cv_HW <= j_dim[7:0] * j_dim[15:8];
                    ncols <= j_cmd[15] ? ({1'b0, dc_OW} - 10'd1) * 10'd2 + 10'd3 : {1'b0, dc_OW} + 10'd2;
                    cv_oc <= 8'd0; cv_ic <= 8'd0; wptr <= 16'd0; plane_byte <= 16'd0; wk <= 4'd0;
                    if (dc_OH == 9'd0 || dc_OW == 9'd0 || dc_OH > 9'd255 || dc_OW > 9'd255 ||
                        j_dim[23:16] == 8'd0 || j_dim[31:24] == 8'd0 || j_fmt != 2'd1 ||
                        (j_cmd[20] && j_dim[23:16] != j_dim[31:24])) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else jstate <= J_CV_WLD;
                end
                OP_GPOOL2: begin
                    cv_H <= j_dim[7:0]; cv_W <= j_dim[15:8]; cv_IC <= j_dim[23:16];
                    cv_OH <= {1'b0, j_dim[7:1]}; cv_OW <= {1'b0, j_dim[15:9]};
                    cv_HW <= j_dim[7:0] * j_dim[15:8];
                    pc <= 8'd0; poy <= 8'd0; pox <= 8'd0; pkk <= 1'b0; prow <= 16'd0; chbase <= 16'd0;
                    issuing <= 1'b1; ppv1 <= 1'b0;
                    if (j_dim[7:0] < 8'd2 || j_dim[15:8] < 8'd2 || j_dim[23:16] == 8'd0) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else jstate <= J_POOL;
                end
                OP_GRUN: begin
                    if (run_active || vlen == 16'd0 || vlen > 16'd32 || j_a[1:0] != 2'b00) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else begin               // DMA is idle (see dma_hold): fetch the descriptor table
                        run_cnt <= vlen[5:0]; run_idx <= 6'd0; run_irq <= j_irq; rf_k <= 4'd0;
                        d_dir <= 1'b0; d_ext <= j_a; d_sp <= DESC_BASE; d_n <= {vlen[12:0], 3'b000};
                        dma_irq <= 1'b0; dma_start <= 1'b1; dma_inflight <= 1'b1; jstate <= J_RUN_DMA;
                    end
                end
                OP_GPING: begin
                    if (run_active || pp_active || j_a[1:0] != 2'b00) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else begin               // DMA is idle (see dma_hold): fetch the control block
                        pp_irq <= j_irq; pp_k <= 5'd0; pp_derr <= 1'b0;
                        d_dir <= 1'b0; d_ext <= j_a; d_sp <= DESC_BASE; d_n <= 16'd16;
                        dma_irq <= 1'b0; dma_start <= 1'b1; dma_inflight <= 1'b1; jstate <= J_PP_DMA;
                    end
                end
                OP_GARGMAX: begin
                    am_i <= 16'd0; am_first <= 1'b1; am_wr <= 2'd0; am_v1 <= 1'b0;
                    if (vlen == 16'd0) begin err_code <= ERR_PARAM; jstate <= J_ERROR; end
                    else jstate <= J_AM;
                end
                OP_GPOOL: begin
                    gp_H <= j_dim[7:0]; gp_W <= j_dim[15:8]; gp_C <= j_dim[23:16];
                    gp_avg <= j_cmd[20]; gp_ad <= j_cmd[21]; gp_K <= {4'd0, gp_kk}; gp_S <= {4'd0, gp_ss};
                    gp_OH <= gp_oh_w; gp_OW <= gp_ow_w; gp_hw <= j_dim[7:0] * j_dim[15:8];
                    gp_c <= 8'd0; gp_oy <= 8'd0; gp_ox <= 8'd0; gp_cb <= 16'd0;
                    tg_i <= 9'd0; tg_ph <= 1'b0; tg_fix <= 16'd0; tg_max <= (gp_oh_w > gp_ow_w) ? {1'b0, gp_oh_w} : {1'b0, gp_ow_w};
                    tgy0q <= 9'd0; tgy0r <= 16'd0; tgx0q <= 9'd0; tgx0r <= 16'd0;
                    tgy1q <= 9'd0; tgy1r <= {8'd0, gp_oh_w} - 16'd1; tgx1q <= 9'd0; tgx1r <= {8'd0, gp_ow_w} - 16'd1;
                    v1 <= 1'b0;
                    if (j_dim[7:0] == 8'd0 || j_dim[15:8] == 8'd0 || j_dim[23:16] == 8'd0 || gp_oh_w == 8'd0 || gp_ow_w == 8'd0 ||
                        (!j_cmd[21] && (gp_kk == 4'd0 || gp_ss == 4'd0 || {4'd0, gp_kk} > j_dim[7:0] || {4'd0, gp_kk} > j_dim[15:8])) ||
                        gp_tot > 24'd8192) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else jstate <= J_GP_TBL;
                end
                OP_GNORM: begin
                    bn_hw <= j_dim[15:0]; bn_C <= j_dim[31:16]; bn_c <= 16'd0; bn_g <= 16'd0; v1 <= 1'b0;
                    if (j_dim[15:0] == 16'd0 || j_dim[31:16] == 16'd0 || j_fmt == 2'd0 || j_cmd[23:21] == 3'd2 || j_cmd[23:21] > 3'd4 ||
                        bn_tot > (j_prec ? 32'd2048 : 32'd8192)) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else jstate <= J_BN_RUN;
                end
                OP_GLNORM: begin
                    ln_N <= j_dim[15:0]; ln_R <= j_dim[31:16]; ln_row <= 16'd0; ln_rb <= 16'd0; ln_nw <= {2'b00, j_dim[15:2]}; ln_w <= 16'd0;
                    ln_sum <= 32'sd0; ln_sq <= 32'd0; v1 <= 1'b0;
                    if (j_dim[15:0] == 16'd0 || j_dim[1:0] != 2'b00 || j_dim[15:0] > 16'd1024 || j_dim[31:16] == 16'd0 ||
                        ln_tot > 32'd8192 || j_fmt == 2'd0 || j_cmd[23:21] == 3'd2 || j_cmd[23:21] > 3'd4) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else jstate <= J_LN_ST;
                end
                OP_GSOFTMAX: begin
                    sm_N <= j_dim[15:0]; sm_R <= j_dim[31:16]; sm_row <= 16'd0; sm_rb <= 16'd0; sm_mx <= SM_NEG;
                    sm_iss <= 1'b1; sm_v1 <= 1'b0; sm_v2 <= 1'b0;
                    if (j_dim[15:0] == 16'd0 || j_dim[15:0] > 16'd1024 || j_dim[31:16] == 16'd0 || sm_if == 2'd3 ||
                        (j_fmt != 2'd1 && j_fmt != 2'd2) ||
                        sm_tot > ((sm_if == 2'd0) ? 32'd8192 : (sm_if == 2'd1) ? 32'd4096 : 32'd2048)) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else jstate <= J_SM_MX;
                end
                OP_GZMAP: begin
                    zm_R <= j_dim[15:0]; zm_kw <= zm_kwc; zm_w <= 16'd0; zm_row <= 16'd0; zm_acc <= 32'd0; v1 <= 1'b0; cnt_issue <= 16'd0;
                    if (j_dim[15:0] == 16'd0 || kelem == 16'd0 || (j_prec ? kelem[0] : (kelem[1:0] != 2'b00)) || zm_kwc > 16'd256 || zm_tot > 32'd2048) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else jstate <= J_ZM_RUN;
                end
                OP_GTRANS: begin
                    tr_C <= j_dim[15:0]; tr_R <= j_dim[31:16]; tr_i <= 16'd0; tr_j <= 16'd0; tr_p <= 16'd0; tr_iss <= 1'b1; v1 <= 1'b0;
                    if (j_dim[15:0] == 16'd0 || j_dim[31:16] == 16'd0 || ln_tot > 32'd8192) begin
                        err_code <= ERR_PARAM; jstate <= J_ERROR;
                    end else jstate <= J_TR_RUN;
                end
                default: begin err_code <= ERR_OP; jstate <= J_ERROR; end
                endcase
            end
            // ------------------------------------------- GRUN: table fetch + descriptor load
            J_RUN_DMA: begin
                if (dma_err)       begin err_code <= ERR_AXI; jstate <= J_ERROR; end
                else if (!dma_inflight && !dma_wpend) begin run_active <= 1'b1; rf_k <= 4'd0; jstate <= J_RF; end
            end
            J_RF: begin                          // 8 words, 1 per cycle (scratch read latency = 1)
                case (rf_k)
                    4'd1: j_cmd   <= rdata0;
                    4'd2: j_a     <= rdata0;
                    4'd3: j_b     <= rdata0;
                    4'd4: j_c     <= rdata0;
                    4'd5: j_bias  <= rdata0;
                    4'd6: j_dim   <= rdata0;
                    4'd7: j_quant <= rdata0;
                    4'd8: j_aux   <= rdata0;
                    default: ;
                endcase
                if (rf_k == 4'd8) begin
                    rf_k <= 4'd0;
                    jstate <= J_DECODE;
                end else rf_k <= rf_k + 4'd1;
            end
            // ------------------------------------------------------ GARGMAX
            J_AM: begin
                if (am_i < vlen) begin
                    am_v1 <= 1'b1; am_ln <= am_i[1:0]; am_idx1 <= am_i; am_last1 <= (am_i == vlen - 16'd1);
                    am_i <= am_i + 16'd1;
                end else am_v1 <= 1'b0;
                if (am_v1) begin
                    if (am_first || am_val > am_best) begin am_best <= am_val; am_bidx <= am_idx1; end
                    am_first <= 1'b0;
                    if (am_last1) begin am_v1 <= 1'b0; am_wr <= 2'd0; jstate <= J_AM_WR; end
                end
            end
            J_AM_WR: begin                       // eng_we writes index, then value
                am_wr <= am_wr + 2'd1;
                if (am_wr[0]) jstate <= J_FINISH;
            end
            // ------------------------------------------------------- DMA wait
            J_DMA: begin
                if (dma_err)       begin err_code <= ERR_AXI; jstate <= J_ERROR; end
                else if (!dma_inflight && !dma_wpend) jstate <= J_FINISH;
            end
            // ---------------------------------- GVADD / GRELU (1 word / cycle)
            J_STREAM: begin
                if (cnt_issue < vlen) begin
                    v1 <= 1'b1; w1 <= cnt_issue[10:0]; last1 <= (cnt_issue == vlen - 16'd1);
                    cnt_issue <= cnt_issue + 16'd1;
                end else v1 <= 1'b0;
                if (v1) perf_mac <= perf_mac + (j_op == OP_GVADD ? {28'd0, lanes} : 32'd0);
                if (v1 && last1) begin v1 <= 1'b0; jstate <= J_FINISH; end
            end
            // ------------------------------------------------------ GQUANT
            J_QSTREAM: begin
                if (cnt_issue < vlen) begin
                    v1 <= 1'b1; last1 <= (cnt_issue == vlen - 16'd1);
                    cnt_issue <= cnt_issue + 16'd1;
                end else v1 <= 1'b0;
                if (v1 && last1) begin v1 <= 1'b0; jstate <= J_FINISH; end
            end
            // ------------------------------------------------------- GUNP4 (1 output word / cycle)
            J_U4: begin
                if (cnt_issue < {vlen[14:0], 1'b0}) begin
                    v1 <= 1'b1; w1 <= cnt_issue[10:0]; u4h <= cnt_issue[0];
                    last1 <= (cnt_issue == {vlen[14:0], 1'b0} - 16'd1);
                    cnt_issue <= cnt_issue + 16'd1;
                end else v1 <= 1'b0;
                if (v1 && last1) begin v1 <= 1'b0; jstate <= J_FINISH; end
            end
            // ------------------------------------------------------- GPREP
            J_PSTREAM: begin
                if (cnt_issue < vlen) begin
                    v1 <= 1'b1; last1 <= (cnt_issue == vlen - 16'd1);
                    cnt_issue <= cnt_issue + 16'd1;
                    ptr <= ptr + ((j_dim[31:16] == 16'd0) ? 16'd1 : j_dim[31:16]);
                end else v1 <= 1'b0;
                if (v1 && last1) begin v1 <= 1'b0; jstate <= J_FINISH; end
            end
            // ------------------------------------- GMAC / GMATMUL inner loop
            J_MM_RUN: begin
                // stage 0: issue reads
                if (cnt_issue < mm_kw) begin
                    v1 <= 1'b1; last1 <= (cnt_issue == mm_kw - 16'd1);
                    cnt_issue <= cnt_issue + 16'd1;
                end else v1 <= 1'b0;
                // stage 1: SIMD dot of the words that just arrived
                v2 <= v1; last2 <= last1; dot_r <= simd_dot;
                // stage 2: accumulate
                if (v2) begin
                    acc <= acc_nxt; perf_mac <= perf_mac + {28'd0, lanes};
                    if (last2) jstate <= J_MM_EMIT;
                end
            end
            J_MM_EMIT: begin   // packer is writing the quantised element this cycle
                acc <= 32'sd0; cnt_issue <= 16'd0; v1 <= 1'b0; v2 <= 1'b0;
                if (mm_j == mm_N - 8'd1) begin
                    mm_j <= 8'd0; rowB <= j_b[10:0];
                    if (mm_i == mm_M - 8'd1) jstate <= J_FINISH;
                    else begin mm_i <= mm_i + 8'd1; rowA <= rowA + mm_kw[10:0]; jstate <= J_MM_RUN; end
                end else begin
                    mm_j <= mm_j + 8'd1; rowB <= rowB + mm_kw[10:0]; jstate <= J_MM_RUN;
                end
            end
            // ------------------------------------ GTENSOR: MR x NCOL output tile per pass
            J_TN_SM0: jstate <= J_TN_SM1;                                  // map addresses are presented this cycle
            J_TN_SM1: begin                                                // map words arrive: OR over the tile, AND A with B
                sp_mask <= ((sp_c == 4'd0) ? 256'd0 : sp_mask) | ({224'd0, sp_word} << {sp_c, 5'b0});
                if ({1'b0, sp_c} + 5'd1 < {1'b0, sp_nch}) begin sp_c <= sp_c + 4'd1; jstate <= J_TN_SM0; end
                else begin sp_c <= 4'd0; jstate <= J_TN_SM2; end
            end
            J_TN_SM2: begin                                                // mask complete
                sp_mask    <= sp_mk;                                       // bits at or above kw are ignored (conservative maps)
                perf_skip  <= perf_skip  + ({23'd0, mm_kw[8:0] - sp_pop(sp_mk)} * (j_prec ? (MR*NCOL*2) : (MR*NCOL*4)));
                perf_steps <= perf_steps + {23'd0, mm_kw[8:0] - sp_pop(sp_mk)};
                wv1 <= 1'b0; wv2 <= 1'b0;
                if (sp_mk == 256'd0) begin
                    // nothing to accumulate: acc_t is zero; hand an empty tile to the writer
                    jstate <= J_TN_NEXT;
                end else begin cnt_issue <= {7'd0, sp_ctz(sp_mk)}; jstate <= J_TN_RUN; end
            end
            J_TN_RUN: begin
                if (sp_en) begin
                    if (sp_mask != 256'd0) begin
                        wv1 <= 1'b1; wlast1 <= (sp_nx == 256'd0); sp_mask <= sp_nx; cnt_issue <= {7'd0, sp_ctz(sp_nx)};
                    end else wv1 <= 1'b0;
                end else if (cnt_issue < mm_kw) begin
                    wv1 <= 1'b1; wlast1 <= (cnt_issue == mm_kw - 16'd1);
                    cnt_issue <= cnt_issue + 16'd1;
                end else wv1 <= 1'b0;
                wv2 <= wv1; wlast2 <= wlast1; dot_t_r <= dot_t;
                if (wv2) begin
                    for (tq = 0; tq < MR*NCOL; tq = tq + 1)
                        acc_t[tq*32 +: 32] <= sat_add33(acc_t[tq*32 +: 32], dot_t_r[tq*33 +: 33]);
                    perf_mac <= perf_mac + (j_prec ? (MR*NCOL*2) : (MR*NCOL*4));
                    if (wlast2) jstate <= J_TN_NEXT;
                end
            end
            J_TN_NEXT: begin
                wv1 <= 1'b0; wv2 <= 1'b0;
                if (!tm_any && !tw_v) begin
                    out_t <= acc_t; acc_t <= {MR*NCOL*32{1'b0}};
                    tm_pre <= 1'b1; tm_nr <= tn_nr; tm_nc <= tn_nc; tm_i0 <= tn_i0; tm_j0 <= wm_j0; tm_final <= tn_final;
                    cnt_issue <= 16'd0;
                    if (tn_final) jstate <= J_TN_DRAIN;
                    else begin
                        if (tn_rowend) begin
                            wm_j0 <= 8'd0; wm_tileB <= j_b[10:0];
                            tn_i0 <= tn_i0 + MR; tn_tileA <= tn_tileA + (mm_kw[10:0] * MR);
                        end else begin
                            wm_j0 <= wm_j0 + NCOL; wm_tileB <= wm_tileB + (mm_kw[10:0] * NCOL);
                        end
                        jstate <= sp_en ? J_TN_SM0 : J_TN_RUN; sp_c <= 4'd0;
                    end
                end
            end
            J_TN_DRAIN: if (!tm_any && !tw_v) jstate <= J_FINISH;
            // ------------------------------------ GVEC: NV words per cycle
            J_VW_RUN: begin
                if (cnt_issue < vlen) begin
                    vw_v1 <= 1'b1; vw_base1 <= cnt_issue[10:0]; vw_n1 <= vw_n;
                    vw_last1 <= (cnt_issue + NV >= vlen);
                    cnt_issue <= cnt_issue + NV;
                end else vw_v1 <= 1'b0;
                if (vw_v1) begin
                    perf_mac <= perf_mac + (vw_n1 * lanes);
                    if (vw_last1) begin vw_v1 <= 1'b0; jstate <= J_FINISH; end
                end
            end
            // ------------------------------------ GMATMULW: NCOL columns per pass
            J_WM_RUN: begin
                if (cnt_issue < mm_kw) begin
                    wv1 <= 1'b1; wlast1 <= (cnt_issue == mm_kw - 16'd1);
                    cnt_issue <= cnt_issue + 16'd1;
                end else wv1 <= 1'b0;
                wv2 <= wv1; wlast2 <= wlast1; dotw_r <= dotw;      // stage 1: NCOL dots
                if (wv2) begin                                     // stage 2: NCOL accumulators
                    for (wc = 0; wc < NCOL; wc = wc + 1)
                        acc_f[wc*32 +: 32] <= sat_add33(acc_f[wc*32 +: 32], dotw_r[wc*33 +: 33]);
                    perf_mac <= perf_mac + (j_prec ? (NCOL*2) : (NCOL*4));
                    if (wlast2) jstate <= J_WM_NEXT;
                end
            end
            J_WM_NEXT: begin   // hand the finished tile to the emit sequencer, step to the next tile
                wv1 <= 1'b0; wv2 <= 1'b0;
                if (!em_busy_any) begin
                    out_f <= acc_f; acc_f <= {NCOL*32{1'b0}};
                    em_pre <= 1'b1; em_n <= wm_n; em_j0 <= wm_j0; em_final <= wm_final;
                    cnt_issue <= 16'd0;
                    if (wm_final) jstate <= J_WM_DRAIN;
                    else begin
                        if (wm_rowend) begin
                            wm_j0 <= 8'd0; wm_tileB <= j_b[10:0];
                            mm_i <= mm_i + 8'd1; rowA <= rowA + mm_kw[10:0];
                        end else begin
                            wm_j0 <= wm_j0 + NCOL; wm_tileB <= wm_tileB + (mm_kw[10:0] * NCOL);
                        end
                        jstate <= J_WM_RUN;
                    end
                end
            end
            J_WM_DRAIN: if (!em_busy_any) jstate <= J_FINISH;   // last element is packed this cycle
            // ------------------------------------ GCONV3: load 3x3 weights + bias
            J_CV_WLD: begin
                if (wk >= 4'd1) cw[wk - 4'd1] <= sel_byte(rdata0, wl);
                wl <= wptr[1:0] + wk[1:0];
                bias_r <= rdata1;
                if (wk == 4'd9) begin
                    wk <= 4'd0;
                    cy <= 8'd0; cf <= 10'd0; pix <= 16'd0; issuing <= 1'b1;
                    f1 <= 1'b0; e1 <= 1'b0; e2 <= 1'b0; e3 <= 1'b0; e4 <= 1'b0;
                    rtop    <= cv_py ? -11'sd1 : 11'sd0;
                    rowaddr <= cv_py ? (plane_byte - {8'd0, cv_W}) : plane_byte;
                    jstate <= J_CV_PLANE;
                end else wk <= wk + 4'd1;
            end
            // ------------------------------------ GCONV3: one input plane, 9 MACs/cycle
            J_CV_PLANE: begin
                // stage 0: issue 3 column bytes (one per window row)
                f1 <= issuing;
                e1 <= issuing && cv_e0;  last1c <= issuing && cv_last0;  p1 <= pix;
                pv1 <= {cv_rv2 && cv_colv, cv_rv1 && cv_colv, cv_rv0 && cv_colv};
                ln0 <= cv_a0[1:0]; ln1 <= cv_a1[1:0]; ln2 <= cv_a2[1:0];
                if (issuing) begin
                    if (cv_e0) pix <= pix + 16'd1;
                    if (cf == ncols - 10'd1) begin
                        cf <= 10'd0;
                        rtop    <= rtop + (cv_s2 ? 11'sd2 : 11'sd1);
                        rowaddr <= rowaddr + (cv_s2 ? {7'd0, cv_W, 1'b0} : {8'd0, cv_W});
                        if (cy == cv_OH - 8'd1) issuing <= 1'b0; else cy <= cy + 8'd1;
                    end else cf <= cf + 10'd1;
                end
                // stage 1: shift the new column into the 3x3 window
                if (f1) begin
                    win[0] <= win[1]; win[1] <= win[2]; win[2] <= cb0;
                    win[3] <= win[4]; win[4] <= win[5]; win[5] <= cb1;
                    win[6] <= win[7]; win[7] <= win[8]; win[8] <= cb2;
                end
                e2 <= e1; last2c <= last1c; p2 <= p1;
                // stage 2: 9-MAC array -> register
                sum_r <= conv_sum; e3 <= e2; last3c <= last2c; p3 <= p2;
                if (e3) perf_mac <= perf_mac + 32'd9;
                // stage 3: psum add (cv_total).  Non-final channels write the psum now;
                // final-channel results are registered (stage 4) and requantised next cycle.
                e4 <= e3 && cv_last_ic; last4p <= last3c; total_q <= cv_total;
                if (e3 && last3c && !cv_last_ic) begin
                    wptr <= wptr + 16'd9;
                    cv_ic <= cv_ic + 8'd1; plane_byte <= plane_byte + cv_HW; jstate <= J_CV_WLD;
                end
                if (e4 && last4p) begin        // requant of the last pixel happens this cycle
                    wptr <= wptr + 16'd9; cv_ic <= 8'd0; plane_byte <= cv_dw ? (plane_byte + cv_HW) : 16'd0;
                    if (cv_oc == cv_OC - 8'd1) jstate <= J_FINISH;
                    else begin cv_oc <= cv_oc + 8'd1; jstate <= J_CV_WLD; end
                end
            end
            // ------------------------------------------------------ GPOOL2
            J_POOL: begin
                ppv1 <= issuing; pk1 <= pkk; plast1 <= issuing && pl_last;
                pln0 <= pl_a0[1:0]; pln1 <= pl_a1[1:0];
                if (issuing) begin
                    if (!pkk) pkk <= 1'b1;
                    else begin
                        pkk <= 1'b0;
                        if (pox == cv_OW - 8'd1) begin
                            pox <= 8'd0;
                            prow <= prow + {7'd0, cv_W, 1'b0};
                            if (poy == cv_OH - 8'd1) begin
                                poy <= 8'd0; pc <= pc + 8'd1;
                                chbase <= chbase + cv_HW; prow <= chbase + cv_HW;
                                if (pc == cv_IC - 8'd1) issuing <= 1'b0;
                            end else poy <= poy + 8'd1;
                        end else pox <= pox + 8'd1;
                    end
                end
                if (ppv1 && !pk1) pm <= pcur;
                if (ppv1 && pk1 && plast1) jstate <= J_FINISH;
            end
            // ------------------------------------------- GPING: control block, prologue, tile loop
            J_PP_DMA: begin
                if (dma_err) begin err_code <= ERR_AXI; jstate <= J_ERROR; end
                else if (!dma_inflight && !dma_wpend) begin pp_k <= 5'd0; jstate <= J_PP_RF; end
            end
            J_PP_RF: begin                       // 16 words, 1 per cycle
                pp_k <= pp_k + 5'd1;
                case (pp_k)
                    5'd1:  pp_nt   <= rdata0[15:0];
                    5'd2:  pp_ein  <= rdata0;
                    5'd3:  pp_ist  <= rdata0;
                    5'd4:  pp_eout <= rdata0;
                    5'd5:  pp_ost  <= rdata0;
                    5'd6:  pp_iw   <= rdata0[15:0];
                    5'd7:  pp_ow   <= rdata0[15:0];
                    5'd8:  pp_ib0  <= rdata0[10:0];
                    5'd9:  pp_ib1  <= rdata0[10:0];
                    5'd10: pp_ob0  <= rdata0[10:0];
                    5'd11: pp_ob1  <= rdata0[10:0];
                    5'd12: pp_cmd  <= rdata0;
                    5'd13: pp_b    <= rdata0;
                    5'd14: pp_bias <= rdata0;
                    5'd15: pp_dim  <= rdata0;
                    5'd16: begin pp_quant <= rdata0; jstate <= J_PP_PRO; end
                    default: ;
                endcase
            end
            J_PP_PRO: begin                      // validate, start loading tile 0
                if (pp_bad) begin err_code <= ERR_PARAM; jstate <= J_ERROR; end
                else begin
                    d_dir <= 1'b0; d_ext <= pp_ein; d_sp <= pp_ib0; d_n <= pp_iw;
                    dma_irq <= 1'b0; dma_start <= 1'b1; dma_inflight <= 1'b1;
                    pp_lin <= pp_ein + pp_ist; pp_sout <= pp_eout; pp_t <= 16'd0;
                    jstate <= J_PP_WAIT0;
                end
            end
            J_PP_WAIT0: begin
                if (dma_err) begin err_code <= ERR_AXI; jstate <= J_ERROR; end
                else if (!dma_inflight && !dma_wpend) begin pp_active <= 1'b1; jstate <= J_PP_ISSUE; end
                else perf_pp <= perf_pp + 32'd1;
            end
            J_PP_ISSUE: begin                    // DMA is idle here: start load(t+1) and store(t-1), run tile t
                if (pp_t + 16'd1 < pp_nt) begin
                    d_dir <= 1'b0; d_ext <= pp_lin; d_sp <= pp_t[0] ? pp_ib0 : pp_ib1; d_n <= pp_iw;
                    dma_irq <= 1'b0; dma_start <= 1'b1; dma_inflight <= 1'b1; pp_lin <= pp_lin + pp_ist;
                    if (pp_t != 16'd0) begin
                        pd_dir <= 1'b1; pd_ext <= pp_sout; pd_sp <= pp_t[0] ? pp_ob0 : pp_ob1; pd_n <= pp_ow;
                        pd_irq <= 1'b0; pd_valid <= 1'b1; pp_sout <= pp_sout + pp_ost;
                    end
                end else if (pp_t != 16'd0) begin
                    d_dir <= 1'b1; d_ext <= pp_sout; d_sp <= pp_t[0] ? pp_ob0 : pp_ob1; d_n <= pp_ow;
                    dma_irq <= 1'b0; dma_start <= 1'b1; dma_inflight <= 1'b1; pp_sout <= pp_sout + pp_ost;
                end
                j_cmd <= pp_cmd & ~32'h00062000; j_b <= pp_b; j_bias <= pp_bias; j_dim <= pp_dim; j_quant <= pp_quant;
                j_a <= {21'd0, pp_t[0] ? pp_ib1 : pp_ib0}; j_c <= {21'd0, pp_t[0] ? pp_ob1 : pp_ob0};
                jstate <= J_DECODE;
            end
            J_PP_NEXT: begin                     // tile finished: wait for the un-hidden DMA time, swap buffers
                if (pp_derr || dma_err) begin pp_derr <= 1'b0; err_code <= ERR_AXI; jstate <= J_ERROR; end
                else if (!pp_dma_idle) perf_pp <= perf_pp + 32'd1;
                else if (pp_t + 16'd1 >= pp_nt) begin
                    d_dir <= 1'b1; d_ext <= pp_sout; d_sp <= pp_t[0] ? pp_ob1 : pp_ob0; d_n <= pp_ow;
                    dma_irq <= 1'b0; dma_start <= 1'b1; dma_inflight <= 1'b1; pp_sout <= pp_sout + pp_ost;
                    jstate <= J_PP_END;
                end else begin pp_t <= pp_t + 16'd1; jstate <= J_PP_ISSUE; end
            end
            J_PP_END: begin
                if (dma_err || pp_derr) begin pp_derr <= 1'b0; err_code <= ERR_AXI; jstate <= J_ERROR; end
                else if (!dma_inflight && !dma_wpend) begin
                    pp_active <= 1'b0; if (pp_irq) irq_stat[0] <= 1'b1; jstate <= J_FINISH;
                end else perf_pp <= perf_pp + 32'd1;
            end
            // ------------------------------------------------------ Stage 22: GPOOL
            J_GP_TBL: begin                      // window-bound tables (fixed: i*S .. i*S+K; adaptive: floor / ceil of i*H/OH)
                if (!tg_ph) begin
                    if (gp_ad) begin
                        if (tg_i != 9'd0) begin tgy0r <= tgy0r + {8'd0, gp_H}; tgx0r <= tgx0r + {8'd0, gp_W}; end
                        tgy1r <= tgy1r + {8'd0, gp_H}; tgx1r <= tgx1r + {8'd0, gp_W};
                    end
                    tg_ph <= 1'b1;
                end else if (gp_ad && (gp_y0a || gp_y1a || gp_x0a || gp_x1a)) begin
                    if (gp_y0a) begin tgy0r <= tgy0r - {8'd0, gp_OH}; tgy0q <= tgy0q + 9'd1; end
                    if (gp_y1a) begin tgy1r <= tgy1r - {8'd0, gp_OH}; tgy1q <= tgy1q + 9'd1; end
                    if (gp_x0a) begin tgx0r <= tgx0r - {8'd0, gp_OW}; tgx0q <= tgx0q + 9'd1; end
                    if (gp_x1a) begin tgx1r <= tgx1r - {8'd0, gp_OW}; tgx1q <= tgx1q + 9'd1; end
                end else begin
                    if (tg_i < {1'b0, gp_OH}) begin
                        gy0[tg_i[7:0]] <= gp_ad ? tgy0q[7:0] : tg_fix[7:0];
                        gy1[tg_i[7:0]] <= gp_ad ? tgy1q[7:0] : (tg_fix[7:0] + gp_K);
                    end
                    if (tg_i < {1'b0, gp_OW}) begin
                        gx0[tg_i[7:0]] <= gp_ad ? tgx0q[7:0] : tg_fix[7:0];
                        gx1[tg_i[7:0]] <= gp_ad ? tgx1q[7:0] : (tg_fix[7:0] + gp_K);
                    end
                    tg_fix <= tg_fix + {8'd0, gp_S}; tg_ph <= 1'b0;
                    if (tg_i + 9'd1 >= tg_max) jstate <= gp_fix ? J_GP_RC0 : J_GP_INIT; else tg_i <= tg_i + 9'd1;
                end
            end
            J_GP_INIT: begin                     // load the window of output (gp_c, gp_oy, gp_ox)
                gp_wy <= gy0[gp_oy]; gp_wx <= gx0[gp_ox]; gp_x0 <= gx0[gp_ox]; gp_y1 <= gy1[gp_oy]; gp_x1 <= gx1[gp_ox];
                gp_cnt <= (gy1[gp_oy] - gy0[gp_oy]) * (gx1[gp_ox] - gx0[gp_ox]);
                gp_pm <= -8'sd128; gp_sum <= 32'sd0; gp_iss <= 1'b1; v1 <= 1'b0; jstate <= J_GP_RUN;
            end
            J_GP_RUN: begin                      // 1 pixel per cycle
                if (gp_iss) begin
                    v1 <= 1'b1; gp_ln <= gp_pa[1:0];
                    last1 <= (gp_wy == gp_y1 - 8'd1) && (gp_wx == gp_x1 - 8'd1);
                    if (gp_wx == gp_x1 - 8'd1) begin gp_wx <= gp_x0; gp_wy <= gp_wy + 8'd1; end
                    else gp_wx <= gp_wx + 8'd1;
                    if ((gp_wy == gp_y1 - 8'd1) && (gp_wx == gp_x1 - 8'd1)) gp_iss <= 1'b0;
                end else v1 <= 1'b0;
                if (v1) begin
                    if (!gp_avg) begin if (gp_px > gp_pm) gp_pm <= gp_px; end
                    else gp_sum <= gp_sum + gp_px;
                    perf_mac <= perf_mac + 32'd1;
                    if (last1) begin v1 <= 1'b0; jstate <= J_GP_EM; end
                end
            end
            J_GP_RC0: begin                      // M = ceil(2^32 / (K*K)) = floor((2^32 + K*K - 1) / (K*K))
                dv48_num <= 48'h1_0000_0000 + {32'd0, gp_k2} - 48'd1; dv48_den <= {32'd0, gp_k2}; dv48_start <= 1'b1; jstate <= J_GP_RC1;
            end
            J_GP_RC1: if (dv48_done) begin gp_rcp <= dv48_quo[32:0]; jstate <= J_GP_INIT; end
            J_GP_EM: begin
                if (!(gp_avg && gp_ad)) begin
                    if (gp_lastout) jstate <= J_FINISH;
                    else begin
                        if (gp_ox == gp_OW - 8'd1) begin
                            gp_ox <= 8'd0;
                            if (gp_oy == gp_OH - 8'd1) begin gp_oy <= 8'd0; gp_c <= gp_c + 8'd1; gp_cb <= gp_cb + gp_hw; end
                            else gp_oy <= gp_oy + 8'd1;
                        end else gp_ox <= gp_ox + 8'd1;
                        jstate <= J_GP_INIT;
                    end
                end else begin                   // average: |sum| + count/2 over count, sign restored
                    gp_neg <= (gp_sum < 0);
                    dv24_num <= ((gp_sum < 0) ? -gp_sum[23:0] : gp_sum[23:0]) + {9'd0, gp_cnt[15:1]};
                    dv24_den <= {8'd0, gp_cnt}; dv24_start <= 1'b1; jstate <= J_GP_DW;
                end
            end
            J_GP_DW: if (dv24_done) begin
                if (gp_lastout) jstate <= J_FINISH;
                else begin
                    if (gp_ox == gp_OW - 8'd1) begin
                        gp_ox <= 8'd0;
                        if (gp_oy == gp_OH - 8'd1) begin gp_oy <= 8'd0; gp_c <= gp_c + 8'd1; gp_cb <= gp_cb + gp_hw; end
                        else gp_oy <= gp_oy + 8'd1;
                    end else gp_ox <= gp_ox + 8'd1;
                    jstate <= J_GP_INIT;
                end
            end
            // ------------------------------------------------------ Stage 22: GNORM (per-channel affine + activation)
            J_BN_RUN: begin
                if (cnt_issue < bn_hw) begin
                    v1 <= 1'b1; bn_ln <= bn_g[1:0]; last1 <= (cnt_issue == bn_hw - 16'd1);
                    cnt_issue <= cnt_issue + 16'd1; bn_g <= bn_g + 16'd1;
                    if (cnt_issue == bn_hw - 16'd1) jstate <= J_BN_FL;
                end else v1 <= 1'b0;
                if (v1) perf_mac <= perf_mac + 32'd1;
            end
            J_BN_FL: begin                       // last element of the channel is requantised this cycle
                v1 <= 1'b0; perf_mac <= perf_mac + 32'd1;
                if (bn_c == bn_C - 16'd1) jstate <= J_FINISH;
                else begin bn_c <= bn_c + 16'd1; cnt_issue <= 16'd0; jstate <= J_BN_RUN; end
            end
            // ------------------------------------------------------ Stage 22: GLNORM
            J_LN_ST: begin                       // pass 1: sum and sum of squares, one word (4 elements) per cycle
                if (ln_w < ln_nw) begin
                    v1 <= 1'b1; last1 <= (ln_w == ln_nw - 16'd1); ln_w <= ln_w + 16'd1;
                end else v1 <= 1'b0;
                if (v1) begin
                    ln_sum <= ln_sum + ln_sum4; ln_sq <= ln_sq + ln_sq4; perf_mac <= perf_mac + 32'd4;
                    if (last1) begin v1 <= 1'b0; ln_k <= 3'd0; jstate <= J_LN_D; end
                end
            end
            J_LN_D: case (ln_k)                  // mean, variance, sqrt, reciprocal
                3'd0: begin dv48_num <= ln_numA; dv48_den <= ln_N48; dv48_start <= 1'b1; ln_k <= 3'd1; end
                3'd1: if (dv48_done) begin
                    ln_mean <= dv48_quo[15:0] - 16'd2048;
                    dv48_num <= ln_numV; dv48_den <= ln_N2; dv48_start <= 1'b1; ln_k <= 3'd2;
                end
                3'd2: if (dv48_done) begin
                    sq_x <= dv48_quo[31:0] + {8'd0, j_b[15:0], 8'd0}; sq_start <= 1'b1; ln_k <= 3'd3;
                end
                3'd3: if (sq_done) begin
                    ln_s4 <= (sq_root < 16'd16) ? 16'd16 : sq_root;
                    dv48_num <= 48'd1048576; dv48_den <= {32'd0, (sq_root < 16'd16) ? 16'd16 : sq_root}; dv48_start <= 1'b1; ln_k <= 3'd4;
                end
                3'd4: if (dv48_done) begin
                    ln_r <= dv48_quo[16:0]; ln_k <= 3'd0; cnt_issue <= 16'd0; v1 <= 1'b0; jstate <= J_LN_P2;
                end
                default: ln_k <= 3'd0;
            endcase
            J_LN_P2: begin                       // pass 2: normalise + affine + requantise, 1 element per cycle
                if (cnt_issue < ln_N) begin
                    v1 <= 1'b1; ln_ln <= cnt_issue[1:0]; last1 <= (cnt_issue == ln_N - 16'd1);
                    cnt_issue <= cnt_issue + 16'd1;
                    if (cnt_issue == ln_N - 16'd1) jstate <= J_LN_FL;
                end else v1 <= 1'b0;
                if (v1) perf_mac <= perf_mac + 32'd1;
            end
            J_LN_FL: begin
                v1 <= 1'b0; perf_mac <= perf_mac + 32'd1;
                if (ln_row == ln_R - 16'd1) jstate <= J_FINISH;
                else begin
                    ln_row <= ln_row + 16'd1; ln_rb <= ln_rb + ln_nw; ln_w <= 16'd0; ln_sum <= 32'sd0; ln_sq <= 32'd0;
                    cnt_issue <= 16'd0; jstate <= J_LN_ST;
                end
            end
            // ------------------------------------------------------ Stage 23: GSOFTMAX
            J_SM_MX, J_SM_SUM, J_SM_OUT: begin   // three streaming passes per row: max, sum of exp, normalise
                if (sm_iss) begin
                    sm_v1 <= 1'b1; sm_ln <= sm_gi[1:0]; sm_l1 <= (cnt_issue == sm_N - 16'd1); cnt_issue <= cnt_issue + 16'd1;
                    if (cnt_issue == sm_N - 16'd1) sm_iss <= 1'b0;
                end else sm_v1 <= 1'b0;
                sm_v2 <= sm_v1; sm_l2 <= sm_l1; sm_e <= sm_ec;
                if (jstate == J_SM_MX) begin
                    if (sm_v1 && (sm_x > sm_mx)) sm_mx <= sm_x;
                    if (sm_v1 && sm_l1) begin
                        jstate <= J_SM_SUM; sm_iss <= 1'b1; cnt_issue <= 16'd0; sm_v1 <= 1'b0; sm_v2 <= 1'b0; sm_sum <= 32'd0;
                    end
                end else if (jstate == J_SM_SUM) begin
                    if (sm_v2) begin
                        sm_sum <= sm_sum + {15'd0, sm_e}; perf_mac <= perf_mac + 32'd1;
                        if (sm_l2) begin
                            dv48_num <= 48'd1 << 46; dv48_den <= {16'd0, sm_sum + {15'd0, sm_e}}; dv48_start <= 1'b1; jstate <= J_SM_DV;
                        end
                    end
                end else if (sm_v2) begin
                    perf_mac <= perf_mac + 32'd1;
                    if (sm_l2) begin
                        if (sm_row == sm_R - 16'd1) jstate <= J_FINISH;
                        else begin
                            sm_row <= sm_row + 16'd1; sm_rb <= sm_rb + sm_N; sm_mx <= SM_NEG;
                            jstate <= J_SM_MX; sm_iss <= 1'b1; cnt_issue <= 16'd0; sm_v1 <= 1'b0; sm_v2 <= 1'b0;
                        end
                    end
                end
            end
            J_SM_DV: if (dv48_done) begin
                sm_rcp <= dv48_quo[31:0]; sm_iss <= 1'b1; cnt_issue <= 16'd0; sm_v1 <= 1'b0; sm_v2 <= 1'b0; jstate <= J_SM_OUT;
            end
            // ------------------------------------------------------ Stage 24: GZMAP
            J_ZM_RUN: begin
                if (cnt_issue < zm_tot[15:0]) begin
                    v1 <= 1'b1; last1 <= (cnt_issue == zm_tot[15:0] - 16'd1); cnt_issue <= cnt_issue + 16'd1;
                end else v1 <= 1'b0;
                if (v1) begin
                    zm_acc <= zm_emit ? 32'd0 : zm_accn;
                    if (zm_w == zm_kw - 16'd1) begin zm_w <= 16'd0; zm_row <= zm_row + 16'd1; end else zm_w <= zm_w + 16'd1;
                    if (last1) begin v1 <= 1'b0; jstate <= J_FINISH; end
                end
            end
            // ------------------------------------------------------ Stage 22: GTRANS
            J_TR_RUN: begin
                if (tr_iss) begin
                    v1 <= 1'b1; tr_ln <= tr_p[1:0];
                    last1 <= (tr_i == tr_C - 16'd1) && (tr_j == tr_R - 16'd1);
                    if (tr_j == tr_R - 16'd1) begin
                        tr_j <= 16'd0; tr_i <= tr_i + 16'd1; tr_p <= tr_i + 16'd1;
                        if (tr_i == tr_C - 16'd1) tr_iss <= 1'b0;
                    end else begin tr_j <= tr_j + 16'd1; tr_p <= tr_p + tr_C; end
                end else v1 <= 1'b0;
                if (v1 && last1) begin v1 <= 1'b0; jstate <= J_FINISH; end
            end
            // ------------------------------------------------------ FINISH
            J_FINISH: begin
                jobs_done <= jobs_done + 16'd1;
                if (j_irq && !(j_async && (j_op == OP_DMA_LD || j_op == OP_DMA_ST))) irq_stat[0] <= 1'b1;
                if (pp_active) jstate <= J_PP_NEXT;
                else if (run_active && (run_idx != run_cnt - 6'd1)) begin
                    run_idx <= run_idx + 6'd1; rf_k <= 4'd0; jstate <= J_RF;   // next descriptor of the list
                end else begin
                    if (run_active) begin run_active <= 1'b0; if (run_irq) irq_stat[0] <= 1'b1; end
                    if (f_empty) irq_stat[1] <= 1'b1;
                    jstate <= J_IDLE;
                end
            end
            J_ERROR: begin
                irq_stat[2] <= 1'b1; last_err <= err_code; run_active <= 1'b0; pp_active <= 1'b0; jstate <= J_IDLE;
            end
            default: jstate <= J_IDLE;
            endcase
        end
    end

    assign irq = |(irq_stat & irq_en);

    // ------------------------------------------------------------ host reads
    reg rd_v, rd_sp, rd_busy; reg [31:0] rd_reg;
    reg [31:0] reg_mux;
    always @(*) begin
        case (host_rd_addr[11:0])
            12'h004: reg_mux = {jobs_done, 5'd0, last_err, 1'b0, f_cnt, dma_any, f_empty, f_full,
                                (job_active | !f_empty | dma_any)};
            12'h008: reg_mux = {29'd0, irq_en};
            12'h00C: reg_mux = {29'd0, irq_stat};
            12'h010: reg_mux = d_cmd;  12'h014: reg_mux = d_a;   12'h018: reg_mux = d_b;
            12'h01C: reg_mux = d_c;    12'h020: reg_mux = d_bias; 12'h024: reg_mux = d_dim;
            12'h028: reg_mux = d_quant;
            12'h038: reg_mux = d_aux;
            12'h030: reg_mux = perf_cyc;
            12'h034: reg_mux = perf_mac;
            12'h03C: reg_mux = perf_dma;
            12'h040: reg_mux = perf_ovl;
            12'h000: reg_mux = {30'd0, sched_en, 1'b0};
            12'h050: reg_mux = perf_bconf;
            12'h054: reg_mux = perf_haz;
            12'h058: reg_mux = perf_ooo;
            12'h05C: reg_mux = perf_pp;
            12'h064: reg_mux = perf_skip;
            12'h068: reg_mux = perf_steps;
            12'h044: reg_mux = {16'd25, CAP_MACS, CAP_NCOL};
            12'h060: reg_mux = 32'h0000_003F;   // FEATURES: [5] sparse  [4] softmax   [0] GACT/leaky/clamp  [1] INT4+zp+rounding  [2] depthwise conv  [3] pool/norm/transpose
            12'h04C: reg_mux = {CAP_TMACS, CAP_NB, CAP_MR};
            12'h048: reg_mux = {16'd0, CAP_LANES, CAP_NV};
            default: reg_mux = 32'd0;
        endcase
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin rd_v<=0; rd_sp<=0; rd_busy<=0; rd_reg<=0; end
        else begin
            rd_v    <= host_rd_req;
            rd_sp   <= host_rd_req && (host_rd_addr[15:13] == 3'b001);
            rd_busy <= host_rd_req && (host_rd_addr[15:13] == 3'b001) && (job_active || dma_any);
            rd_reg  <= (host_rd_addr[15:12] == 4'h1) ? reg_mux : 32'd0;
        end
    end
    assign host_rd_valid = rd_v;
    assign host_rd_data  = rd_sp ? (rd_busy ? 32'hDEADBEEF : rdata0) : rd_reg;
endmodule

// ============================================================================
//  SoC-level wrapper: Stage 6 graphics + AI engine behind one host bus
// ============================================================================
module phoenixgpu_ai_top #(parameter AI_NCOL = 4, parameter AI_NV = 4, parameter AI_MR = 4, parameter AI_NB = 8) (
    input  wire clk_25mhz, input wire rst_n,
    // host write port (unchanged protocol) + new read port
    input  wire host_valid, output wire host_ready,
    input  wire [15:0] host_addr, input wire [31:0] host_data,
    input  wire host_rd_req, input wire [15:0] host_rd_addr,
    output wire host_rd_valid, output wire [31:0] host_rd_data,
    output wire irq_ai,
    // graphics side (identical to gpu_vga_display_final)
    output wire gpu_busy, output wire gpu_done,
    output wire vga_hsync, output wire vga_vsync,
    output wire [7:0] vga_red, vga_green, vga_blue,
    output wire [9:0] vga_pixel_x, vga_pixel_y, output wire vga_active,
    output wire [31:0] stat_tri_drawn, stat_tri_culled, stat_tri_clipped, stat_tri_lit,
    output wire [31:0] stat_pix_written, stat_pix_zfail, stat_tri_raster,
    output wire [31:0] stat_tri_nearclip,
    output wire signed [7:0] dbg_normal_x, dbg_normal_y, dbg_normal_z, output wire [7:0] dbg_intensity,
    // AXI4 master (AI DMA)
    output wire [31:0] m_axi_awaddr, output wire [7:0] m_axi_awlen,
    output wire [2:0]  m_axi_awsize, output wire [1:0] m_axi_awburst,
    output wire m_axi_awvalid, input wire m_axi_awready,
    output wire [31:0] m_axi_wdata, output wire [3:0] m_axi_wstrb,
    output wire m_axi_wlast, output wire m_axi_wvalid, input wire m_axi_wready,
    input  wire [1:0] m_axi_bresp, input wire m_axi_bvalid, output wire m_axi_bready,
    output wire [31:0] m_axi_araddr, output wire [7:0] m_axi_arlen,
    output wire [2:0]  m_axi_arsize, output wire [1:0] m_axi_arburst,
    output wire m_axi_arvalid, input wire m_axi_arready,
    input  wire [31:0] m_axi_rdata, input wire [1:0] m_axi_rresp,
    input  wire m_axi_rlast, input wire m_axi_rvalid, output wire m_axi_rready
);
    wire ai_sel = (host_addr[15:12] == 4'h1) || (host_addr[15:13] == 3'b001);
    wire gpu_ready, ai_ready;
    assign host_ready = ai_sel ? ai_ready : gpu_ready;

    gpu_vga_display_final u_gfx (.clk_25mhz(clk_25mhz), .rst_n(rst_n),
        .host_valid(host_valid && !ai_sel), .host_ready(gpu_ready),
        .host_addr(host_addr), .host_data(host_data),
        .gpu_busy(gpu_busy), .gpu_done(gpu_done),
        .vga_hsync(vga_hsync), .vga_vsync(vga_vsync),
        .vga_red(vga_red), .vga_green(vga_green), .vga_blue(vga_blue),
        .vga_pixel_x(vga_pixel_x), .vga_pixel_y(vga_pixel_y), .vga_active(vga_active),
        .stat_tri_drawn(stat_tri_drawn), .stat_tri_culled(stat_tri_culled),
        .stat_tri_clipped(stat_tri_clipped), .stat_tri_lit(stat_tri_lit),
        .stat_pix_written(stat_pix_written), .stat_pix_zfail(stat_pix_zfail),
        .stat_tri_raster(stat_tri_raster), .stat_tri_nearclip(stat_tri_nearclip),
        .dbg_normal_x(dbg_normal_x), .dbg_normal_y(dbg_normal_y),
        .dbg_normal_z(dbg_normal_z), .dbg_intensity(dbg_intensity));

    phoenix_ai_engine #(.NCOL(AI_NCOL), .NV(AI_NV), .MR(AI_MR), .NB(AI_NB)) u_ai (.clk(clk_25mhz), .rst_n(rst_n),
        .host_valid(host_valid && ai_sel), .host_ready(ai_ready),
        .host_addr(host_addr), .host_data(host_data),
        .host_rd_req(host_rd_req), .host_rd_addr(host_rd_addr),
        .host_rd_valid(host_rd_valid), .host_rd_data(host_rd_data), .irq(irq_ai),
        .m_axi_awaddr(m_axi_awaddr), .m_axi_awlen(m_axi_awlen), .m_axi_awsize(m_axi_awsize),
        .m_axi_awburst(m_axi_awburst), .m_axi_awvalid(m_axi_awvalid), .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata), .m_axi_wstrb(m_axi_wstrb), .m_axi_wlast(m_axi_wlast),
        .m_axi_wvalid(m_axi_wvalid), .m_axi_wready(m_axi_wready),
        .m_axi_bresp(m_axi_bresp), .m_axi_bvalid(m_axi_bvalid), .m_axi_bready(m_axi_bready),
        .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen), .m_axi_arsize(m_axi_arsize),
        .m_axi_arburst(m_axi_arburst), .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata), .m_axi_rresp(m_axi_rresp), .m_axi_rlast(m_axi_rlast),
        .m_axi_rvalid(m_axi_rvalid), .m_axi_rready(m_axi_rready));
endmodule
