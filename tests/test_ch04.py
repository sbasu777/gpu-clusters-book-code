import check_busbw
import check_nvlink_status
import parse_nccl_log
from mfu import mfu, PEAK_BF16_TFLOPS

LISTING_4_5 = """\
# nThread 1 nGpus 8 minBytes 1048576 maxBytes 4294967296
#       size   count   type  redop    time  algbw  busbw  #wrong
#        (B) (elements)              (us)  (GB/s) (GB/s)
     1048576    262144  float    sum   44.32  23.66  41.41      0
   536870912 134217728  float    sum 2354.67 228.00 399.00      0
  1073741824 268435456  float    sum 3929.18 273.27 478.22      0
  4294967296 1073741824 float    sum 15550.21 276.20 483.35     0
"""


def test_busbw_parse_and_grade():
    rows = check_busbw.parse(LISTING_4_5)
    assert len(rows) == 4
    one_gb = next(r for r in rows if r[0] == 1 << 30)
    assert one_gb[2] == 478.22
    assert check_busbw.grade(478.22, "h100")[0] == "HEALTHY"
    assert check_busbw.grade(178.0, "h100")[0] == "DEGRADED"   # the chapter's 535-driver number
    assert check_busbw.grade(380.0, "h100")[0] == "MARGINAL"   # NCCL 2.18 on the same hardware


def test_busbw_ring_factor():
    # busbw = algbw x 2(N-1)/N for N = 8 (Figure 4.3).
    rows = check_busbw.parse(LISTING_4_5)
    for size, algbw, busbw, _ in rows:
        assert abs(busbw / algbw - 2 * 7 / 8) < 0.01


NCCL_LOG = """\
node1:1234:1234 [0] NCCL INFO Bootstrap : Using eth0:10.0.0.5<0>
node1:1234:1234 [0] NCCL INFO NCCL version 2.21.5+cuda12.4
node1:1234:1234 [0] NCCL INFO Channel 00/16 :    0   1   2   3   4   5   6   7
node1:1234:1234 [0] NCCL INFO Channel 01/16 :    0   1   2   3   4   5   6   7
node1:1234:1234 [0] NCCL INFO Channel 15/16 :    0   1   2   3   4   5   6   7
node1:1234:1234 [0] NCCL INFO Setting affinity for GPU 0 to ffffffff
node1:1234:1234 [0] NCCL INFO Connected all rings
node1:1234:1234 [0] NCCL INFO Connected all trees
"""


def test_nccl_log_healthy():
    info = parse_nccl_log.parse(NCCL_LOG)
    assert info["version"] == "2.21.5+cuda12.4"
    assert info["total_channels"] == 16 and len(set(info["channels"].values())) == 1
    assert info["rings"] and info["trees"] and not info["errors"]


def test_nccl_log_failure_detected():
    info = parse_nccl_log.parse(NCCL_LOG + "node1:1234:1234 [0] NCCL INFO Channel build aborted\n")
    assert info["errors"]


NVLINK = """\
GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-abc)
\t Link 0: 26.562 GB/s
\t Link 1: 26.562 GB/s
GPU 1: NVIDIA H100 80GB HBM3 (UUID: GPU-def)
\t Link 0: 26.562 GB/s
"""


def test_nvlink_status_parse():
    gpus = check_nvlink_status.parse(NVLINK)
    assert len(gpus["GPU0"]) == 2 and len(gpus["GPU1"]) == 1


def test_mfu_anchor_run():
    # Sidebar: Llama 3 8B LoRA at ~4,500 tok/s/GPU on H100.
    # Under the 6N-FLOPs-per-token convention that is 22 percent of 990 TFLOPs,
    # not the 40 to 50 percent the sidebar states. Flagged for the manuscript.
    m = mfu(4500, 8e9, PEAK_BF16_TFLOPS["h100"])
    assert round(100 * m) == 22
    # 40 to 50 percent at 6N would need roughly 8,000 to 10,000 tok/s/GPU.
    assert 0.40 < mfu(9000, 8e9, PEAK_BF16_TFLOPS["h100"]) < 0.50
