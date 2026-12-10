"""Chapter 2 calculators and parsers against the numbers in the manuscript."""
import check_topo
from memory_budget import budget
from roofline import wall_clock_ms
from gpu_specs import GPUS

HEALTHY = """\
\tGPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\tCPU Affinity
GPU0\t X \tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\t0-31
GPU1\tNV18\t X \tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\t0-31
GPU2\tNV18\tNV18\t X \tNV18\tNV18\tNV18\tNV18\tNV18\t0-31
GPU3\tNV18\tNV18\tNV18\t X \tNV18\tNV18\tNV18\tNV18\t0-31
GPU4\tNV18\tNV18\tNV18\tNV18\t X \tNV18\tNV18\tNV18\t32-63
GPU5\tNV18\tNV18\tNV18\tNV18\tNV18\t X \tNV18\tNV18\t32-63
GPU6\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\t X \tNV18\t32-63
GPU7\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\t X \t32-63

Legend: X = self; NV# = NVLink connections; PHB = PCIe Host Bridge; SYS = system path
"""

BROKEN = HEALTHY.replace("GPU0\t X \tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18",
                         "GPU0\t X \tNV18\tNV18\tNV18\tNV18\tNV18\tPHB\tSYS")


def test_topo_healthy_mesh():
    pairs = check_topo.parse_matrix(HEALTHY)
    assert len(pairs) == 8 * 7
    assert check_topo.check(pairs, "NV18") == []


def test_topo_catastrophic_signature():
    problems = check_topo.check(check_topo.parse_matrix(BROKEN), "NV18")
    assert any("GPU0->GPU6: PHB" in p for p in problems)
    assert any("GPU0->GPU7: SYS" in p for p in problems)


def test_topo_partial_mesh_signature():
    partial = HEALTHY.replace("GPU3\tNV18\tNV18\tNV18\t X ", "GPU3\tNV12\tNV18\tNV18\t X ")
    problems = check_topo.check(check_topo.parse_matrix(partial), "NV18")
    assert problems == ["GPU3->GPU0: NV12, expected NV18 (partial-fabric signature, dead lanes)"]


def test_memory_budget_matches_chapter():
    # Section 2.2.1: 7B is 14 GB of weights and more than 112 GB of training state.
    b = budget(7e9)
    assert round(b["weights"]) == 14 and round(b["total"]) == 112 and b["bytes_per_param"] == 16
    # Chapter 4, 4.6.2: 70B is roughly 1.1 TB; 840 GB of that is master copy plus Adam state.
    b = budget(70e9)
    assert round(b["total"]) == 1120 and round(b["master_fp32"] + b["optimizer"]) == 840
    # 30B fits on 8 x 80 GB with FP32 Adam and no tricks.
    assert budget(30e9)["total"] / 8 < 80 * 0.9


def test_roofline_regimes():
    h100 = GPUS["h100"]
    # Decode-style weight read: memory-bound at both precisions, same wall-clock.
    mem_bf16, _, bound = wall_clock_ms(14e9, 2 * 7e9, h100.hbm_tb_s, h100.bf16_dense_tflops)
    mem_fp8, _, bound8 = wall_clock_ms(14e9, 2 * 7e9, h100.hbm_tb_s, h100.fp8_dense_tflops)
    assert bound == bound8 == "memory" and mem_bf16 == mem_fp8
    # Large matmul: compute-bound, FP8 halves it.
    _, c16, b16 = wall_clock_ms(3 * 8192 ** 2 * 2, 2 * 8192 ** 3, h100.hbm_tb_s, h100.bf16_dense_tflops)
    _, c8, b8 = wall_clock_ms(3 * 8192 ** 2 * 2, 2 * 8192 ** 3, h100.hbm_tb_s, h100.fp8_dense_tflops)
    assert b16 == b8 == "compute" and abs(c16 / c8 - 2) < 1e-9


def test_a100_has_no_fp8():
    assert GPUS["a100"].fp8_dense_tflops == 0
