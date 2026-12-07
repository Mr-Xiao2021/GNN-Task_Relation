"""Accounting and CUDA-runtime/NVTX correlation checks; no GPU required."""
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("lab_analysis", Path(__file__).with_name("analyze.py"))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class AccountingTest(unittest.TestCase):
    def test_full_batch_reference(self):
        work = analysis.operator_work(100, 500)
        self.assertEqual(work["qkv"][0], 176_947_200_000)
        self.assertEqual(work["qk"][0] + work["av"][0] + work["o"][0], 135_782_400_000)
        self.assertEqual(work["ffn1"][0] + work["ffn2"][0], 471_859_200_000)
        self.assertEqual(work["qk"][1], 1_507_200_000)
        self.assertEqual(work["qkv"][1], 928_677_888)
        self.assertEqual(analysis.roofline_side(2 * 190.54, 378), "ridge/balanced")
        self.assertEqual(analysis.roofline_side(2 * 25.48, 378), "memory")
        self.assertEqual(analysis.roofline_side(2 * 303.47, 378), "compute")
        self.assertEqual(analysis.compute_path("cutlass_80_tensorop_s1688gemm_64x64_16x6_nn_align4"), "tf32")

    def test_runtime_nvtx_correlations(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = Path(temporary)
            (result / "roofline").mkdir()
            connection = sqlite3.connect(result / "roofline/operator_trace.sqlite")
            connection.executescript("""
                CREATE TABLE StringIds(id INTEGER, value TEXT);
                CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, text TEXT, textId INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER, correlationId INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER, end INTEGER, correlationId INTEGER, demangledName INTEGER);
                INSERT INTO StringIds VALUES(1,'ampere_tf32_gemm');
                INSERT INTO NVTX_EVENTS VALUES(100,200,'qkv_B100_L500',NULL);
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(110,1),(150,2),(210,3);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1000,1100,1,1),(1200,1400,2,1),(1500,2000,3,1);
            """)
            connection.commit()
            connection.close()
            rows = analysis.trace_operators(result)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["op"], "qkv")
            self.assertEqual(rows[0]["seconds"], 300 / 1e9)
            self.assertEqual(analysis.compute_path(rows[0]["kernel_names"]), "tf32")

    def test_ncu_units_and_kernel_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ncu.csv"
            path.write_text('==PROF== Connected\n"ID","Kernel Name","gpu__time_duration.sum","dram__bytes_read.sum"\n'
                            '"","","nsecond","byte"\n"0","qkv_B100_L500","1,000","4,096"\n')
            rows = analysis.read_ncu(path)
            self.assertEqual(rows[0]["gpu__time_duration.sum"], 1000)
            self.assertEqual(rows[0]["dram__bytes_read.sum"], 4096)


if __name__ == "__main__":
    unittest.main()
