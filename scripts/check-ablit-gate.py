import importlib.util

spec = importlib.util.spec_from_file_location("guard", "/home/jaita/sparkrun-recipes/scripts/arena-submit-guarded.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
from sparkrun.benchmarking.run_state import BenchmarkRunState
from sparkrun.core.config import SparkrunConfig

bid = "bench_93147be9f42a"
rs = BenchmarkRunState.load(bid, str(SparkrunConfig().cache_dir))
csv_text = open("/home/jaita/lane-logs/bench-1214-ablit/results.csv").read()
try:
    g.check_results(rs, csv_text)
    print("ESTATE UPLOAD GATE PASSED: exact tg128 grid, all 28 tasks complete")
except Exception as e:
    print("GATE REFUSED:", e)
