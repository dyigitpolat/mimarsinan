""
import sys, importlib.util
_s = importlib.util.spec_from_file_location("bmodel", "records/refinement/barrier_time/scripts/model.py"); M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M)
SH = "records/refinement/barrier_elimination"; B0, W0, TS, ES = M.B0, M.W0, M.TS, M.ES
import os; KB = os.environ.get("BUF_KB", "40"); PD = f"{SH}/out/b{KB}"; SFX = "" if KB == "40" else f"_{KB}KB"
def load(folder=PD + "/price"): return M.load(folder)
