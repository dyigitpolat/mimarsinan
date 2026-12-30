""
import json, sys, tempfile, os
import numpy as np
from cim_compiler.simulator.simulator import Simulator
from cim_compiler.simulator.inst import CIMFlowParser
from cim_compiler.poly.config import _convert_simulator_config_to_compiler_format as convert
LI, SPECIAL_LI, ADD, QUANTIZE, CORE = 0b101100, 0b101101, 0b010100, 0b011000, "16"
cfg = os.path.join(tempfile.mkdtemp(), "chip.json"); json.dump(convert(json.load(open(sys.argv[2]))), open(cfg, "w")); code = json.load(open(sys.argv[1]))[CORE]
def machine(): s = Simulator.from_config(cfg); m = s.memory_space; return s, m, *(m.get_base_of(k) for k in ("input_memory", "output_memory", "quant_memory"))
at = max(k for k, i in enumerate(code) if i["opcode"] == ADD and i["funct"] == 0); addition = code[at - 7:at + 1]; n = next(i["imm"] for i in addition if i["opcode"] == LI and i["rd"] == addition[-1]["re"])
s, m, I, OUT, Q = machine(); a, b = (np.resize(np.array(v, np.int8), n) for v in ([-5, 3, 100, -128, 0, 7], [-7, 1, 100, 5, 0, -9])); m.write(a, I, n); m.write(b, I + n, n); s.run_code(CIMFlowParser().parse(addition), record_flat=False); r = m.read_as(OUT, n, np.int8)
out = {"emitted_addition": {"instruction": addition[-1], "elements": n, "a": a[:6].tolist(), "b": b[:6].tolist(), "result": r[:6].tolist(), "with_a_relu_it_would_be": np.maximum(a.astype(int) + b, 0)[:6].tolist()}}
q = next(i for i in code if i["opcode"] == QUANTIZE); s, m, I, OUT, Q = machine(); x = np.array([-900, -1, 0, 40, 200, 5000], np.int32); m.write(x, I, 24)
m.write(np.concatenate([np.array([0], np.int32).view(np.uint8), np.array([1.0], np.float32).view(np.uint8)]), Q, 8); m.write(np.array([-128], np.int32), Q + 8, 4)
regs = [{"opcode": LI, "rd": k, "imm": int(v)} for k, v in ((q["rs"], I), (q["rt"], Q), (q["rd"], OUT), (q["re"], 6))] + [{"opcode": SPECIAL_LI, "rd": k, "imm": int(v)} for k, v in ((16, 32), (17, 64), (18, 8), (20, 8), (21, Q + 8))]
s.run_code(CIMFlowParser().parse(regs + [q]), record_flat=False); y = m.read_as(OUT, 6, np.int8).astype(int)
out["emitted_quantization"] = {"instruction": q, "input": x.tolist(), "zero_point": -128, "stored": y.tolist(), "value_above_the_zero_point": (y + 128).tolist(), "relu_with_an_upper_limit_of_255": np.clip(x, 0, 255).tolist()}
json.dump(out, open(sys.argv[3], "w"), indent=1); print(json.dumps(out))
