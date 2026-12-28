from price40 import *
P = P40("R18-w100"); N = int(sys.argv[1])
for k in (dict(carry_buffer_bytes=40960, pipelined_multiplexing=False), dict(carry_buffer_bytes=40960, pipelined_multiplexing=False, position_multiplexing=False), dict(carry_buffer_bytes=40960, pipelined_multiplexing=False, position_multiplexing=False, max_schedule_passes=1000000)):
    q = P.price(k, [("study", "one")], cores=N, ks=[64], budget=900.0); v = q["k"].get("study|one|64", {}); print(N, k, q.get("refusal") or q.get("error") or v.get("refusal") or v.get("refused"), v.get("passes"), v.get("written"), v.get("write_B"), v.get("t_us"), v.get("e_uJ"), q.get("peak_B"), q.get("wall"), flush=True)
