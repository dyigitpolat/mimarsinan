""
import json, collections
W = "records/revision/published_compilers"; R = json.load(open(W + "/results.json")); T, N, NET, K = R["counts"], R["nodes"], R["networks"], R["controls"]
def st(s, c): v = T[s].get(c); return f"{v['accepted']} / {v['compiled']} / {v['computes']}" if v else "not run"
def nd(c, k): return N[c]["with_instructions_of_nodes"].get(k, "0 of 0")
def tot(c, ks): a = [nd(c, k).split(" of ") for k in ks]; return sum(int(x[0]) for x in a), sum(int(x[1]) for x in a)
el = [NET[m]["full"]["pimcomp_element"] for m in NET if NET[m]["full"].get("pimcomp_element", {}).get("stage3")] + [NET[m]["32"]["pimcomp_element"] for m in NET if "32" in NET[m] and NET[m]["32"]["pimcomp_element"]["stage3"]]
rp = [NET[m][t][c]["replay"] for m in NET for t in ("32", "full") if t in NET[m] for c in ("pimcomp_element_repaired",) if (NET[m][t].get(c) or {}).get("stage3")]
eo, ei = max(r["replay"]["max_output_rel_error"] for r in el), max(r["replay"]["max_inner_rel_error"] for r in el); ro, ri = max(r["max_output_rel_error"] for r in rp), max(r["max_inner_rel_error"] for r in rp)
size = collections.Counter(NET[m]["full"]["pimcomp_element"]["cores"] for m in T["B"]["pimcomp_element"]["members"].get("computes the network", []))
szs = ", ".join((f"{v} networks compile on its shipped {k.replace('x', ' x ')} cores" if i == 0 else f"{v} on {k.replace('x', ' x ')}") for i, (k, v) in enumerate(sorted(size.items()))); k1 = K["K1_pimcomp_shipped_graphs"]; kb = {k: v for k, v in k1.items() if "__batch__" in k and v["class"] == "compiled"}; ke = {k: v for k, v in k1.items() if "__element__" in k and v["class"] == "compiled"}; POST = ("pool", "addition", "concatenation", "separate ReLU")
def ks(d): q = [v["with_instructions_of_nodes"].get(k, "0 of 0").split(" of ") for v in d.values() for k in POST]; return f"{sum(int(a) for a, _ in q)} of {sum(int(b) for _, b in q)}"
sv = R["shipped_verifier_batch_mode"]; cf = R["cimflow_nodes_without_instructions"]; mac = R["cimflow_share_of_multiply_accumulates"]; msA = [mac[m]["convolution_share"] for m in R["sets"]["A"]]
walk = T["C"]["pimcomp_batch"]["members"].get("path walk", []); loop = T["C"]["pimcomp_batch"]["members"].get("endless loop", []); rn = NET["resnet101"]["full"]["pimcomp_batch"]["front_end"]; r152 = NET["resnet152"]["full"]["pimcomp_batch"]["front_end"]
silent = [m for m in NET if NET[m]["full"]["pimcomp_batch"]["front_end"].get("unlisted_operators_accepted_without_a_message")]
c = T["C"]["cimflow"]["classes"]; ce, cb = T["C"]["pimcomp_element"]["classes"], T["C"]["pimcomp_batch"]["classes"]; cu = ("capacity", "unlisted operator", "model file above 2 GB")
sh = K["K1_cimflow_shipped_models"]["shipped_resnet18__c64"]["add_shapes_count_sum_product"]; lo, hi = min(v[1] for v in sh.values()), max(v[1] for v in sh.values()); plo, phi = min(v[2] for v in sh.values()), max(v[2] for v in sh.values())
P = f"""# Facts for the text: three-stage comparison of the compilers (package C1)

Numbers: `results.json`, rebuilt from the raw files by `scripts/rebuild.py`. Rules: `PROTOCOL.md`. Figure data:
`fig_compare.corrected.json`. Networks: torchvision classifiers with the census's random weights. Inputs: the 200 random images of Table III's PIMCOMP-NN row.

| Accepted / compiled for its own cores / computes the network | Set A, 15 at 32 x 32 | Set B, 30 at 224 x 224 | Set C, all 80 |
|---|---|---|---|
| PIMCOMP-NN 0cfbfa55, element mode, last-node entry as its README asks | {st('A','pimcomp_element')} | {st('B','pimcomp_element')} | {st('C','pimcomp_element')} |
| PIMCOMP-NN 0cfbfa55, batch mode (default) | {st('A','pimcomp_batch')} | {st('B','pimcomp_batch')} | {st('C','pimcomp_batch')} |
| CIMFlow 67f3da07, tutorial configuration, input fixed at 32 x 32 | {st('A','cimflow')} | same input as A | {st('C','cimflow')} |
| MimarSinan, 1,000 generic 22 nm SRAM cores of 256 x 256 | open | open | open (78 convert) |
| Separate line: element mode with our one-line repair of the path walk | {st('A','pimcomp_element_with_repaired_path_walk')} | {st('B','pimcomp_element_with_repaired_path_walk')} | {st('C','pimcomp_element_with_repaired_path_walk')} |
| Separate line: batch mode with the same repair | {st('A','pimcomp_batch_with_repaired_path_walk')} | {st('B','pimcomp_batch_with_repaired_path_walk')} | {st('C','pimcomp_batch_with_repaired_path_walk')} |

**PIMCOMP-NN, element mode, is correct wherever it finishes on listed operators.** Its own `Verification` class replays {len(el)} programs from
input to output. Each equals ONNX Runtime on 200 of 200 inputs (largest relative error {eo:.1e} at the output, {ei:.1e} at any convolution or fully
connected layer, tolerance 1e-5). In set B, {szs}.

**PIMCOMP-NN, batch mode, holds no instruction for {tot('B batch', POST)[1]} listed operators of set B** in its {N['B batch']['programs']} compiled programs: pools {nd('B batch','pool')}, additions
{nd('B batch','addition')}, concatenations {nd('B batch','concatenation')}, ReLUs that follow no convolution {nd('B batch','separate ReLU')}. Convolutions ({nd('B batch','convolution')}), fully connected layers and fused ReLUs have theirs. Each run
exits 0 and prints "Pass" twice. The graphs that ship with the tool give the same: {ks(kb)} such operators in {len(kb)} of its 12 graphs, against {ks(ke)} in element mode.
Its verifier compares convolution and fully connected layers only, feeds each with the reference input, and exits 0. It prints one large mean error, at
the first convolution, in {sv['largest_error_at_first_convolution']} of {sv['set_B_programs']} programs ({sv['range_of_that_error_percent'][0]:.1f}% to {sv['range_of_that_error_percent'][1]:.1f}%, every other layer at most {sv['largest_error_of_any_other_layer_percent']:.3f}%), and {sv['shipped_squeezenet']['batch']['largest'][0]:.0f}% on the shipped SqueezeNet, where element mode prints {sv['shipped_squeezenet']['element']['largest'][0]:.0e}%.

**CIMFlow compiles {T['C']['cimflow']['compiled']} of 80, and no program covers its network.** None holds an instruction for a fully connected layer (0 of {cf['nodes']['Gemm']}), a pool (0 of {cf['nodes']['MaxPool'] + cf['nodes']['GlobalAveragePool'] + cf['nodes'].get('AveragePool', 0)}) or a ReLU that
follows no convolution (0 of {cf['nodes']['Relu']}). Its documentation lists all three (pools and ReLU as "OP-level template"). An addition covers the sum of its tensor's dimensions, not their product:
on the ResNet-18 that ships with it, {lo} to {hi} elements of {plo:,} to {phi:,}. In set A the programs hold {100*min(msA):.1f}% to {100*max(msA):.1f}% of the multiply-accumulates. No output value
exists: all reads from global memory use one address, and no file holds weights. Its released flow estimates performance. It stops {c['graph structure']} networks at its own checks of the
graph's structure and {c['grouped convolution']} at a grouped convolution. {c['not defined at its fixed 32 x 32 input']} are undefined at 32 x 32, {c['crash']} ShuffleNets crash in its kernel compiler, and one model file exceeds 2 GB.

**No failure is a limit of our scripts any more** (today's figure says 39 of 80 for PIMCOMP-NN, 8 for CIMFlow). Stops of PIMCOMP-NN in set C:
- {cb['unlisted operator']} rejected with the operator's name, {cb['model file above 2 GB']} model files above 2 GB (its front end saves one protobuf message).
- {len(walk)} in a walk over every path of the graph, which roughly doubles with each residual block: ResNet-101 asks for {rn['path_visits']:.1e} visits and {rn['path_bytes']/2**40:.1f} TiB, ResNet-152 for {r152['path_visits']:.1e} visits. The repair is one line.
- {len(loop)} EfficientNets in a loop that never ends (`GetTopologyInformation` advances the wrong index). This corrects the report of 27 December, which blamed the path walk.
- Element mode also aborts at the first product of {ce.get('abort at an element-wise product', 0)} RegNetY networks and leaves out MobileNetV2's Clip (its verifier switches Clip off before it compares). The front end accepts operators outside its list in {len(silent)} networks (Mul, Sigmoid, Clip, BatchNorm) without a message.

**Changes to the paper.** Fig. 8(a): "Clean compile 11" becomes 0 for the default mode, and element mode gets its own bar. Table III, row 1: "Pools, additions, concatenations and
separate ReLUs without instructions, PIMCOMP-NN, default mode, {N['B batch']['programs']} of {N['B batch']['programs']} compiled". CIMFlow's row: "12 of 12" becomes "{T['C']['cimflow']['compiled']} of {T['C']['cimflow']['compiled']}" and adds pools and additions. Section V-D: delete the sentence that the dropped products
are outside the list, and "limits of our scripts".
**Wording that holds.** "One compiler in its default mode and another in its documented flow complete without an error on programs that omit operators on their own lists." Beside it:
"In its element mode, PIMCOMP-NN computes every network of listed operators that it compiles."
**Do not write** that PIMCOMP-NN is wrong in general, that its authors meant or missed the omission, or that a CIMFlow output is wrong (it has none).
**Fairness.** Three repairs of ours favour the tools: MNASNet's mean as a global average pool, rounded-up pools as padded pools (GoogLeNet, SqueezeNet 1.0), Clip at opset 10. PIMCOMP-NN may use up to 992 cores of
64 crossbars (about 1.0e9 weights), our chip holds 6.6e7 weights and runs in passes.
"""
open(W + "/FACTS.md", "w").write(P); print(P)
