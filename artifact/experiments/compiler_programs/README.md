# Omitted Operators in the Programs of Two Published Compilers

## What the Paper Reports

Section V-D states that PIMCOMP-NN in its default mode and CIMFlow finish without reporting an error on programs that omit operators of the network, and that 28 of the 30 executed programs of PIMCOMP-NN give the same class scores for every image.
The introduction gives the number of these programs and of their networks.
Supplement Section S23 gives the counts of omitted operators, the execution and the counter-test, and Table S9 follows one image through a program of CIMFlow.
The outcome of each of the 80 classifiers comes from the comparison itself (`artifact/experiments/compiler_comparison`).

## Setup

- **Programs.** All 34 programs that PIMCOMP-NN (commit `0cfbfa55`, default mode) emitted at an input side of 224, and all 20 programs that CIMFlow (commit `67f3da07`) emitted at its fixed input side of 32. They are the programs of the comparison.
- **Networks and inputs.** The exported networks of the comparison with random weights, and its 200 seeded random images.
- **Protocol.** We locked the execution, the tests and the counting rule before the run of record.
- **Software.** Python 3.12.3, NumPy 2.5.2, ONNX 1.23.2 and ONNX Runtime 1.31.0. The programs run in double precision.

## How It Was Run

1. `scripts/execute_program.py` executes a program of PIMCOMP-NN on a part of the images, and `scripts/merge_executions.py` joins the parts and compares the class scores of all 200 images bit for bit.
2. As a counter-test, the same script computes the operators without an instruction with our own code and compares the scores with ONNX Runtime.
3. `scripts/trace_cimflow.py` executes the control flow of all cores of a CIMFlow program and records every memory range that an instruction reads or writes. It stops at an operation that it does not know. `scripts/cimflow_facts.py` summarizes the traces.
4. `scripts/count_operators.py` counts the omitted operators of both compilers and finds the poolings with a single input value per output.
5. `scripts/data_flow.py` follows the loads and stores of the programs of PIMCOMP-NN between layers without executing them.
6. `scripts/functional_simulator_check.py` runs two emitted instructions in the functional simulator of CIMFlow.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/refinement/compiler_programs/operator_counts.json` | the omitted operators of each program, and each pooling with its sizes | `omittingall`, `omittingnets`, `text_main_pimcomp_default`, `text_main_cimflow_programs`, `text_pimcomp_default_programs`, `text_pimcomp_default_missing`, `text_pimcomp_default_one_value_poolings`, `text_cimflow_missing` and 1 more |
| `records/refinement/compiler_programs/executions.json` | the outcome of each executed program of PIMCOMP-NN | `text_main_pimcomp_executed`, `text_pimcomp_executed`, `text_pimcomp_not_executed`, `text_pimcomp_same_scores`, `text_pimcomp_no_scores`, `text_pimcomp_completed`, `text_pimcomp_completed_second_layer` |
| `records/refinement/compiler_programs/data_flow.json` | the loads and stores between the layers of the programs of PIMCOMP-NN | none |
| `records/refinement/compiler_programs/cimflow_traces.json` | what each program of CIMFlow loads, computes and stores, layer by layer for ResNet-18 (Table S9) | `text_cimflow_input_side`, `text_cimflow_addition`, `text_cimflow_stored_values`, `text_cimflow_trace_input`, `text_cimflow_trace_first`, `text_cimflow_trace_pooling`, `text_cimflow_trace_others`, `text_cimflow_trace_additions` and 3 more |

## How to Read the Records

- **Names.** `resnet18_s224` is ResNet-18 at an input side of 224. The endings `_o4`, `_o5` and `_o10` mark networks that we rewrote in favor of the compiler: a mean as a global pooling, rounded-up poolings as padded ones, and an older form of the clipping operator.
- **Omitted operators.** `totals` in `operator_counts.json` holds the counts for the 25 networks that use only operators on the list of PIMCOMP-NN, for all of its programs and for CIMFlow. A pooling with a single input value per output needs no instruction and is counted apart.
- **Activations.** A ReLU that a compiler can compute inside another instruction does not count as omitted. In CIMFlow, this is the clamp of the quantization at the end of a convolution.
- **Class scores.** `summary_input_side_224` in `executions.json` counts the executed programs (`executed`), those that store class scores (`store_class_scores`) and those that give the same scores for every image. `not_executed` names the others.
- **Counter-test.** The fields that begin with `with_our_code` belong to the counter-test. In it, the first convolution comes from the reference, and for four VGG networks also a second one, as the supplement states.
- **Trace.** `trace_of_resnet18_per_image` in `cimflow_traces.json` holds the rows of Table S9, and `instructions_in_the_functional_simulator` the two instructions of step 6.

## Not Included

The protocol, the compiled programs, the exported networks, the raw traces and the shell scripts are not published. PIMCOMP-NN and CIMFlow are software of other authors, available from their publishers. The scripts are published without comments. The authors can be asked for our own material.
