# GPU Inference Engineering

## 1. Discipline card

- **Name:** GPU Inference Engineering
- **Subtitle:** vLLM on GPUs
- **Description:** Run the vLLM inference engine on a simulated data-center GPU, prove it behaves correctly, and change its code. Labs count work instead of timing hardware.
- **Plain-words line under the description:** An LLM answers text requests. An inference engine is the program that runs the LLM on a GPU for many requests at once. You will load it, test it and change it. Each word on this page that you do not know yet has a lesson that teaches it before you need it.
- **Lab note on the card:** Labs run on a simulated data-center GPU (a simulator called simulator). The engine runs inside your own Python script, not as a network server. You learn how an engine behaves and how to prove a change is correct. You do not measure real hardware speed. A lab is one of three kinds: Python, C++ or terminal commands; some labs run on the simulated GPU and the rest need no GPU.
- **Size:** 328 lessons, the first 62 of them from the existing Python course, with 490 labs, in 18 courses taken one after another. A lesson has reading, a quiz of at most 10 questions and one, two or three labs.
- **Where the hands-on work starts:** You run your first program on the simulated GPU in lesson 63, "Open the lab terminal". The main hands-on task of this discipline is loading the vLLM engine inside a Python program and generating tokens on the simulated GPU. You first generate text with the engine in lesson 134, "Generate with an engine", where you run a script the lab supplies. You first write the code that loads the engine yourself in lesson 135, "Load the engine in Python".
- **Where the path is away from the engine:** 38 of the 328 lessons have a lab that loads the engine. There are two long stretches in which no lab loads it: lessons 203 to 242 (40 lessons): part of LLM Inference Mechanics, Developer Tools, C++ and GPU Kernels, PyTorch: Dtypes and Devices and part of From Framework to GPU; the last 34 lessons of the path, 295 to 328: part of Inference Engine Internals and Multi-GPU Communication. In those stretches you learn what the engine is built on (maths, tensors, the GPU software, C++) and, at the end, how to split a model across two GPUs, which the labs do without an engine because the engine cannot be started across two simulated GPUs.
- **Person noun:** "What an AI Inference Engineer does"

## 2. What you'll ship

**Capstone:** multi-gpu-communication 5.4 (Send only the blocks decode lacks), lab 1 `send-missing-blocks`: Design the transfer of a request's KV cache from the prefill rank to the decode rank that sends only the blocks the decode rank lacks. Graded by rubric (report + oral): correctness on the hidden simulator tests 30%; design and justification (report) 25%; prediction against counted bytes 15%; the learner's own edge-case tests 10%; honesty about the simulator (no speed claims) 10%; 5-minute oral or written explanation 10%.

**1. Run LLMs with vLLM** on a simulated GPU
- Load vLLM with a tiny model, set context length and GPU memory share, read the startup log
- Run a batch of prompts in one engine load with set sampling, a seed and a request cap
- Constrain replies with a grammar and serve two LoRA adapters beside the base model in one batch

**2. Compute serving metrics** and compare two engine runs by counted work
- Compute TTFT, TPOT, median, p99, throughput and goodput against an SLO from recorded timestamps
- Build a before-and-after table of engine steps, tokens and KV blocks for two runs
- Start vLLM's OpenAI-compatible server, predict how its /metrics counters grow, and replay a request log through per-client limits

**3. Trace GPU work in one generation step** with the simulator's kernel log and instruction report
- Run one token-producing step with the kernel log on and count the GPU kernels it launched
- Read the mix of instructions a kernel ran from the simulator's instruction report
- Find where the CPU waits for the GPU, cut four waits to one and read PyTorch's GPU memory

**4. Read and change vLLM's scheduling and memory code** in your own copy of the engine's source
- Trace a request through vLLM's source, add a scheduler log line, and break there in a debugger
- Simulate how an engine batches under a token budget, chunks long prompts and pauses requests
- Write a block-pool simulation and compare its free-block counts with vLLM's own class

**5. Quantize a model and verify its accuracy** against the original 16-bit model
- Store a tiny model's weights as 8-bit integers and measure the error layer by layer
- Compare the 8-bit copy with the original by top-token changes and perplexity against a threshold
- Load a dequantized 8-bit copy in the engine and count how many replies match the original

**6. Prepare engine changes for review** with tests and CI
- Prove the engine returns the same tokens with cached blocks, in a batch and alone
- Fix a bug a failing test points to in the lab's copy of vLLM's block pool
- Write a CI pipeline file, a pull request description, and push the fix on a branch

**7. Write HIP code under the engine** and port CUDA kernels to HIP
- Write a HIP kernel, compile it and check every element against the CPU on the simulated GPU
- Rewrite a ten-line CUDA kernel and its helper as HIP and match the expected output
- Follow one AITER call from its Python function through the C++ binding to its HIP source

**8. Split a model across two GPUs** and prove the result is unchanged
- Build an all-reduce from MoRI shared memory and check both ranks against one GPU
- Split a layer's weights across two GPUs by rows and by columns and match one GPU
- Design the KV-cache transfer from prefill rank to decode rank that sends only missing blocks

## 3. Skill graph (13 groups)

A lesson has one, two or three labs. Passing a lab moves the lesson's group from 0 towards 100%. The Labs columns count the labs of a group's lessons, in total and by kind (Python, C++, terminal). The last column says where a group's lessons run: on the simulated GPU, on two simulated GPUs, or in the lab with no GPU.

| Order | Group | What you practise | Lessons | Labs | Labs: Python / C++ / terminal | Lessons: simulated GPU / two GPUs / no GPU |
|---|---|---|---|---|---|---|
| 1 | **Scheduling & Runtime Internals** | Read, simulate and instrument vLLM's core loop: continuous batching, the scheduler's two queues, token budgets, chunked prefill and preemption, with your own log line and a debugger breakpoint in the scheduler. | 16 | 27 | 18 / 0 / 9 | 10 / 1 / 5 |
| 2 | **KV Cache & GPU Memory Management** | Size and manage an engine's GPU memory: weight and KV-cache bytes per token, cache blocks and the block table, prefix reuse, eviction, CPU offload and a block-pool simulation compared with vLLM's. | 18 | 32 | 32 / 0 / 0 | 15 / 2 / 1 |
| 3 | **Engine Setup & Configuration** | Load vLLM in a Python script on the simulated GPU and configure it: context length, memory share, float16 weights, sampling, request caps, grammar-constrained output and LoRA adapters, proven from the logs. | 13 | 23 | 22 / 0 / 1 | 11 / 2 / 0 |
| 4 | **Regression Testing, CI & Contribution** | Keep an engine change safe to hand in: Git branches, unit tests, equivalence tests on tokens and log probabilities, a CI pipeline file and a pull request description. | 14 | 22 | 10 / 0 / 12 | 11 / 1 / 2 |
| 5 | **Tensor & Expert Parallelism** | Split a model across two simulated GPUs and prove the output unchanged: ranks, MoRI shared memory, all-reduce and other collectives, row and column splits, experts on two GPUs, and prefill-decode KV transfer. | 33 | 35 | 34 / 0 / 1 | 1 / 31 / 1 |
| 6 | **Serving Metrics (TTFT, TPOT, p99)** | Compute time to first token, time per output token, median and 99th percentile from recorded timestamps, compare two engine runs by counted steps, tokens and blocks, and read a metrics page. | 8 | 13 | 13 / 0 / 0 | 6 / 0 / 2 |
| 7 | **GPU Execution Analysis** | Say what the GPU was asked to do: kernels per decode step, a kernel's instruction mix, CPU waits on the GPU, PyTorch's memory, pinned copies, attention backends, graph replay and AITER kernels. | 16 | 22 | 21 / 0 / 1 | 14 / 1 / 1 |
| 8 | **Quantization & Accuracy Verification** | Lower precision without breaking the model: 8-bit integers with a scale, error layer by layer, top-token changes, perplexity thresholds, FP8 KV cache and weights, and AWQ and GPTQ against plain rounding. | 17 | 28 | 28 / 0 / 0 | 11 / 5 / 1 |
| 9 | **ROCm Software Stack** | What sits under the engine: ROCm's layers, a kernel launch, the core libraries, CUDA-to-ROCm names, the simulator simulator, compiled-kernel caches, TunableOp files and vLLM's AITER switch. | 19 | 24 | 18 / 0 / 6 | 12 / 5 / 2 |
| 10 | **C++ & HIP Programming** | Enough C++ to work below Python: compiling and linking, types, pointers, headers and CMake, Python bindings, a first HIP kernel, CUDA kernels rewritten as HIP, and AITER calls traced to source. | 20 | 26 | 0 / 17 / 9 | 17 / 1 / 2 |
| 11 | **LLM Generation Mechanics** | How a model turns a prompt into tokens: tokenizers, chat templates, embeddings, logits, sampling, rotary positions, attention, feed-forward and expert layers, and speculative decoding, with the maths under them. | 66 | 102 | 102 / 0 / 0 | 60 / 6 / 0 |
| 12 | **Terminal, Linux & Developer Tools** | The working tools every other group uses: the terminal, pipes, exit statuses, shell scripts and functions, Linux processes, environment variables, shared libraries, the Python debugger and code search. | 26 | 38 | 10 / 0 / 28 | 14 / 11 / 1 |
| 13 | **Python for GPU Inference Engineering** | The Python every lab is written in, from the Python Essentials for Agent Builders course: scripts, data types, control flow, functions, modules, classes, files and JSON, exceptions and pytest. | 62 | 98 | 98 / 0 / 0 | 0 / 0 / 62 |
| | **Total** | | 328 | 490 | 406 / 17 / 67 | 182 / 66 / 80 |

The Python for GPU Inference Engineering group is the existing course Python Essentials for Agent Builders, taken first (62 lessons); it is counted above.

Which groups each responsibility fills: 1 fills Engine Setup & Configuration and ROCm Software Stack; 2 fills Serving Metrics (TTFT, TPOT, p99); 3 fills GPU Execution Analysis; 4 fills Scheduling & Runtime Internals and KV Cache & GPU Memory Management; 5 fills Quantization & Accuracy Verification; 6 fills Regression Testing, CI & Contribution; 7 fills C++ & HIP Programming; 8 fills Tensor & Expert Parallelism. Python for GPU Inference Engineering, LLM Generation Mechanics and Terminal, Linux & Developer Tools are foundations that the other groups build on.

## 4. Your courses

**Basics first.** Start with the 159 Basic lessons of this path, in path order: a short end-to-end overview of the whole discipline, with a hands-on lab in every course, before you go deep. They cover the Python you need; the lab terminal, the Linux machine and the simulated GPU; tokens, logits and the generation loop; the context window and KV cache, prefill and decode, batching, counted work on a roofline, splitting work across devices and one training step; your first engine run, loading the engine in your own Python and streaming its tokens; reading the startup log, measuring time to first token and time per output token and their percentiles; the maths and PyTorch basics behind them, matrices, variance and the work-items, waves and workgroups of a launch; the ROCm stack and a kernel launch; temperature, embeddings, attention scores, the causal mask, experts and the key-value cache; quantizing with a scale; a first C++ compile; the ROCm families; engine dtype settings, a cap on running requests, greedy-output checks and AITER kernels; and why two GPUs have to talk. 54 of them are Python Essentials lessons; if you pass the Python Essentials placement exam, you skip those. Then take the other 169 lessons, the Advanced ones, including the capstone.

You take these 18 courses in this order. Each course is taken once. "Chapters taken" and "Lessons taken" count what this path uses; a course can hold further chapters that other paths use.

| No. | Course | What it is | Chapters taken | Lessons taken |
|---|---|---|---|---|
| 1 | Python Essentials for Agent Builders | The existing GenBodha course that takes a learner from the terminal and VS Code through Python's types, control flow, functions, modules, lists, dictionaries, classes, files, JSON, errors, tests, configuration, decorators and context managers, reused as it is at the start of every discipline path. | 13 | 62 |
| 2 | Linux and Shell on a GPU Machine | You learn to work in the lab's Linux terminal on the lab machine's own GPU material: run and join commands on rocminfo reports, the simulator's kernel log and its launch records, write small shell scripts and functions that start programs on the two simulated GPUs, look at the machine, its GPUs and the simulator that plays them, tell a GPU run from a CPU run by the GPU memory counter and the launch records, log a program's GPU work, repeat commands and read JSON records in the shell, and use Python's argparse, subprocess, regular expressions, functions as values and generators, every lab running on the simulated GPU except two that read a saved device list and a saved log. | 2 | 20 |
| 3 | PyTorch: First Tensors | You create your first PyTorch tensors on the CPU and on the simulated GPU, find the GPU from Python and move a tensor to it and back, predicting the GPU memory each GPU tensor takes, and hand a tensor's numbers to NumPy and back. | 1 | 4 |
| 4 | LLM Basics | You learn what a language model reads and writes, what is in its files and how it produces text one token at a time, running a tiny model on the simulated GPU, predicting and checking with the GPU memory counter the memory its IDs and weights take, and counting from the simulator's launch records the kernels a forward pass and a pick launch, with chat templates, weight memory and stop conditions for the paths that go on to serve or fine-tune a model, and a comparison of tokenizer kinds for the inference path; every lab runs on the simulated GPU except the CPU-only tokenizer comparison, which says why. | 4 | 20 |
| 5 | Maths: Bits and Matrices | You learn the number work that GPU programs rest on, binary and hexadecimal, how a decimal number is stored in bits, and vectors and matrices up to the matrix product, and you do each on the simulated GPU, checking your predictions of the bytes its memory counter shows and of the kernel launches its launch records list, and, for a vector's norm, of the work-items, waves and workgroups a launch became (a foundation course, not maths credit). | 3 | 8 |
| 6 | Maths: Change and Chance | You learn to measure how fast a value changes and to read and sample from a list of probabilities, with the logarithm and the slopes of curves for the paths that need them, and you run each on up to a million numbers on the simulated GPU, checking the results against the CPU, seeing where float32 rounding shows, predicting the GPU memory the work takes and reading from the launch records how many launches, workgroups and instructions per wave it became (a foundation course, not maths credit). | 2 | 5 |
| 7 | Maths: Averages and Plots | You learn to combine probabilities over steps, to average over many trials, to measure how much repeated runs differ, and to plot and compare curves, doing each also for up to a million cases on the simulated GPU and reading what the work became there: the GPU memory it took and the kernels it launched (a foundation course, not maths credit). | 1 | 6 |
| 8 | PyTorch: Shapes | You learn to read a tensor's shape, take parts of it, reduce it along a dimension, combine tensors of different shapes and count the bytes a tensor takes, all on the simulated GPU, checking each with the GPU memory counter or the launch records of the kernels it ran. | 3 | 5 |
| 9 | PyTorch: Computing With Tensors | Every path starts with matrix products and softmax on the simulated GPU, read through the launch records of the kernels they start, and the kernel and post-training paths go on to batched products and gradients, a matrix product's two gradients worked out by hand among them, the post-training path to modules, losses and a complete GPU training loop that fine-tunes a small model for one step, checked against the CPU, the launch records and the GPU memory counter. | 2 | 3 |
| 10 | First Engine Runs | You generate text with an inference engine on the simulated GPU, load it from your own script, learn the limits its context length and GPU memory set, compute latency figures from recorded timestamps, and read from the simulator's launch records, the GPU memory counter and the engine's step report the GPU work and memory behind the tokens; the latency-percentile labs, the chat-trimming lab and the wrong-path load run on the CPU. | 3 | 14 |
| 11 | The ROCm Stack | You learn what ROCm is made of and which log lines each of its layers writes, how the lab's simulated GPU runs a GPU kernel and reports what it executed, how to check that installed versions fit together, and how to list a machine's GPUs with their compute units, waves and memory. | 2 | 7 |
| 12 | LLM Inference Mechanics | You open up text generation on the simulated GPU, starting with how the next token is chosen and going on, as far as your path needs, to what one model layer computes (rotary positions, SwiGLU, residuals and norms, a whole mixture-of-experts layer), why keys and values are cached and how a sliding window bounds them, how an engine batches requests, reuses, offloads and routes prefixes, what 8-bit and lower-bit weights cost in accuracy and memory, and how speculative decoding drafts and verifies tokens, with every lab running your code on the simulated GPU and making you check something true about how it ran: the GPU memory each piece takes against your own prediction, which launches change with a setting and which do not, how many workgroups and compute units a product or a softmax could occupy, the CPU's waits for the GPU, and the engine's steps, KV blocks and cached tokens. | 10 | 49 |
| 13 | Developer Tools | Three separate toolkits that a path takes as it needs them, each practised on GPU work: sharing a small GPU project with Git and seeing a branch change what runs on the simulated GPU, pausing and searching PyTorch and GPU-kernel code whose tensors, memory and launches live on the simulated GPU, and starting GPU programs as second processes whose launch records and exit codes you read. | 3 | 10 |
| 14 | C++ and GPU Kernels | You learn enough C++ to compile and read small programs, building every one with hipcc and running its functions on the simulated GPU next to the CPU, write first GPU kernels in HIP C++, build C++ code that Python can call and that launches GPU kernels, and in every lab read how a launch ran from its launch records, the values its work-items stored, the kernel log or the HIP runtime's log. | 4 | 20 |
| 15 | PyTorch: Dtypes and Devices | Chapters a path takes as it needs them: how a tensor's shape and number format change its memory and accuracy and how to check a GPU result against the CPU, how strides and floating-point formats are laid out, and how to see when a program waits for the GPU and how much GPU memory it holds, each checked on the simulated GPU with its memory counter, launch records or a wait counter. | 1 | 4 |
| 16 | From Framework to GPU | You learn how ROCm's tools, projects and libraries are layered from PyTorch, vLLM and Triton down to the GPU, at the depth your path needs: the families, the main chain of libraries and what a running framework loads on every path, one call traced through the runtime to its kernel, the library behind each kernel and the points where tools attach on the inference and kernel paths, the compile paths to a gfx950 code object and hipBLASLt's own dependencies on the kernel path, and the CUDA names of GPU hardware and tools with their AMD counterparts on the kernel path. | 2 | 9 |
| 17 | Inference Engine Internals | You work inside the vLLM engine: configure it and read from launch records what its 16-bit setting changes on the GPU, serve FP8 and 4-bit weights and an FP8 KV cache and prove at start-up that each is active, read, test and extend its source, follow and simulate its scheduler and run its steps as GPU work, count the GPU work of one decode step and see its attention backend, graphs and AITER kernels, constrain its output, serve adapters and read its metrics, and prepare a small change as a pull request, with most labs on the simulated GPU and the labs that read source, lint a file or use git on the CPU. | 7 | 49 |
| 18 | Multi-GPU Communication | You learn why the GPUs of one job must exchange data, build that exchange step by step on two simulated GPUs, from copies through the CPU that the launch records show to one-sided writes with MoRI and the collectives built from them, split one model layer and one attention computation across them, and, on the inference path, run prefill on one GPU and decode on the other. | 5 | 33 |
| | **Total** | | 68 | 328 |

## 5. Lesson map

You meet the lessons in the order below, lesson 1 to lesson 328: course by course, inside a course chapter by chapter, inside a chapter lesson by lesson. The "No." column is the lesson's place on this path; the "Lesson" column is its course, chapter and lesson number. Chapter numbers skip in Maths: Bits and Matrices, C++ and GPU Kernels, PyTorch: Dtypes and Devices, because those courses also hold chapters that other paths use and this one does not; you miss nothing by the skip.

Why this order. Python Essentials for Agent Builders comes first, because every lab is a Python program or a set of terminal steps checked by tests, and it teaches the terminal, the editor, Python and pytest from the start. The lab terminal comes next, because every terminal lab asks you to write its steps as shell functions. **Lesson 63, "Open the lab terminal", is the first time you run a program on the simulated GPU. Lesson 134, "Generate with an engine", is the first time you do this discipline's main task, loading the vLLM engine inside a Python program and generating tokens on the simulated GPU: there you run a script the lab supplies. In lesson 135, "Load the engine in Python", you write those calls yourself.** Before the first engine run you learn what the script does: the first PyTorch tensors and how a program finds the GPU, then tokens and the tokenizers models ship, a model's files and the loop that generates one token at a time; then the maths it rests on (bits, how a decimal number is stored, bytes, vectors and matrices), tensor shapes and the first tensor computations, and how an LLM runs and trains: attention, the KV cache, prefill and decode, batching, counted work, splitting work across devices and one training step. The engine load you write comes right after the supplied run, and streaming tokens out follows it. After the first engine course come the GPU software; then sampling, attention in full, the KV cache, batching and quantization in depth, which rest on them; then the tools, the C++ and the HIP kernels that sit under the engine; then the engine's own scheduler, memory and test code; and last, two GPUs.

LAB column: `simulator-gpu` means at least one of the lesson's labs runs on the simulated GPU; `simulator-multi` means at least one uses two simulated GPUs; `pod-only` means every lab runs in the lab with no GPU. Labs column: how many labs the lesson has, and of which kind.

### 1. Python Essentials for Agent Builders (`python-essentials-for-agent-builders`)

The existing GenBodha course that takes a learner from the terminal and VS Code through Python's types, control flow, functions, modules, lists, dictionaries, classes, files, JSON, errors, tests, configuration, decorators and context managers, reused as it is at the start of every discipline path. Lessons 1 to 62.

#### Chapter 1: Your Dev Environment

By the end you can move between folders and tell absolute from relative paths with cd, ls and pwd, create, move, copy and delete files and folders from the terminal, set up VS Code with its Python extension, and work in its integrated terminal with a chosen shell and its shortcuts.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 1 | python-essentials-for-agent-builders 1.1 | Navigate filesystem with terminal | Python Programming | pod-only | 1 (Python) |
| 2 | python-essentials-for-agent-builders 1.2 | Manage files from command line | Python Programming | pod-only | 1 (Python) |
| 3 | python-essentials-for-agent-builders 1.3 | Set up VS Code | Python Programming | pod-only | 1 (Python) |
| 4 | python-essentials-for-agent-builders 1.4 | Configure terminal in VS Code | Python Programming | pod-only | 1 (Python) |

#### Chapter 2: Python, Git & Package Management

By the end you can install and check Python and make a virtual environment, write and run a first script from the terminal and from VS Code, try expressions in the REPL, start a Git repository with a .gitignore and a first commit, stage, commit and read the history, and install packages with pip and list them in requirements.txt.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 5 | python-essentials-for-agent-builders 2.1 | Install and verify Python | Python Programming | pod-only | 1 (Python) |
| 6 | python-essentials-for-agent-builders 2.2 | Write hello world script | Python Programming | pod-only | 1 (Python) |
| 7 | python-essentials-for-agent-builders 2.3 | Use Python REPL | Python Programming | pod-only | 1 (Python) |
| 8 | python-essentials-for-agent-builders 2.4 | Initialize Git repository | Python Programming | pod-only | 1 (Python) |
| 9 | python-essentials-for-agent-builders 2.5 | Track changes with Git | Python Programming | pod-only | 1 (Python) |
| 10 | python-essentials-for-agent-builders 2.6 | Install packages with pip | Python Programming | pod-only | 1 (Python) |

#### Chapter 3: Variables & Basic Types

By the end you can name and reassign variables, work with strings and their methods, compute with integers and floats including integer division and modulo, combine comparisons with and, or and not, and format text and numbers with f-strings.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 11 | python-essentials-for-agent-builders 3.1 | Create and name variables | Python Programming | pod-only | 1 (Python) |
| 12 | python-essentials-for-agent-builders 3.2 | Work with strings | Python Programming | pod-only | 1 (Python) |
| 13 | python-essentials-for-agent-builders 3.3 | Work with numbers | Python Programming | pod-only | 1 (Python) |
| 14 | python-essentials-for-agent-builders 3.4 | Work with booleans | Python Programming | pod-only | 1 (Python) |
| 15 | python-essentials-for-agent-builders 3.5 | Format with f-strings | Python Programming | pod-only | 1 (Python) |

#### Chapter 4: Control Flow

By the end you can choose between branches with if, elif and else, loop over ranges, strings and enumerate with for, repeat with while until a condition holds, and leave or skip loop passes with break and continue.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 16 | python-essentials-for-agent-builders 4.1 | Make decisions with if/elif/else | Python Programming | pod-only | 1 (Python) |
| 17 | python-essentials-for-agent-builders 4.2 | Iterate with for loops | Python Programming | pod-only | 1 (Python) |
| 18 | python-essentials-for-agent-builders 4.3 | Repeat with while loops | Python Programming | pod-only | 1 (Python) |
| 19 | python-essentials-for-agent-builders 4.4 | Control loop execution | Python Programming | pod-only | 1 (Python) |

#### Chapter 5: Functions

By the end you can define and call functions, give them parameters with defaults, return one or several values, document them with docstrings, and tell local from global variables.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 20 | python-essentials-for-agent-builders 5.1 | Define and call functions | Python Programming | pod-only | 1 (Python) |
| 21 | python-essentials-for-agent-builders 5.2 | Use parameters | Python Programming | pod-only | 1 (Python) |
| 22 | python-essentials-for-agent-builders 5.3 | Return values | Python Programming | pod-only | 1 (Python) |
| 23 | python-essentials-for-agent-builders 5.4 | Document with docstrings | Python Programming | pod-only | 1 (Python) |
| 24 | python-essentials-for-agent-builders 5.5 | Understand scope | Python Programming | pod-only | 1 (Python) |

#### Chapter 6: Modules & Imports

By the end you can import from the standard library, write your own module with a __name__ guard, see and extend where Python looks for modules, and build a package with __init__.py.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 25 | python-essentials-for-agent-builders 6.1 | Import standard library | Python Programming | pod-only | 3 (Python) |
| 26 | python-essentials-for-agent-builders 6.2 | Create custom modules | Python Programming | pod-only | 3 (Python) |
| 27 | python-essentials-for-agent-builders 6.3 | Understand Python path | Python Programming | pod-only | 3 (Python) |
| 28 | python-essentials-for-agent-builders 6.4 | Create packages | Python Programming | pod-only | 3 (Python) |

#### Chapter 7: Lists & Tuples

By the end you can create lists and reach their items by index, change, sort and reverse them, take slices with a step, build them with comprehensions, and use and unpack tuples.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 29 | python-essentials-for-agent-builders 7.1 | Create and access lists | Python Programming | pod-only | 3 (Python) |
| 30 | python-essentials-for-agent-builders 7.2 | Modify lists | Python Programming | pod-only | 3 (Python) |
| 31 | python-essentials-for-agent-builders 7.3 | Slice lists | Python Programming | pod-only | 3 (Python) |
| 32 | python-essentials-for-agent-builders 7.4 | Use list comprehensions | Python Programming | pod-only | 3 (Python) |
| 33 | python-essentials-for-agent-builders 7.5 | Work with tuples | Python Programming | pod-only | 3 (Python) |

#### Chapter 8: Dictionaries & Sets

By the end you can create dictionaries and read them safely with get, add, update, delete and merge their entries, loop over keys, values and items, reach into nested dictionaries, and use sets and their operations.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 34 | python-essentials-for-agent-builders 8.1 | Create and access dicts | Python Programming | pod-only | 1 (Python) |
| 35 | python-essentials-for-agent-builders 8.2 | Modify dictionaries | Python Programming | pod-only | 1 (Python) |
| 36 | python-essentials-for-agent-builders 8.3 | Iterate over dicts | Python Programming | pod-only | 1 (Python) |
| 37 | python-essentials-for-agent-builders 8.4 | Work with nested dicts | Python Programming | pod-only | 1 (Python) |
| 38 | python-essentials-for-agent-builders 8.5 | Use sets | Python Programming | pod-only | 1 (Python) |

#### Chapter 9: Classes & Dataclasses

By the end you can define a class with __init__, model data with dataclasses and typed fields, add methods and properties, give fields defaults, and extend a class by inheritance with super().

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 39 | python-essentials-for-agent-builders 9.1 | Understand class basics | Python Programming | pod-only | 1 (Python) |
| 40 | python-essentials-for-agent-builders 9.2 | Create dataclasses | Python Programming | pod-only | 1 (Python) |
| 41 | python-essentials-for-agent-builders 9.3 | Add methods | Python Programming | pod-only | 1 (Python) |
| 42 | python-essentials-for-agent-builders 9.4 | Use default values | Python Programming | pod-only | 1 (Python) |
| 43 | python-essentials-for-agent-builders 9.5 | Basic inheritance | Python Programming | pod-only | 1 (Python) |

#### Chapter 10: Files, JSON & Error Handling

By the end you can read and write text files with a with statement, read and write JSON, handle paths with pathlib, catch and clean up after exceptions, and define and raise your own exceptions.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 44 | python-essentials-for-agent-builders 10.1 | Read and write files | Python Programming | pod-only | 3 (Python) |
| 45 | python-essentials-for-agent-builders 10.2 | Work with JSON | Python Programming | pod-only | 3 (Python) |
| 46 | python-essentials-for-agent-builders 10.3 | Use pathlib | Python Programming | pod-only | 3 (Python) |
| 47 | python-essentials-for-agent-builders 10.4 | Handle exceptions | Python Programming | pod-only | 3 (Python) |
| 48 | python-essentials-for-agent-builders 10.5 | Create custom exceptions | Python Programming | pod-only | 3 (Python) |

#### Chapter 11: Basic Testing

By the end you can check results with assert, write test functions for normal and edge cases, run them with pytest and read its report, and test dataclasses, methods and the errors they raise with simple fixtures.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 49 | python-essentials-for-agent-builders 11.1 | Use assert statements | Python Programming | pod-only | 3 (Python) |
| 50 | python-essentials-for-agent-builders 11.2 | Create test functions | Python Programming | pod-only | 3 (Python) |
| 51 | python-essentials-for-agent-builders 11.3 | Run pytest | Python Programming | pod-only | 3 (Python) |
| 52 | python-essentials-for-agent-builders 11.4 | Test classes | Python Programming | pod-only | 3 (Python) |

#### Chapter 12: Environment Variables & Configuration

By the end you can read environment variables with os.environ, keep secrets in a .env file left out of Git, load it with python-dotenv, handle missing variables with defaults and clear errors, and organise settings in a config module with a .env.example.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 53 | python-essentials-for-agent-builders 12.1 | Understand environment variables | Python Programming | pod-only | 1 (Python) |
| 54 | python-essentials-for-agent-builders 12.2 | Use .env files | Python Programming | pod-only | 1 (Python) |
| 55 | python-essentials-for-agent-builders 12.3 | Load with python-dotenv | Python Programming | pod-only | 1 (Python) |
| 56 | python-essentials-for-agent-builders 12.4 | Handle missing variables | Python Programming | pod-only | 1 (Python) |
| 57 | python-essentials-for-agent-builders 12.5 | Organize configuration | Python Programming | pod-only | 1 (Python) |

#### Chapter 13: Decorators & Context Managers

By the end you can read how a decorator wraps a function, write decorators with functools.wraps, use the with statement and several context managers together, write your own context managers, and combine decorators and context managers as LLM libraries do.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 58 | python-essentials-for-agent-builders 13.1 | Understand decorators | Python Programming | pod-only | 1 (Python) |
| 59 | python-essentials-for-agent-builders 13.2 | Write simple decorators | Python Programming | pod-only | 1 (Python) |
| 60 | python-essentials-for-agent-builders 13.3 | Use context managers | Python Programming | pod-only | 1 (Python) |
| 61 | python-essentials-for-agent-builders 13.4 | Write context managers | Python Programming | pod-only | 1 (Python) |
| 62 | python-essentials-for-agent-builders 13.5 | Combine patterns | Python Programming | pod-only | 1 (Python) |

### 2. Linux and Shell on a GPU Machine (`linux-and-shell-on-a-gpu-machine`)

You learn to work in the lab's Linux terminal on the lab machine's own GPU material: run and join commands on rocminfo reports, the simulator's kernel log and its launch records, write small shell scripts and functions that start programs on the two simulated GPUs, look at the machine, its GPUs and the simulator that plays them, tell a GPU run from a CPU run by the GPU memory counter and the launch records, log a program's GPU work, repeat commands and read JSON records in the shell, and use Python's argparse, subprocess, regular expressions, functions as values and generators, every lab running on the simulated GPU except two that read a saved device list and a saved log. Lessons 63 to 82.

#### Chapter 1: The Terminal and Shell Scripts

By the end you can run commands in the lab terminal and list the lab machine's two simulated GPUs with rocminfo, join commands with pipes and filters to pull the one line or number you want out of a rocminfo report or the simulator's kernel log and count a GPU program's kernel launches, send a GPU program's output, its errors and its launch records to separate files, store a command's output, do arithmetic on it and act on the exit status of a GPU check with if, and write scripts and shell functions that take arguments, give back a status, start GPU programs on a chosen GPU and read the size of a launch from its record, repeat commands with for and while loops, print an aligned table with printf, add up a column with awk and wait for a GPU job's result file with sleep, and read a GPU program's JSON launch records with jq.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 63 | linux-and-shell-on-a-gpu-machine 1.1 | Open the lab terminal | Terminal, Linux & Developer Tools | simulator-gpu | 1 (terminal) |
| 64 | linux-and-shell-on-a-gpu-machine 1.2 | Keep and count lines with pipes | Terminal, Linux & Developer Tools | pod-only | 1 (terminal) |
| 65 | linux-and-shell-on-a-gpu-machine 1.3 | Pick fields with cut, awk and sort | Terminal, Linux & Developer Tools | simulator-multi | 1 (terminal) |
| 66 | linux-and-shell-on-a-gpu-machine 1.4 | Send output to a file | Terminal, Linux & Developer Tools | simulator-multi | 2 (terminal) |
| 67 | linux-and-shell-on-a-gpu-machine 1.5 | Capture output and exit status | Terminal, Linux & Developer Tools | simulator-multi | 2 (terminal) |
| 68 | linux-and-shell-on-a-gpu-machine 1.6 | Run a script with arguments | Terminal, Linux & Developer Tools | simulator-multi | 2 (terminal) |
| 69 | linux-and-shell-on-a-gpu-machine 1.7 | Write shell functions | Terminal, Linux & Developer Tools | simulator-multi | 2 (terminal) |
| 70 | linux-and-shell-on-a-gpu-machine 1.8 | Repeat commands with loops | Terminal, Linux & Developer Tools | simulator-multi | 1 (terminal) |
| 71 | linux-and-shell-on-a-gpu-machine 1.9 | Read JSON launch records with jq | Terminal, Linux & Developer Tools | simulator-gpu | 1 (terminal) |

#### Chapter 2: The Machine, Its GPU and a Program's Log

By the end you can show the lab machine's CPU, memory, disk and GPUs and the running programs, among them the simulator that plays the GPU, read your pod's own CPU and memory limits against the node's, tell a program's GPU run from its CPU run by the GPU memory counter, whose growth you predict in 512-byte allocation blocks, and by its addition kernel's launch record, read a device file's numbers, find the device file a driver created and show the simulated GPU working without one, choose the GPUs a program sees with an exported variable and tell them apart by identifier, list the libraries a GPU program loads, count its launch blocks and make it start by putting a missing library's folder back on the library path, log a program's GPU work and read a log back in order, write a Python script that reads its options with argparse and start it from Python with subprocess, find text in a kernel log with Python regular expressions, pass functions as values, and write a generator that adds chunks of a list on the GPU only when asked.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 72 | linux-and-shell-on-a-gpu-machine 2.1 | Meet the Linux machine | Terminal, Linux & Developer Tools | simulator-gpu | 2 (terminal) |
| 73 | linux-and-shell-on-a-gpu-machine 2.2 | Read your pod's limits | Terminal, Linux & Developer Tools | simulator-multi | 1 (terminal) |
| 74 | linux-and-shell-on-a-gpu-machine 2.3 | Meet the GPU | ROCm Platform on the Simulated GPU | simulator-gpu | 1 (terminal) |
| 75 | linux-and-shell-on-a-gpu-machine 2.4 | Read device files | Terminal, Linux & Developer Tools | simulator-gpu | 2 (terminal) |
| 76 | linux-and-shell-on-a-gpu-machine 2.5 | Export shell variables | Terminal, Linux & Developer Tools | simulator-multi | 2 (terminal) |
| 77 | linux-and-shell-on-a-gpu-machine 2.6 | Inspect shared libraries | Terminal, Linux & Developer Tools | simulator-gpu | 2 (terminal) |
| 78 | linux-and-shell-on-a-gpu-machine 2.7 | Write log messages | Terminal, Linux & Developer Tools | simulator-gpu | 2 (Python) |
| 79 | linux-and-shell-on-a-gpu-machine 2.8 | Run a script with options from Python | Terminal, Linux & Developer Tools | simulator-gpu | 1 (Python) |
| 80 | linux-and-shell-on-a-gpu-machine 2.9 | Find text with Python regular expressions | Terminal, Linux & Developer Tools | simulator-gpu | 1 (Python) |
| 81 | linux-and-shell-on-a-gpu-machine 2.10 | Pass functions as values | Terminal, Linux & Developer Tools | simulator-gpu | 1 (Python) |
| 82 | linux-and-shell-on-a-gpu-machine 2.11 | Write a generator | Terminal, Linux & Developer Tools | simulator-gpu | 1 (Python) |

### 3. PyTorch: First Tensors (`pytorch-first-tensors`)

You create your first PyTorch tensors on the CPU and on the simulated GPU, find the GPU from Python and move a tensor to it and back, predicting the GPU memory each GPU tensor takes, and hand a tensor's numbers to NumPy and back. Lessons 83 to 86.

#### Chapter 1: First Tensors and the GPU

By the end you can create a tensor from a Python list or a fill value directly on the CPU or on the simulated GPU and check both hold the same numbers, predict the bytes a tensor takes and see the GPU memory counter grow by them for the GPU tensor only, check from PyTorch that a GPU is available and print its name, count, architecture and memory size in GiB and whether a number of bytes fits in its free memory, move a tensor to the GPU and back while checking which device holds it and the memory its GPU copy takes and gives back, and hand a GPU tensor's numbers to NumPy through the CPU and back to the GPU.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 83 | pytorch-first-tensors 1.1 | Create tensors | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 84 | pytorch-first-tensors 1.2 | Find the GPU | ROCm Platform on the Simulated GPU | simulator-multi | 1 (Python) |
| 85 | pytorch-first-tensors 1.3 | Move tensors to devices | ROCm Platform on the Simulated GPU | simulator-gpu | 1 (Python) |
| 86 | pytorch-first-tensors 1.4 | Hand tensors to NumPy and back | LLM Generation Mechanics | simulator-gpu | 1 (Python) |

### 4. LLM Basics (`llm-basics`)

You learn what a language model reads and writes, what is in its files and how it produces text one token at a time, running a tiny model on the simulated GPU, predicting and checking with the GPU memory counter the memory its IDs and weights take, and counting from the simulator's launch records the kernels a forward pass and a pick launch, with chat templates, weight memory and stop conditions for the paths that go on to serve or fine-tune a model, and a comparison of tokenizer kinds for the inference path; every lab runs on the simulated GPU except the CPU-only tokenizer comparison, which says why. Lessons 87 to 133.

#### Chapter 1: Tokens, Model Files and the Generation Loop

By the end you can make a prompt grow one piece at a time with a stand-in and with a tiny model whose weights sit on the simulated GPU, split text into tokens and turn tokens into IDs and back, put token IDs on the GPU as a tensor or a padded batch and predict the GPU memory they take in 512-byte blocks, read a model's layer count, hidden size and vocabulary size from its config and check them against its token embedding on the GPU, list the weight tensors in its file and check the GPU memory they take, read the scores the model on the GPU gives every possible next token, match them with the CPU's and count the kernel launches of a forward pass, pick the top-scoring token from a list and on the GPU, and generate a reply in a loop on the GPU while predicting the forward passes and the tokens they process.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 87 | llm-basics 1.1 | Meet an LLM | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 88 | llm-basics 1.2 | Split text into tokens | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 89 | llm-basics 1.3 | Encode and decode IDs | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 90 | llm-basics 1.4 | Read a model config | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 91 | llm-basics 1.5 | List weight tensors | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 92 | llm-basics 1.6 | Read next-token logits | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 93 | llm-basics 1.7 | Pick the top token | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 94 | llm-basics 1.8 | Loop for n tokens | LLM Generation Mechanics | simulator-gpu | 2 (Python) |

#### Chapter 2: Chat Templates, Weight Memory and Stop Conditions

By the end you can turn a list of chat messages into one prompt string with a chat template, put its IDs on the simulated GPU and count a special token there, compute the bytes and gigabytes a model's weights need, check the total against the model file, see small tensors take whole blocks of GPU memory and check a 16-bit prediction on a bfloat16 copy on the GPU, load the tokenizer stored with a model and look up the token embedding rows of a prompt's IDs on the GPU, and end generation on an end-of-sequence token, a stop string or a token limit with every token picked on the GPU, reporting which condition ended it and counting the picks in the launch records.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 95 | llm-basics 2.1 | Apply a chat template | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 96 | llm-basics 2.2 | Estimate weight memory | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |
| 97 | llm-basics 2.3 | Load a tokenizer | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 98 | llm-basics 2.4 | Set stop conditions | LLM Generation Mechanics | simulator-gpu | 3 (Python) |

#### Chapter 3: Tokenizer Kinds

By the end you can compare the tokenizer kinds models ship by how they split bytes, spaces and text outside ASCII, predict and check on the simulated GPU the memory the same sentences take as a padded batch of IDs under two tokenizers, and count on the CPU the tokens per word a real tokenizer needs for English, code and other languages.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 99 | llm-basics 3.1 | Compare tokenizer kinds | LLM Generation Mechanics | simulator-gpu | 2 (Python) |

#### Chapter 4: How an LLM Runs and Trains

By the end you can compute one token's attention over the tokens up to it and read a config's attention heads, count a chat's tokens against a model's context window and size and allocate its KV cache, split a request into its prefill and decode phases and read its time to first token and time per output token, batch several requests and count the passes batching saves, count a matrix product's FLOPs and bytes and say whether it is compute-bound or memory-bound on a roofline, split a matrix product across two devices and check it against one, and write one training step that makes the loss fall.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 127 | llm-basics 4.1 | Meet attention: queries, keys, values and heads | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 128 | llm-basics 4.2 | Fit a chat in the context window and size its KV cache | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 129 | llm-basics 4.3 | Split a request into prefill and decode | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 130 | llm-basics 4.4 | Batch several requests | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 131 | llm-basics 4.5 | Count work and bytes: compute-bound or memory-bound | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 132 | llm-basics 4.6 | Split work across devices | LLM Generation Mechanics | simulator-multi | 1 (Python) |
| 133 | llm-basics 4.7 | Write one training step | LLM Generation Mechanics | simulator-gpu | 1 (Python) |

### 5. Maths: Bits and Matrices (`maths-bits-and-matrices`)

You learn the number work that GPU programs rest on, binary and hexadecimal, how a decimal number is stored in bits, and vectors and matrices up to the matrix product, and you do each on the simulated GPU, checking your predictions of the bytes its memory counter shows and of the kernel launches its launch records list, and, for a vector's norm, of the work-items, waves and workgroups a launch became (a foundation course, not maths credit). Lessons 100 to 107.

#### Chapter 1: Binary, Vectors and Matrices

By the end you can write whole numbers in binary, convert them back and show from their binary digits that the simulated GPU's reported counts of 64 and 256 are powers of two, store numbers as a vector or a matrix and as a GPU tensor, read its length or its shape, rows and columns and where each entry sits in GPU memory, and predict its bytes against the GPU memory counter, flattened view included, compute the dot product of two vectors by hand and on the simulated GPU, use it to pick the stored vector that scores highest against a query and show from the launch records that each GPU dot product is a multiply and an adding-up launch, and multiply a matrix by a vector with one dot product per row and on the GPU, predicting and reading from the launch records that @ is one launch whatever the number of rows while row by row is two launches per row.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 100 | maths-bits-and-matrices 1.1 | Count in binary | Quantization & Accuracy Verification | simulator-multi | 1 (Python) |
| 101 | maths-bits-and-matrices 1.2 | Store a vector | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 102 | maths-bits-and-matrices 1.3 | Store a matrix | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 103 | maths-bits-and-matrices 1.4 | Score two vectors | LLM Generation Mechanics | simulator-multi | 2 (Python) |
| 104 | maths-bits-and-matrices 1.5 | Multiply matrix and vector | LLM Generation Mechanics | simulator-multi | 1 (Python) |

#### Chapter 2: Fractions in Bits and Matrix Times Matrix

By the end you can show how a number with a fractional part is stored in bits as a sign, an exponent and digits, that the simulated GPU stores the same 32 bits and that adding 1 to those bits viewed as a whole number runs a whole-number add, find a decimal that is stored slightly wrong and show that 32-bit GPU tensors store it with a larger error than Python's floats, so the GPU's float32 add makes 0.1 + 0.2 equal 0.3, and multiply two matrices after predicting the shape and bytes of the result, checking the shape on the GPU and the bytes against the memory counter after a warm-up product, and show from the launch records that @ is one matrix-library launch at any size while entry by entry takes an adding-up launch per entry.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 105 | maths-bits-and-matrices 2.1 | Store a decimal number | Quantization & Accuracy Verification | simulator-gpu | 2 (Python) |
| 106 | maths-bits-and-matrices 2.2 | Multiply two matrices | LLM Generation Mechanics | simulator-gpu | 2 (Python) |

#### Chapter 4: Hexadecimal and Bytes

By the end you can read and write numbers in base sixteen, check that each decimal and hexadecimal pair the live rocminfo report prints for the simulated GPUs names the same number, group eight bits into one byte, print the bytes a GPU tensor holds as hexadecimal digits, and predict in hexadecimal the growth of the GPU memory counter for a float32 tensor.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 107 | maths-bits-and-matrices 4.1 | Read hexadecimal | KV Cache & GPU Memory Management | simulator-multi | 2 (Python) |

### 6. Maths: Change and Chance (`maths-change-and-chance`)

You learn to measure how fast a value changes and to read and sample from a list of probabilities, with the logarithm and the slopes of curves for the paths that need them, and you run each on up to a million numbers on the simulated GPU, checking the results against the CPU, seeing where float32 rounding shows, predicting the GPU memory the work takes and reading from the launch records how many launches, workgroups and instructions per wave it became (a foundation course, not maths credit). Lessons 108 to 112.

#### Chapter 1: Slopes, Growth and Probability Lists

By the end you can measure a straight line's slope as rise divided by run and compute a million slopes at once on the simulated GPU, counting from the launch records that one line of arithmetic became three launches; compute values that grow by the same factor each step and use exp, on the CPU and as float32 GPU tensors, predicting the GPU memory a series holds and seeing where float32 rounding stops (1 + 1/n) to the power n approaching e; check that a list of probabilities is valid, also for up to a million entries on the GPU, reading from each sum's launch record how a reduction gives a few workgroups whose work-items each add up many entries; and draw random outcomes that appear about as often as their probabilities say, measuring how the gap shrinks as the number of draws grows, drawing a million outcomes on the GPU that equal the CPU draws one for one, predicting the bytes of the comparison table the draws rest on and reading how the comparison's workgroups grow with the draws and how many of the 256 compute units it could occupy.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 108 | maths-change-and-chance 1.1 | Measure a slope | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 109 | maths-change-and-chance 1.2 | Grow by repeated multiplying | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 110 | maths-change-and-chance 1.3 | Read a probability list | LLM Generation Mechanics | simulator-multi | 1 (Python) |
| 111 | maths-change-and-chance 1.4 | Sample from a list | LLM Generation Mechanics | simulator-gpu | 2 (Python) |

#### Chapter 2: The Natural Logarithm

By the end you can take the natural logarithm of numbers above one, of one itself and of numbers between zero and one, say which give negative results, and undo each with exp, then take the logarithms of a million numbers on the simulated GPU, say what it gives for zero and negative numbers, and compare from the launch records of your run how many instructions each wave ran for a logarithm and for an add.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 112 | maths-change-and-chance 2.1 | Meet the logarithm | LLM Generation Mechanics | simulator-gpu | 1 (Python) |

### 7. Maths: Averages and Plots (`maths-averages-and-plots`)

You learn to combine probabilities over steps, to average over many trials, to measure how much repeated runs differ, and to plot and compare curves, doing each also for up to a million cases on the simulated GPU and reading what the work became there: the GPU memory it took and the kernels it launched (a foundation course, not maths credit). Lessons 113 to 118.

#### Chapter 1: Sequence Probability, Averages, Spread and Plots

By the end you can find the probability of a sequence of steps by multiplying step probabilities, also for a million sequences on the simulated GPU, predicting the bytes the step table and the scores take, and say which of two sentences a table of next-word probabilities makes more likely, scoring 65,536 sentences on the GPU in two kernels, a look-up and a product; compute an expected value and check it against the average of many samples, averaging a million samples on the GPU in one mean reduction; compute the variance and standard deviation of several runs, also for a million groups on the GPU, comparing the launches of the step-by-step way with PyTorch's one-launch variance; and draw one or two curves as a labelled line plot saved to a file, plotting the workgroups of your GPU adds against their size and reporting where two curves, among them a float32 GPU running total made by a scan kernel and the exact one, first differ by more than a set amount; and put a 95% confidence interval around the mean of a few runs with the sample standard deviation, the standard error and a t value, and count on a million simulated experiments on the GPU how often it holds the true mean.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 113 | maths-averages-and-plots 1.1 | Multiply step probabilities | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 114 | maths-averages-and-plots 1.2 | Average over many trials | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 115 | maths-averages-and-plots 1.3 | Measure run-to-run spread | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 116 | maths-averages-and-plots 1.4 | Plot a curve | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 117 | maths-averages-and-plots 1.5 | Compare two curves | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 118 | maths-averages-and-plots 1.6 | Put an interval around a mean | LLM Generation Mechanics | simulator-gpu | 1 (Python) |

### 8. PyTorch: Shapes (`pytorch-shapes`)

You learn to read a tensor's shape, take parts of it, reduce it along a dimension, combine tensors of different shapes and count the bytes a tensor takes, all on the simulated GPU, checking each with the GPU memory counter or the launch records of the kernels it ran. Lessons 119 to 123.

#### Chapter 1: Shapes, Dtypes and Sums Along Dimensions

By the end you can read a GPU tensor's shape, dtype and device, predict the shape and dtype of a new tensor and check the prediction against one made on the simulated GPU and against the type in the name of its addition kernel, sum and average a GPU tensor along one dimension, and work out from a sum's launch record how many numbers each of its work-items adds up.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 119 | pytorch-shapes 1.1 | Read shapes and dtypes | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 120 | pytorch-shapes 1.2 | Reduce along dimensions | LLM Generation Mechanics | simulator-gpu | 1 (Python) |

#### Chapter 2: Indexing and Slicing Tensors

By the end you can select single values, rows, columns and ranges from a tensor on the simulated GPU, counting from the end where needed, and show with the GPU memory counter that a row or a range is a view taking no new memory while a copied row range or column takes the bytes you predict.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 121 | pytorch-shapes 2.1 | Index and slice | LLM Generation Mechanics | simulator-gpu | 2 (Python) |

#### Chapter 3: Broadcasting and Tensor Bytes

By the end you can add GPU tensors of different shapes, predict how many elements a broadcast result has and read from its launch records that its work follows the result's size and from the peak memory counter that it holds the result, predict the shape of a broadcast result or the dimension at which two shapes clash and the GPU memory the result takes, checking each on the GPU, and compute how many bytes a tensor uses from its shape and dtype and compare that with the GPU memory it really takes.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 122 | pytorch-shapes 3.1 | Broadcast operations | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 123 | pytorch-shapes 3.2 | Count tensor bytes | KV Cache & GPU Memory Management | simulator-multi | 1 (Python) |

### 9. PyTorch: Computing With Tensors (`pytorch-computing-with-tensors`)

Every path starts with matrix products and softmax on the simulated GPU, read through the launch records of the kernels they start, and the kernel and post-training paths go on to batched products and gradients, a matrix product's two gradients worked out by hand among them, the post-training path to modules, losses and a complete GPU training loop that fine-tunes a small model for one step, checked against the CPU, the launch records and the GPU memory counter. Lessons 124 to 126.

#### Chapter 1: Matrix Products and Softmax

By the end you can multiply two matrices on the simulated GPU, predict the shape of the result, transpose a matrix to make a product fit, read from a launch record that a product is one matrix kernel, how many workgroups it became and at most how many of the GPU's 256 compute units they could occupy, predict from the matrix kernel's tile size how many workgroups a product needs, and turn a row or a batch of rows into probabilities that sum to one on the GPU, counting the kernels a hand-written softmax launches against PyTorch's own, seeing that PyTorch picks another softmax kernel for long rows and predicting the waves its short-row kernel runs.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 124 | pytorch-computing-with-tensors 1.1 | Multiply matrices | LLM Generation Mechanics | simulator-multi | 2 (Python) |
| 125 | pytorch-computing-with-tensors 1.2 | Compute softmax | LLM Generation Mechanics | simulator-gpu | 2 (Python) |

#### Chapter 2: Activation Functions

By the end you can apply an activation function to every element of a GPU tensor, count from the launch records the kernels a hand-written SiLU launches against PyTorch's one, and predict the workgroups an elementwise kernel needs for n numbers.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 126 | pytorch-computing-with-tensors 2.1 | Apply activations | LLM Generation Mechanics | simulator-gpu | 1 (Python) |

### 10. First Engine Runs (`first-engine-runs`)

You generate text with an inference engine on the simulated GPU, load it from your own script, learn the limits its context length and GPU memory set, compute latency figures from recorded timestamps, and read from the simulator's launch records, the GPU memory counter and the engine's step report the GPU work and memory behind the tokens; the latency-percentile labs, the chat-trimming lab and the wrong-path load run on the CPU. Lessons 134 to 147.

#### Chapter 1: Generate, Load an Engine and Stream

By the end you can run a script that generates text with vLLM, an inference engine, on the simulated GPU, write your own script that loads the engine, prints its reply to a prompt and shows in the startup log the memory the engine set aside before any prompt, and print each token the tiny model on the simulated GPU generates as soon as it is chosen and show from the simulator's launch records that each piece's forward pass ran before it arrived.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 134 | first-engine-runs 1.1 | Generate with an engine | Engine Setup & Configuration | simulator-gpu | 1 (terminal) |
| 135 | first-engine-runs 1.2 | Load the engine in Python | Engine Setup & Configuration | simulator-gpu | 2 (Python) |
| 136 | first-engine-runs 1.3 | Stream tokens out | LLM Generation Mechanics | simulator-gpu | 1 (Python) |

#### Chapter 2: Engine Limits and the Step Report

By the end you can check that a prompt fits a context window, predict the GPU memory a window of tokens takes as KV cache and check it with the GPU memory counter, trim a chat to fit, find the model path, weight dtype, context length and memory figures in vLLM's startup log, set a maximum context length and see long prompts refused and replies cut, set the engine's share of GPU memory and predict the GiB it asks for from the GPU's total memory read from PyTorch, read from the step report how many requests ran and waited at each engine step, and find from a failed load's error message the setting to change.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 137 | first-engine-runs 2.1 | Count prompt tokens | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 138 | first-engine-runs 2.2 | Read the startup log | Engine Setup & Configuration | simulator-gpu | 1 (Python) |
| 139 | first-engine-runs 2.3 | Limit context length | Engine Setup & Configuration | simulator-gpu | 2 (Python) |
| 140 | first-engine-runs 2.4 | Budget GPU memory | Engine Setup & Configuration | simulator-multi | 2 (Python) |
| 141 | first-engine-runs 2.5 | Read the step report | Engine Setup & Configuration | simulator-gpu | 2 (Python) |
| 142 | first-engine-runs 2.6 | Debug failed loads | Engine Setup & Configuration | simulator-gpu | 3 (Python) |

#### Chapter 3: Latency Figures and Tokens per Step

By the end you can compute time to first token, average time per token, the median and the 99th percentile from timestamps you are given or record yourself around a token stream on the simulated GPU, read from the simulator's launch records the work-items, waves and wave instructions of a pass over a whole prompt against a one-token pass and the compute units a one-token pass's matrix products could occupy, and count from the step report the engine steps a run took and the tokens each step produced.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 143 | first-engine-runs 3.1 | Measure time to first token | Serving Metrics & Counted Work | simulator-gpu | 2 (Python) |
| 144 | first-engine-runs 3.2 | Read a launch's work-items, waves and workgroups | GPU Execution Analysis | simulator-gpu | 1 (Python) |
| 145 | first-engine-runs 3.3 | Measure time per token | Serving Metrics & Counted Work | simulator-gpu | 1 (Python) |
| 146 | first-engine-runs 3.4 | Compute latency percentiles | Serving Metrics & Counted Work | pod-only | 2 (Python) |
| 147 | first-engine-runs 3.5 | Count tokens per step | Serving Metrics & Counted Work | simulator-gpu | 2 (Python) |

### 11. The ROCm Stack (`rocm-stack`)

You learn what ROCm is made of and which log lines each of its layers writes, how the lab's simulated GPU runs a GPU kernel and reports what it executed, how to check that installed versions fit together, and how to list a machine's GPUs with their compute units, waves and memory. Lessons 148 to 154.

#### Chapter 1: The ROCm Stack and the Simulator

By the end you can read from an error which ROCm library a GPU program could not find and see that only a program that finds it reaches the HIP runtime's log, find the files behind the HIP and ROCr layers, show that a program runs on the simulated GPU with no driver device file because the simulator stands in its place and pick each layer's lines out of a launch log, pick the four steps of a kernel launch out of the launch log and count the launches, show that the lab GPU is the simulator simulator from the message a program gives without it and start a private one, read a kernel's record in the instruction-mix report, its total and its instruction classes, and predict how its instruction count grows with the work.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 148 | rocm-stack 1.1 | Say what ROCm is | ROCm Platform on the Simulated GPU | simulator-gpu | 1 (terminal) |
| 149 | rocm-stack 1.2 | Map the stack layers | ROCm Platform on the Simulated GPU | simulator-gpu | 1 (terminal) |
| 150 | rocm-stack 1.3 | Trace a kernel launch | ROCm Platform on the Simulated GPU | simulator-gpu | 1 (terminal) |
| 151 | rocm-stack 1.4 | Run with and without the simulator | ROCm Platform on the Simulated GPU | simulator-gpu | 1 (terminal) |
| 152 | rocm-stack 1.5 | Read instruction mixes | GPU Execution Analysis | simulator-gpu | 2 (Python) |

#### Chapter 2: ROCm Libraries and CUDA Names

By the end you can find where each of the four core ROCm libraries is installed on the lab machine, or that it is not, look up its job in one plain line, see which of them a matrix product on the simulated GPU loads and that its launch record is a Cijk_ matrix kernel from hipBLASLt, tell them from Quark, a separate AMD tool, write a function that turns a CUDA tool or library name into its ROCm name, and check on the lab machine that the translated GPU-choosing variable changes how many simulated GPUs PyTorch sees, which translated tools are installed, and that CUDA's warp_size is the 64-lane wave.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 153 | rocm-stack 2.1 | Name the core libraries | ROCm Platform on the Simulated GPU | simulator-gpu | 1 (terminal) |
| 154 | rocm-stack 2.2 | Translate CUDA terms | ROCm Platform on the Simulated GPU | simulator-gpu | 1 (Python) |

### 12. LLM Inference Mechanics (`llm-inference-mechanics`)

You open up text generation on the simulated GPU, starting with how the next token is chosen and going on, as far as your path needs, to what one model layer computes (rotary positions, SwiGLU, residuals and norms, a whole mixture-of-experts layer), why keys and values are cached and how a sliding window bounds them, how an engine batches requests, reuses, offloads and routes prefixes, what 8-bit and lower-bit weights cost in accuracy and memory, and how speculative decoding drafts and verifies tokens, with every lab running your code on the simulated GPU and making you check something true about how it ran: the GPU memory each piece takes against your own prediction, which launches change with a setting and which do not, how many workgroups and compute units a product or a softmax could occupy, the CPU's waits for the GPU, and the engine's steps, KV blocks and cached tokens. Lessons 155 to 203.

#### Chapter 1: Temperature and Sampling

By the end you can divide logits by a temperature and apply softmax on the simulated GPU to flatten or sharpen the probabilities, show from the launch records of your softmax that the temperature changes the numbers and not the GPU work, and build a sampled reply token by token from probabilities computed on the GPU and drawn on the CPU from a seeded generator, one CPU wait per token, that repeats with the same seed and changes with another.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 155 | llm-inference-mechanics 1.1 | Sharpen with temperature | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 156 | llm-inference-mechanics 1.2 | Sample a token | LLM Generation Mechanics | simulator-gpu | 1 (Python) |

#### Chapter 2: Top-k Filtering

By the end you can keep only the k most likely tokens of a probability row on the simulated GPU before sampling one, predict and measure that the filtered row takes the full row's GPU memory, and show with seeded draws and launch records what k = 1 and k equal to the vocabulary size change and what they do not.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 157 | llm-inference-mechanics 2.1 | Filter with top-k | LLM Generation Mechanics | simulator-gpu | 2 (Python) |

#### Chapter 3: Top-p and Sampling on the Engine

By the end you can filter tokens with top-p on the simulated GPU and see the chain of GPU kernels your filter launches, count the tokens it keeps as p rises with one CPU wait for the GPU, and set temperature, top-k and top-p on the engine and show what each does to its replies and that none of them changes the engine's steps.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 158 | llm-inference-mechanics 3.1 | Filter with top-p | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 159 | llm-inference-mechanics 3.2 | Set sampling on the engine | Engine Setup & Configuration | simulator-gpu | 2 (Python) |

#### Chapter 4: Logprobs and Perplexity

By the end you can report the log probability of each generated token with log-softmax on the simulated GPU, see that the log-softmax over a reply's rows is one launch, and compute a short text's perplexity from the logprobs of one forward pass on the GPU, which launches the model's matrix products once, bringing two texts' perplexities back with one wait.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 160 | llm-inference-mechanics 4.1 | Read token logprobs | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 161 | llm-inference-mechanics 4.2 | Compute perplexity | Quantization & Accuracy Verification | simulator-gpu | 2 (Python) |

#### Chapter 5: Embeddings and Attention

By the end you can read token IDs' rows from a model file's embedding table on the simulated GPU and check with the GPU memory counter the bytes the table and a prompt's embeddings take, show that one forward pass on the GPU returns logits for every prompt position and holds the whole grid in GPU memory, and compute attention on GPU tensors: score earlier tokens with dot products of query and key vectors, predicting the compute units the scores product could occupy and checking them in its launch record, turn the scores into weights with a softmax that is one workgroup however long the row, average the value vectors, predict and measure how the memory of the attention weights grows with the context, and rotate queries and keys by their positions so that a score depends only on how far apart two tokens are, counting the launches the rotation adds.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 162 | llm-inference-mechanics 5.1 | Look up token embeddings | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 163 | llm-inference-mechanics 5.2 | Read logits per position | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 164 | llm-inference-mechanics 5.3 | Compute attention scores | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 165 | llm-inference-mechanics 5.4 | Mix values by attention | LLM Generation Mechanics | simulator-multi | 3 (Python) |
| 166 | llm-inference-mechanics 5.5 | Rotate queries and keys (RoPE) | LLM Generation Mechanics | simulator-gpu | 2 (Python) |

#### Chapter 6: Inside a Layer and the KV Cache

By the end you can compute the parts of one layer on the simulated GPU, which are attention with a causal mask and several heads, a SwiGLU feed-forward block, and a router that sends each token to two of eight such blocks with outputs weighted by the gate scores beside a shared block, and count from launch records what masking, batching the heads, routing and batching the tokens change in the work the GPU launches and how many workgroups each feed-forward step became; keep keys and values in a KV cache of GPU tensors set aside in advance so that each new step computes one token, checking its memory with the GPU memory counter and the saved work in the launch records; store the cache in fixed-size blocks of one GPU pool tracked by a block table, measuring the memory the unused slots waste; follow one token through a whole layer, norms and residual adds included, against the model's own layer; and run a whole mixture-of-experts layer with its router scores, expert load, capacity and load-balancing loss, and the expert kernels an engine launches for it.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 167 | llm-inference-mechanics 6.1 | Mask future tokens | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 168 | llm-inference-mechanics 6.2 | Split attention into heads | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 169 | llm-inference-mechanics 6.3 | Open a feed-forward block | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 170 | llm-inference-mechanics 6.4 | Route tokens to experts | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 171 | llm-inference-mechanics 6.5 | Cache keys and values | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |
| 172 | llm-inference-mechanics 6.6 | Store the cache in blocks | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |
| 173 | llm-inference-mechanics 6.7 | Follow one token through a layer | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 174 | llm-inference-mechanics 6.8 | Run a whole MoE layer | LLM Generation Mechanics | simulator-gpu | 2 (Python) |

#### Chapter 7: KV Cache Size, Prefill and Batching

By the end you can compute the KV cache bytes one token needs from a model's config and the tokens and requests a memory holds, check KV caches you make on the simulated GPU against those bytes with the GPU memory counter, predict from the tokens each pass processes which passes run matrix products of the same launch shape, see a padded batch's waste as GPU work, write a continuous-batching engine scheduler and see padding and finished requests as workgroups in launch records, find from the step report when requests join and leave the engine's batch and which saved schedule predicts the order they leave, bound the KV cache with a sliding window, in your own ring buffer and in the engine's block count, and count the FLOPs and bytes of a prefill and a decode pass and of a scheduler's batching and chunking choices to place each on a roofline.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 175 | llm-inference-mechanics 7.1 | Size a KV cache | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |
| 176 | llm-inference-mechanics 7.2 | Read the tile padding of prefill and decode products | GPU Execution Analysis | simulator-gpu | 1 (Python) |
| 177 | llm-inference-mechanics 7.3 | Batch fixed groups | Scheduling & Runtime Internals | simulator-gpu | 2 (Python) |
| 178 | llm-inference-mechanics 7.4 | Write the engine scheduler | Scheduling & Runtime Internals | simulator-gpu | 2 (Python) |
| 179 | llm-inference-mechanics 7.5 | Watch the engine batch | Scheduling & Runtime Internals | simulator-gpu | 2 (Python) |
| 180 | llm-inference-mechanics 7.6 | Keep a sliding window | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |
| 181 | llm-inference-mechanics 7.7 | Find what bounds prefill and decode | GPU Execution Analysis | simulator-gpu | 1 (Python) |
| 182 | llm-inference-mechanics 7.8 | Place a scheduler's choices on the roofline | GPU Execution Analysis | pod-only | 1 (Python) |

#### Chapter 8: Prefix Sharing and Eviction

By the end you can store token lists in a prefix tree so shared beginnings are kept once, simulate reusing cached blocks for prompts that start alike and removing the least recently used prefixes when memory runs out, check on the simulated GPU with the GPU memory counter and the peak memory counter the KV memory sharing saves and eviction frees, see the prefill a chat saves as fewer work-items in launch records, read from the engine's cached-token count how many prompt tokens it reused, keep part of the weights and the KV cache in CPU memory and read what the engine moved there, work out when a disk tier pays from stated transfer and compute rates, and route requests to the worker that already caches their prefix.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 183 | llm-inference-mechanics 8.1 | Build a prefix tree | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |
| 184 | llm-inference-mechanics 8.2 | Share common prefixes | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |
| 185 | llm-inference-mechanics 8.3 | Evict when memory is full | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |
| 186 | llm-inference-mechanics 8.4 | See a prefix reused | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |
| 187 | llm-inference-mechanics 8.5 | Offload KV and weights to CPU memory | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |
| 188 | llm-inference-mechanics 8.6 | Decide when a disk tier pays | KV Cache & GPU Memory Management | pod-only | 1 (Python) |
| 189 | llm-inference-mechanics 8.7 | Route requests by cached prefix | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |

#### Chapter 9: Quantize a Model to 8 Bits and Below

By the end you can quantize a list of numbers and the linear weights of a tiny model to 8-bit whole numbers with one scale per tensor or per row on the simulated GPU and convert them back, predict and check with the GPU memory counter what 8-bit copies save against float32 and BF16 and that a fake-quantized copy saves nothing, measure the error per number, per tensor and per layer and see in launch records that the error is a few launches and that the copy runs the same work, rotate a weight before 4-bit quantization to tame an outlier channel, judge the copy by how often its top token changes, by its perplexity against a pass threshold read with one CPU wait, and by how many of its replies from the engine match the original model's, predict and check the peak memory of quantizing while loading and the bytes tensor-parallel shards change, and choose a precision per layer under a byte budget, checked on the output and in the engine's kernel table.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 190 | llm-inference-mechanics 9.1 | Quantize with a scale | Quantization & Accuracy Verification | simulator-gpu | 2 (Python) |
| 191 | llm-inference-mechanics 9.2 | Measure quantization error | Quantization & Accuracy Verification | simulator-gpu | 1 (Python) |
| 192 | llm-inference-mechanics 9.3 | Check output drift | Quantization & Accuracy Verification | simulator-multi | 1 (Python) |
| 193 | llm-inference-mechanics 9.4 | Quantize a tiny model | Quantization & Accuracy Verification | simulator-multi | 2 (Python) |
| 194 | llm-inference-mechanics 9.5 | Measure layer error | Quantization & Accuracy Verification | simulator-multi | 3 (Python) |
| 195 | llm-inference-mechanics 9.6 | Check perplexity | Quantization & Accuracy Verification | simulator-multi | 1 (Python) |
| 196 | llm-inference-mechanics 9.7 | Run the dequantized copy | Quantization & Accuracy Verification | simulator-gpu | 1 (Python) |
| 197 | llm-inference-mechanics 9.8 | Quantize while loading | Quantization & Accuracy Verification | simulator-gpu | 2 (Python) |
| 198 | llm-inference-mechanics 9.9 | Choose a precision per layer | Quantization & Accuracy Verification | simulator-gpu | 1 (Python) |
| 199 | llm-inference-mechanics 9.10 | Run a mixed-precision checkpoint | Quantization & Accuracy Verification | simulator-gpu | 1 (Python) |

#### Chapter 10: Speculative Decoding

By the end you can let a small draft model propose several tokens and check them in one pass of the full model on the simulated GPU, keeping the reply exactly what the full model alone would give in fewer full-model passes; apply the acceptance rule of sampled drafting and predict the tokens each draft round yields; turn on n-gram drafting in the engine and read its drafted and accepted tokens; and build the attention mask that checks a whole tree of drafts in one pass, knowing where drafts come from in today's engines.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 200 | llm-inference-mechanics 10.1 | Draft and verify by hand | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 201 | llm-inference-mechanics 10.2 | Accept drafts by probability | LLM Generation Mechanics | simulator-gpu | 2 (Python) |
| 202 | llm-inference-mechanics 10.3 | Draft with n-grams in the engine | LLM Generation Mechanics | simulator-gpu | 1 (Python) |
| 203 | llm-inference-mechanics 10.4 | Verify a tree of drafts | LLM Generation Mechanics | simulator-gpu | 2 (Python) |

### 13. Developer Tools (`developer-tools`)

Three separate toolkits that a path takes as it needs them, each practised on GPU work: sharing a small GPU project with Git and seeing a branch change what runs on the simulated GPU, pausing and searching PyTorch and GPU-kernel code whose tensors, memory and launches live on the simulated GPU, and starting GPU programs as second processes whose launch records and exit codes you read. Lessons 204 to 213.

#### Chapter 1: Clone, Branch and Push With Git

By the end you can copy a small GPU project's Git repository to your lab machine, list its folders and run its program on the simulated GPU, counting its addition's launch record, fix a setting on a new branch so that the program's result is held on the GPU while main still runs on the CPU, show what a branch holds that main does not and that its larger setting makes the GPU's addition run as more workgroups, and record the lab's GPUs with their identifiers on a branch, push it to a remote and read the report there.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 204 | developer-tools 1.1 | Clone a public repository | Regression Testing, CI & Contribution | simulator-gpu | 1 (terminal) |
| 205 | developer-tools 1.2 | Work on a branch | Regression Testing, CI & Contribution | simulator-gpu | 2 (terminal) |
| 206 | developer-tools 1.3 | Push a branch | Regression Testing, CI & Contribution | simulator-multi | 1 (terminal) |

#### Chapter 2: Debugging and Searching Code

By the end you can pause a PyTorch program whose tensors live on the simulated GPU at a chosen line with a debugger and print a value, its device and the GPU memory counter, step through a function watching a GPU value and the counter change, find and repair the line where a GPU script's value first goes wrong and check a repaired GPU computation against the CPU and in its launch record, use a search tool to find every use of a name in a folder of GPU sources (and match a kernel's launch lines to its launch records), narrow the search to the definition and run it to see from the counter whether its result went to the GPU, and find the file in installed PyTorch that defines a class and use it to place a tensor on the second simulated GPU, confirmed by its identifier.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 207 | developer-tools 2.1 | Pause a Python program | Terminal, Linux & Developer Tools | simulator-gpu | 1 (terminal) |
| 208 | developer-tools 2.2 | Inspect variables | Terminal, Linux & Developer Tools | simulator-gpu | 1 (terminal) |
| 209 | developer-tools 2.3 | Debug a small script | Terminal, Linux & Developer Tools | simulator-gpu | 2 (1 Python, 1 terminal) |
| 210 | developer-tools 2.4 | Find code by search | Terminal, Linux & Developer Tools | simulator-gpu | 2 (terminal) |
| 211 | developer-tools 2.5 | Search installed source | Terminal, Linux & Developer Tools | simulator-multi | 1 (terminal) |

#### Chapter 3: Subprocesses and Background Processes

By the end you can run a GPU program as a separate program with a time limit and read its output, its exit code and the launch records on its own standard error, tell a GPU program that failed, and the last line of its error output, from one that ran past its limit, and start a GPU worker that keeps running beside yours, check it is alive by its process id, stop it, and show that the next GPU program runs.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 212 | developer-tools 3.1 | Run code in a subprocess | Terminal, Linux & Developer Tools | simulator-multi | 2 (Python) |
| 213 | developer-tools 3.2 | Start a second process | Terminal, Linux & Developer Tools | simulator-multi | 1 (Python) |

### 14. C++ and GPU Kernels (`cpp-and-gpu-kernels`)

You learn enough C++ to compile and read small programs, building every one with hipcc and running its functions on the simulated GPU next to the CPU, write first GPU kernels in HIP C++, build C++ code that Python can call and that launches GPU kernels, and in every lab read how a launch ran from its launch records, the values its work-items stored, the kernel log or the HIP runtime's log. Lessons 214 to 233.

#### Chapter 1: First C++ Programs

By the end you can compile and run a one-file C++ program with g++ and a one-file GPU program with the GPU compiler and read its launch's workgroups from its launch record, print text and numbers and a report of a real launch whose work-item count comes from its launch record, write loops and branches and port a Python loop-and-if program to C++ on the CPU, then functions with typed parameters and return values that are built for the CPU and the GPU and give the CPU's results when the simulated GPU runs them once per work-item, predict the waves a launch needs and check it against the wave numbers the work-items stored, see that functions called inside a kernel add no launch, and find and correct the first compiler error, including one only the GPU build gives, reading from the launch records that the repaired kernels ran.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 214 | cpp-and-gpu-kernels 1.1 | Compile a C++ program | C++ & HIP Under the Engine | simulator-gpu | 1 (terminal) |
| 215 | cpp-and-gpu-kernels 1.2 | Print values | C++ & HIP Under the Engine | simulator-gpu | 1 (C++) |
| 216 | cpp-and-gpu-kernels 1.3 | Loop and branch | C++ & HIP Under the Engine | pod-only | 2 (C++) |
| 217 | cpp-and-gpu-kernels 1.4 | Read compiler errors | C++ & HIP Under the Engine | simulator-gpu | 2 (1 C++, 1 terminal) |
| 218 | cpp-and-gpu-kernels 1.5 | Split into functions | C++ & HIP Under the Engine | simulator-gpu | 1 (C++) |

#### Chapter 2: Types, Pointers and Arrays

By the end you can declare integer, floating-point and boolean variables, show which assignments inside a GPU kernel the compiler rejects and which instructions a type gives, report each basic type's size in bytes and match it to the width of the GPU's loads, store a variable's address in a pointer and find how many bytes apart the elements of an array lie, read and change variables through pointers and return a fallback value for a null pointer, and read and write fixed-size arrays in a loop without leaving their bounds, showing for each that the simulated GPU, running your functions once per work-item, gives the CPU's results, and reading from the launch records the loads and stores each wave runs.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 219 | cpp-and-gpu-kernels 2.1 | Declare typed variables | C++ & HIP Under the Engine | simulator-gpu | 2 (1 C++, 1 terminal) |
| 220 | cpp-and-gpu-kernels 2.2 | Size the basic types | C++ & HIP Under the Engine | simulator-gpu | 1 (C++) |
| 221 | cpp-and-gpu-kernels 2.3 | Take an address | C++ & HIP Under the Engine | pod-only | 1 (C++) |
| 222 | cpp-and-gpu-kernels 2.4 | Follow a pointer | C++ & HIP Under the Engine | simulator-gpu | 1 (C++) |
| 223 | cpp-and-gpu-kernels 2.5 | Index a raw array | C++ & HIP Under the Engine | simulator-gpu | 2 (C++) |

#### Chapter 3: First HIP Kernels

By the end you can compile a C++ program with hipcc and run it on the simulated GPU to print the GPU's name, the number of GPUs and the architecture it reports, copy an array to GPU memory and back unchanged, find both copies in the HIP runtime's log and see from its elements' addresses that its floats lie 4 bytes apart, write a HIP kernel that adds two arrays one element per thread, check it against the CPU and read its workgroups and waves from the launch records, guard a kernel whose array does not fill its last block and see the guarded store run only in the waves that hold an element, and rewrite a ten-line CUDA kernel as HIP and find its launch call in the runtime's log.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 224 | cpp-and-gpu-kernels 3.1 | Compile with hipcc | C++ & HIP Under the Engine | simulator-gpu | 1 (terminal) |
| 225 | cpp-and-gpu-kernels 3.2 | Copy data to the GPU | C++ & HIP Under the Engine | simulator-gpu | 1 (C++) |
| 226 | cpp-and-gpu-kernels 3.3 | Write a HIP kernel | C++ & HIP Under the Engine | simulator-multi | 2 (C++) |
| 227 | cpp-and-gpu-kernels 3.4 | Rewrite a CUDA kernel as HIP | C++ & HIP Under the Engine | simulator-gpu | 1 (C++) |

#### Chapter 5: Builds, CMake and Python Bindings

By the end you can build a GPU program from two source files and a shared header, by hand and with CMake, read the missing name out of a link error, start the program on the simulated GPU and read from its launch record the kernel the linked file brought and how many waves and workgroups its launch became, describe C++ functions to Python with pybind11, build a binding whose function launches a kernel, import it in Python and read from the launch record the launch a Python call made, and follow one AITER call from its Python function to its C++ binding and the HIP source file behind it and find that file's kernel among the kernels the GPU runtime's launch log shows the call launched.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 228 | cpp-and-gpu-kernels 5.1 | Link two files | C++ & HIP Under the Engine | simulator-gpu | 1 (terminal) |
| 229 | cpp-and-gpu-kernels 5.2 | Split headers from sources | C++ & HIP Under the Engine | simulator-gpu | 2 (1 C++, 1 terminal) |
| 230 | cpp-and-gpu-kernels 5.3 | Build with CMake | C++ & HIP Under the Engine | simulator-gpu | 1 (terminal) |
| 231 | cpp-and-gpu-kernels 5.4 | Wrap a function with pybind11 | C++ & HIP Under the Engine | simulator-gpu | 1 (C++) |
| 232 | cpp-and-gpu-kernels 5.5 | Build an extension module | C++ & HIP Under the Engine | simulator-gpu | 1 (terminal) |
| 233 | cpp-and-gpu-kernels 5.6 | Follow a call into C++ | C++ & HIP Under the Engine | simulator-gpu | 1 (terminal) |

### 15. PyTorch: Dtypes and Devices (`pytorch-dtypes-and-devices`)

Chapters a path takes as it needs them: how a tensor's shape and number format change its memory and accuracy and how to check a GPU result against the CPU, how strides and floating-point formats are laid out, and how to see when a program waits for the GPU and how much GPU memory it holds, each checked on the simulated GPU with its memory counter, launch records or a wait counter. Lessons 234 to 237.

#### Chapter 3: Hidden Syncs and GPU Memory Counters

By the end you can mark the lines of a program that force PyTorch to wait for the GPU, confirm each with a wait counter that records the line of every read-back to the CPU and write a version that keeps such counts on the GPU, read how much GPU memory PyTorch has allocated, how much it holds in reserve and how much one new tensor adds, and copy tensors to the GPU from pageable and pinned memory, telling the two apart and showing that the copy engines, not kernels, move them.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 234 | pytorch-dtypes-and-devices 3.1 | Spot hidden syncs | GPU Execution Analysis | simulator-multi | 1 (Python) |
| 235 | pytorch-dtypes-and-devices 3.2 | Read allocator counters | GPU Execution Analysis | simulator-gpu | 1 (Python) |
| 236 | pytorch-dtypes-and-devices 3.3 | Copy to the GPU from pinned memory | GPU Execution Analysis | simulator-gpu | 1 (Python) |
| 237 | pytorch-dtypes-and-devices 3.4 | Find the copy engines | GPU Execution Analysis | simulator-gpu | 1 (Python) |

### 16. From Framework to GPU (`from-framework-to-gpu`)

You learn how ROCm's tools, projects and libraries are layered from PyTorch, vLLM and Triton down to the GPU, at the depth your path needs: the families, the main chain of libraries and what a running framework loads on every path, one call traced through the runtime to its kernel, the library behind each kernel and the points where tools attach on the inference and kernel paths, the compile paths to a gfx950 code object and hipBLASLt's own dependencies on the kernel path, and the CUDA names of GPU hardware and tools with their AMD counterparts on the kernel path. Lessons 238 to 246.

#### Chapter 1: Families, the Main Chain and What a Framework Loads

By the end you can say in plain words what ROCm, HIP and ROCr are, find how ROCm is installed on the lab image and which ROCm packages PyTorch requires, follow the main chain of libraries from PyTorch's GPU library through hipBLASLt, HIP and ROCr to the driver interface, show that importing PyTorch loads every math library while kernel files arrive only when a matrix product of each dtype first runs on the simulated GPU, and sort ROCm's components into eight families and find each one's file or show that it is absent.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 238 | from-framework-to-gpu 1.1 | Find how ROCm is installed | ROCm Platform on the Simulated GPU | simulator-multi | 1 (Python) |
| 239 | from-framework-to-gpu 1.2 | Follow the main chain to the GPU | ROCm Platform on the Simulated GPU | pod-only | 1 (Python) |
| 240 | from-framework-to-gpu 1.3 | See what a running framework loads | ROCm Platform on the Simulated GPU | simulator-multi | 1 (Python) |
| 241 | from-framework-to-gpu 1.4 | Map the ROCm families | ROCm Platform on the Simulated GPU | pod-only | 1 (Python) |

#### Chapter 2: The Runtime Path From a Call to a Kernel

By the end you can follow one float32 matrix product through hipBLASLt's and the HIP runtime's logs to the code-object files it opens, the Cijk_ kernel it finds and its launch, and switch it to rocBLAS, name the library or framework that produced each kernel of a PyTorch program and of a vLLM engine and prove it from that library's own files, count what the engine loads at each step, show where the simulator, rocminfo and the profiler hooks attach to the stack and which tools (amd-smi, rocm-smi, rocprofv3) need a real GPU, show how Triton, AITER and MoRI keep compiled kernels in caches keyed by architecture and versions and what a cache pointed at the wrong folder does, and replay a TunableOp tuning file that changes the kernel a matrix product runs.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 242 | from-framework-to-gpu 2.1 | Trace one call from PyTorch to a kernel | ROCm Platform on the Simulated GPU | simulator-gpu | 2 (Python) |
| 243 | from-framework-to-gpu 2.2 | Name the library behind each kernel | ROCm Platform on the Simulated GPU | simulator-gpu | 3 (Python) |
| 244 | from-framework-to-gpu 2.3 | Find where the tools attach | ROCm Platform on the Simulated GPU | simulator-multi | 1 (Python) |
| 245 | from-framework-to-gpu 2.4 | Ship compiled-kernel caches | ROCm Platform on the Simulated GPU | simulator-multi | 2 (Python) |
| 246 | from-framework-to-gpu 2.5 | Replay a TunableOp tuning file | ROCm Platform on the Simulated GPU | simulator-gpu | 1 (Python) |

### 17. Inference Engine Internals (`inference-engine-internals`)

You work inside the vLLM engine: configure it and read from launch records what its 16-bit setting changes on the GPU, serve FP8 and 4-bit weights and an FP8 KV cache and prove at start-up that each is active, read, test and extend its source, follow and simulate its scheduler and run its steps as GPU work, count the GPU work of one decode step and see its attention backend, graphs and AITER kernels, constrain its output, serve adapters and read its metrics, and prepare a small change as a pull request, with most labs on the simulated GPU and the labs that read source, lint a file or use git on the CPU. Lessons 247 to 295.

#### Chapter 1: Engine Settings, KV Blocks, Quantized Weights and Source

By the end you can load vLLM with 16-bit weights and find where its startup log says so, split the memory it asks for into weights, activations, workspace and KV cache, store its KV cache in FP8 and read the bytes and blocks that gives, see from the simulator's launch records that a float16 matrix product runs a different kernel than a float32 one, cap the running requests and see the others wait in the step report, check the KV cache size the engine logs against your own bytes-per-token sum, read from the step report how KV blocks are used and predict the peak for two requests, see a request paused and redone when the cache is too small and predict when that happens, find the scheduler and the model runner in vLLM's source and count from a saved device report the GPUs and compute units the runner has, and find the functions that do the same three jobs in the source of SGLang, a second engine. You can also quantize weights to FP8 and to 4 bits with AMD's Quark (plain rounding, AWQ and GPTQ) and load the checkpoints in the engine, reading the kernels and bytes they bring.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 247 | inference-engine-internals 1.1 | Start with a dtype | Engine Setup & Configuration | simulator-multi | 2 (Python) |
| 248 | inference-engine-internals 1.2 | Cap running requests | Engine Setup & Configuration | simulator-gpu | 1 (Python) |
| 249 | inference-engine-internals 1.3 | Confirm the KV cache size | KV Cache & GPU Memory Management | simulator-gpu | 1 (Python) |
| 250 | inference-engine-internals 1.4 | Find the scheduler | Scheduling & Runtime Internals | pod-only | 1 (terminal) |
| 251 | inference-engine-internals 1.5 | Watch KV blocks | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |
| 252 | inference-engine-internals 1.6 | Preempt by recompute | Scheduling & Runtime Internals | simulator-gpu | 2 (Python) |
| 253 | inference-engine-internals 1.7 | Find the model runner | Scheduling & Runtime Internals | pod-only | 1 (terminal) |
| 254 | inference-engine-internals 1.8 | Compare SGLang with vLLM | Scheduling & Runtime Internals | pod-only | 1 (Python) |
| 255 | inference-engine-internals 1.9 | Store the KV cache in FP8 | Quantization & Accuracy Verification | simulator-gpu | 1 (Python) |
| 256 | inference-engine-internals 1.10 | Quantize weights to FP8 with Quark | Quantization & Accuracy Verification | simulator-gpu | 2 (Python) |
| 257 | inference-engine-internals 1.11 | Load quantized checkpoints in the engine | Quantization & Accuracy Verification | simulator-gpu | 3 (Python) |
| 258 | inference-engine-internals 1.12 | Compare AWQ and GPTQ with plain rounding | Quantization & Accuracy Verification | pod-only | 2 (Python) |

#### Chapter 2: Work From a Source Copy

By the end you can make your own copy of vLLM's source that Python imports first and show from launch records that an edit to a copy moves work onto the simulated GPU, run unit tests against vLLM's block pool (one of them checking the GPU memory its blocks stand for) and find a failing test, its line and the GPU memory it measured, list the source files a prompt passes through from the generate call to the scheduler and the line in each that calls the next, add a log line to the scheduler and count it against the step report's GPU steps, build a before-and-after table of engine steps, generated tokens and peak KV blocks, predict the GPU memory those blocks hold, check it on the GPU and mark what changed or got worse, and change the model code the engine runs through its model registry instead of a fork.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 259 | inference-engine-internals 2.1 | Work from a source copy | Scheduling & Runtime Internals | simulator-gpu | 2 (terminal) |
| 260 | inference-engine-internals 2.2 | Run the unit tests | Regression Testing, CI & Contribution | simulator-gpu | 2 (terminal) |
| 261 | inference-engine-internals 2.3 | Find the request path | Scheduling & Runtime Internals | pod-only | 2 (terminal) |
| 262 | inference-engine-internals 2.4 | Add a log line | Scheduling & Runtime Internals | simulator-gpu | 1 (terminal) |
| 263 | inference-engine-internals 2.5 | Build a regression table | Serving Metrics & Counted Work | simulator-gpu | 2 (Python) |
| 264 | inference-engine-internals 2.6 | Change model code through the registry | Scheduling & Runtime Internals | simulator-gpu | 1 (Python) |

#### Chapter 3: Output Tests and the Block Pool

By the end you can test that the engine gives the same output when it reuses cached blocks and when it batches (greedy tokens, logprobs within a tolerance), compare token outputs with one comparison on the simulated GPU whose launches do not grow with the number of prompts, measure how much of a tolerance float16 storage uses by itself and the GPU memory it saves, show from launch records that batching changes a row's last digits only where the batch is a different launch, make sampled output repeat with a fixed seed, run a GPU check and test commands from a pipeline file and find the failing step in its log, write a block pool simulation with a free list and reference counts and predict the GPU memory of the KV cache its blocks stand for, show on vLLM's own block pool that a shared block adds no GPU memory, compare a saved simulation run with vLLM's block pool call by call, tell the engine's raw logprobs from its processed ones, and make a load prove at start-up that every optimization it asked for is active.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 265 | inference-engine-internals 3.1 | Match greedy outputs | Regression Testing, CI & Contribution | simulator-gpu | 2 (Python) |
| 266 | inference-engine-internals 3.2 | Compare logprobs | Regression Testing, CI & Contribution | simulator-gpu | 3 (Python) |
| 267 | inference-engine-internals 3.3 | Fix the random seed | Regression Testing, CI & Contribution | simulator-gpu | 1 (Python) |
| 268 | inference-engine-internals 3.4 | Test under batching | Regression Testing, CI & Contribution | simulator-gpu | 2 (Python) |
| 269 | inference-engine-internals 3.5 | Run tests from a pipeline | Regression Testing, CI & Contribution | simulator-gpu | 2 (terminal) |
| 270 | inference-engine-internals 3.6 | Simulate vLLM's block pool | KV Cache & GPU Memory Management | simulator-gpu | 2 (Python) |
| 271 | inference-engine-internals 3.7 | Test against vLLM | KV Cache & GPU Memory Management | simulator-gpu | 1 (Python) |
| 272 | inference-engine-internals 3.8 | Prove every optimization is active | Engine Setup & Configuration | simulator-gpu | 2 (Python) |

#### Chapter 4: The Scheduler Loop and CPU Waits

By the end you can find where each job starts in vLLM's schedule function, stop the engine there with the Python debugger and print the call chain and queue sizes, simulate choosing a batch under a token budget and run the chosen step as one matrix product on the simulated GPU, split a long prompt across steps and prefill it in chunks on the GPU with the same scores as one pass while its cache grows in GPU memory, simulate pausing the newest request when the cache is full and check that cache's bytes with the GPU memory counter, read from launch records how a step's rows (at two budgets, with and without chunks, and the tokens a pause makes the GPU compute again) become work-items, workgroups and waves, see the engine serve requests in priority order and cap the tokens of every step with chunked prefill, predict and cut the points in a decode step where the CPU waits for the GPU, and trade time to first token against time per output token with the token budget, judged by goodput against a stated SLO.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 273 | inference-engine-internals 4.1 | Read the scheduler loop | Scheduling & Runtime Internals | pod-only | 1 (terminal) |
| 274 | inference-engine-internals 4.2 | Step through a request | Scheduling & Runtime Internals | simulator-gpu | 1 (terminal) |
| 275 | inference-engine-internals 4.3 | Form a batch | Scheduling & Runtime Internals | simulator-gpu | 3 (Python) |
| 276 | inference-engine-internals 4.4 | Chunk a long prefill | Scheduling & Runtime Internals | simulator-gpu | 3 (Python) |
| 277 | inference-engine-internals 4.5 | Find where the CPU waits | GPU Execution Analysis | simulator-gpu | 2 (Python) |
| 278 | inference-engine-internals 4.6 | Preempt and recompute | Scheduling & Runtime Internals | simulator-multi | 2 (Python) |
| 279 | inference-engine-internals 4.7 | Trade first-token time against token time with a budget | Serving Metrics & Counted Work | simulator-gpu | 2 (Python) |

#### Chapter 5: One Decode Step on AMD

By the end you can find in two startup logs what the AITER switch changes and list the switches under it, count from the simulator's kernel log the GPU kernels one decode step launches and group them by name, work out how many of the GPU's compute units the most-launched kernel's largest launch could fill, report that step on one page: kernels, instruction mix, sync points and the GPU memory held, with the KV cache's share of it predicted, choose the engine's attention backend and name its kernels, capture a step as a graph and replay it with one launch call, load the engine with graph capture, and name AITER's decode kernels and the input layouts they need.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 280 | inference-engine-internals 5.1 | Enable AITER kernels | ROCm Platform on the Simulated GPU | simulator-gpu | 2 (Python) |
| 281 | inference-engine-internals 5.2 | Count kernel launches | GPU Execution Analysis | simulator-gpu | 2 (1 Python, 1 terminal) |
| 282 | inference-engine-internals 5.3 | Report one decode step | GPU Execution Analysis | simulator-gpu | 2 (Python) |
| 283 | inference-engine-internals 5.4 | Choose the attention backend | GPU Execution Analysis | simulator-gpu | 1 (Python) |
| 284 | inference-engine-internals 5.5 | Capture and replay a graph | GPU Execution Analysis | simulator-gpu | 2 (Python) |
| 285 | inference-engine-internals 5.6 | Run the engine with graph capture | GPU Execution Analysis | simulator-gpu | 1 (Python) |
| 286 | inference-engine-internals 5.7 | Name AITER's decode kernels | GPU Execution Analysis | simulator-gpu | 2 (Python) |

#### Chapter 6: Structured Output, Adapters and Metrics

By the end you can mask the tokens a grammar forbids, as a packed bitmask applied on the simulated GPU, and make the engine return replies that always parse while its bitmask kernel runs every step; serve two LoRA adapters and the base model in one batch and see different tokens per adapter from the adapter kernels; start the engine's server and read from its metrics the counters that repeat exactly, leaving the timings that do not; and limit abuse at serving time with a per-client token limit and input and output checks, counting what each rejects in a recorded request log.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 287 | inference-engine-internals 6.1 | Constrain output with a grammar | Engine Setup & Configuration | simulator-gpu | 2 (Python) |
| 288 | inference-engine-internals 6.2 | Serve two LoRA adapters | Engine Setup & Configuration | simulator-gpu | 1 (Python) |
| 289 | inference-engine-internals 6.3 | Read the server's metrics | Serving Metrics & Counted Work | simulator-gpu | 1 (Python) |
| 290 | inference-engine-internals 6.4 | Limit abuse at serving time | Serving Metrics & Counted Work | pod-only | 1 (Python) |

#### Chapter 7: From Fix to Pull Request

By the end you can find vLLM's lint command and sign-off rule and make a file pass the linter, fix a block pool bug that a failing unit test points to and add tests that catch it, one of them showing on the simulated GPU that a shared block's keys are no longer overwritten, add a unit test and an equivalence test that also compares the engine's token-producing steps to a pipeline file and run it until every step passes, write a pull request description with the test results, a counted-work table from real step reports and the predicted and checked GPU memory of the peak KV blocks, and commit the fix on a signed-off branch and push it to a practice remote.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 291 | inference-engine-internals 7.1 | Read the contribution rules | Regression Testing, CI & Contribution | pod-only | 2 (terminal) |
| 292 | inference-engine-internals 7.2 | Make a small fix | Regression Testing, CI & Contribution | simulator-gpu | 1 (Python) |
| 293 | inference-engine-internals 7.3 | Show before and after | Regression Testing, CI & Contribution | simulator-gpu | 1 (Python) |
| 294 | inference-engine-internals 7.4 | Add engine tests to CI | Regression Testing, CI & Contribution | simulator-gpu | 1 (terminal) |
| 295 | inference-engine-internals 7.5 | Prepare the pull request | Regression Testing, CI & Contribution | pod-only | 1 (terminal) |

### 18. Multi-GPU Communication (`multi-gpu-communication`)

You learn why the GPUs of one job must exchange data, build that exchange step by step on two simulated GPUs, from copies through the CPU that the launch records show to one-sided writes with MoRI and the collectives built from them, split one model layer and one attention computation across them, and, on the inference path, run prefill on one GPU and decode on the other. Lessons 296 to 328.

#### Chapter 1: Two GPUs, Ranks and All-Reduce

By the end you can place tensors on two GPUs and move one across by way of the CPU, seeing in the launch records that the moves are copies, list what each GPU must send the other in a split job and count its bytes, start a job as two ranks with mpirun with each rank on its own simulated GPU, told apart by identifier, sum a tensor split into one shard per rank, carry out an all-reduce by hand so that every rank holds the total on its own GPU while the GPUs only copy, count how often the CPU has to start one over many steps and predict each start as one more kernel launch in the simulator's launch records, and label each rank's GPU metrics by GPU identifier and rank so that two ranks' series never collide.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 296 | multi-gpu-communication 1.1 | Use two GPUs | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 297 | multi-gpu-communication 1.2 | See why GPUs talk | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 298 | multi-gpu-communication 1.3 | Number the ranks | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 299 | multi-gpu-communication 1.4 | Split work across GPUs | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 300 | multi-gpu-communication 1.5 | Sum with all-reduce | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 301 | multi-gpu-communication 1.6 | Count collectives per layer | Multi-GPU Model Splitting | simulator-gpu | 1 (Python) |
| 302 | multi-gpu-communication 1.7 | Label GPU metrics by GPU and rank | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |

#### Chapter 2: MoRI Communicators, Symmetric Memory and Barriers

By the end you can import MoRI, find the calls behind its three services and see a two-rank job on the simulated GPUs make them, set the environment it needs, join two ranks on two simulated GPUs through a communicator, allocate symmetric memory, register a window the other rank can reach and create the device communicator through which both ranks' launches of MoRI's put kernel reach the other rank's window, hold both ranks at a barrier, tell from the last log lines of a hung job which rank never reached the barrier, and make every rank choose its exchange path from a value all ranks agree on so that none waits for a put that never comes.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 303 | multi-gpu-communication 2.1 | Meet MoRI | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 304 | multi-gpu-communication 2.2 | Set MoRI's environment | Multi-GPU Model Splitting | simulator-multi | 1 (terminal) |
| 305 | multi-gpu-communication 2.3 | Create a CCO communicator | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 306 | multi-gpu-communication 2.4 | Allocate symmetric memory | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 307 | multi-gpu-communication 2.5 | Register a window | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 308 | multi-gpu-communication 2.6 | Create a device communicator | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 309 | multi-gpu-communication 2.7 | Synchronize with barriers | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 310 | multi-gpu-communication 2.8 | Find the stuck rank | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 311 | multi-gpu-communication 2.9 | Take the same path on every rank | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |

#### Chapter 3: One-Sided Writes and a MoRI All-Reduce

By the end you can have both ranks' GPUs write their rank numbers straight into the other rank's window, exchange halves of each rank's tensor through windows of symmetric memory, read back what the other rank wrote once a barrier shows the write has finished and see that an earlier read finds zeros, build an all-reduce from an exchange and a sum, and again from a reduce-scatter and an all-gather, whose total matches the sum computed on a single GPU, and name what you built as the field's standard collectives, as MPI and torch.distributed call them.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 312 | multi-gpu-communication 3.1 | Write one-sided | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 313 | multi-gpu-communication 3.2 | Exchange tensors all-to-all | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 314 | multi-gpu-communication 3.3 | Read back a peer's write | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 315 | multi-gpu-communication 3.4 | Build an all-reduce | Multi-GPU Model Splitting | simulator-multi | 2 (Python) |
| 316 | multi-gpu-communication 3.5 | Check against one GPU | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 317 | multi-gpu-communication 3.6 | Name the standard collectives | Multi-GPU Model Splitting | pod-only | 1 (Python) |

#### Chapter 4: Splitting a Layer Across Two GPUs

By the end you can send each token to the GPU that holds its expert, by way of the CPU and with MoRI's dispatch and combine, predict the tokens and bytes each GPU receives and how uneven the load is, move the split point of a weight matrix split across two GPUs and predict each GPU's part, show that the partial outputs of an input split must be added, not joined, while reading the products from the first GPU's launch records, chain both splits over a feed-forward block so that one sum is enough, replace that CPU sum with a supplied MoRI all-reduce that gives the same total on both ranks, and split attention over a long sequence across two GPUs, by re-sharding to heads or by passing key and value blocks and merging with log-sum-exp, matching one GPU.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 318 | multi-gpu-communication 4.1 | Dispatch tokens to experts across GPUs | Multi-GPU Model Splitting | simulator-multi | 2 (Python) |
| 319 | multi-gpu-communication 4.2 | Choose where to split a layer's outputs | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 320 | multi-gpu-communication 4.3 | Add the partial outputs of an input split | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 321 | multi-gpu-communication 4.4 | Run a block on two GPUs | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 322 | multi-gpu-communication 4.5 | Sum the halves with MoRI | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 323 | multi-gpu-communication 4.6 | Re-shard attention by heads | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 324 | multi-gpu-communication 4.7 | Pass key and value blocks around a ring | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |

#### Chapter 5: Prefill on One GPU, Decode on Another

By the end you can run a prompt's prefill on one simulated GPU, move its key-value cache to the second with MoRI and decode there with the same tokens as one GPU, predicting the bytes moved from the cache formula, move cache blocks into the decoding rank's own blocks through its block table so that they read back in token order, gather tensors of different sizes with a size header instead of padding and work out the padding a prefill rank and a decode rank waste together, and send only the blocks the decoding rank does not already hold and name what the production systems that do this add.

| No. | Lesson | Title | Skill group | LAB | Labs |
|---|---|---|---|---|---|
| 325 | multi-gpu-communication 5.1 | Split prefill and decode across GPUs | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 326 | multi-gpu-communication 5.2 | Move cache blocks through a block table | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 327 | multi-gpu-communication 5.3 | Gather tensors of different sizes | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |
| 328 | multi-gpu-communication 5.4 | Send only the blocks decode lacks | Multi-GPU Model Splitting | simulator-multi | 1 (Python) |

## 6. Totals

| Item | Count |
|---|---|
| Lessons | 328 |
| Labs | 490 (193 lessons with 1 lab, 108 with 2, 27 with 3) |
| Labs by kind | Python 406, C++ 17, terminal 67 |
| Lessons by lab tag | simulator-gpu 182, simulator-multi 66, pod-only 80 |
| Courses | 18 |
| Chapters | 68 |
| Lessons with a lab that loads the engine | 38 (51 labs) |
| First program on the simulated GPU | lesson 63 (linux-and-shell-on-a-gpu-machine 1.1) |
| First text generated with the engine | lesson 134 (first-engine-runs 1.1) |
| First engine load you write yourself | lesson 135 (first-engine-runs 1.2) |

Per course, in path order:

| Course | Chapters | Lessons | Path numbers | Labs | Labs: Python / C++ / terminal | Lessons: simulator-gpu / simulator-multi / pod-only | Lessons with an engine load |
|---|---|---|---|---|---|---|---|
| Python Essentials for Agent Builders | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 | 62 | 1 to 62 | 98 | 98 / 0 / 0 | 0 / 0 / 62 | 0 |
| Linux and Shell on a GPU Machine | 1, 2 | 20 | 63 to 82 | 29 | 6 / 0 / 23 | 11 / 8 / 1 | 0 |
| PyTorch: First Tensors | 1 | 4 | 83 to 86 | 4 | 4 / 0 / 0 | 3 / 1 / 0 | 0 |
| LLM Basics | 1, 2, 3, 4 | 20 | 87 to 133 | 31 | 31 / 0 / 0 | 19 / 1 / 0 | 0 |
| Maths: Bits and Matrices | 1, 2, 4 | 8 | 100 to 107 | 12 | 12 / 0 / 0 | 4 / 4 / 0 | 0 |
| Maths: Change and Chance | 1, 2 | 5 | 108 to 112 | 7 | 7 / 0 / 0 | 4 / 1 / 0 | 0 |
| Maths: Averages and Plots | 1 | 6 | 113 to 118 | 7 | 7 / 0 / 0 | 6 / 0 / 0 | 0 |
| PyTorch: Shapes | 1, 2, 3 | 5 | 119 to 123 | 8 | 8 / 0 / 0 | 4 / 1 / 0 | 0 |
| PyTorch: Computing With Tensors | 1, 2 | 3 | 124 to 126 | 5 | 5 / 0 / 0 | 2 / 1 / 0 | 0 |
| First Engine Runs | 1, 2, 3 | 14 | 134 to 147 | 24 | 23 / 0 / 1 | 12 / 1 / 1 | 7 |
| The ROCm Stack | 1, 2 | 7 | 148 to 154 | 8 | 3 / 0 / 5 | 7 / 0 / 0 | 0 |
| LLM Inference Mechanics | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 | 49 | 155 to 203 | 84 | 84 / 0 / 0 | 42 / 5 / 2 | 9 |
| Developer Tools | 1, 2, 3 | 10 | 204 to 213 | 14 | 4 / 0 / 10 | 6 / 4 / 0 | 0 |
| C++ and GPU Kernels | 1, 2, 3, 5 | 20 | 214 to 233 | 26 | 0 / 17 / 9 | 17 / 1 / 2 | 0 |
| PyTorch: Dtypes and Devices | 3 | 4 | 234 to 237 | 4 | 4 / 0 / 0 | 3 / 1 / 0 | 0 |
| From Framework to GPU | 1, 2 | 9 | 238 to 246 | 13 | 13 / 0 / 0 | 3 / 4 / 2 | 1 |
| Inference Engine Internals | 1, 2, 3, 4, 5, 6, 7 | 49 | 247 to 295 | 81 | 63 / 0 / 18 | 38 / 2 / 9 | 21 |
| Multi-GPU Communication | 1, 2, 3, 4, 5 | 33 | 296 to 328 | 35 | 34 / 0 / 1 | 1 / 31 / 1 | 0 |
| **Total** | 68 | 328 | 1 to 328 | 490 | 406 / 17 / 67 | 182 / 66 / 80 | 38 |

## 7. Still to verify on the lab image

Lab lines on this path marked `UNTESTED:` (20 labs in 17 lessons), each with the check owed before the lab is written:

| No. | Lab | Lesson title | Check owed |
|---|---|---|---|
| 70 | linux-and-shell-on-a-gpu-machine 1.8 lab 1 (loops-and-waits) | Repeat commands with loops | files/launch_size.sh and files/gpu_name.py on the lab image, and the timing of the wait step against the test's background writer |
| 71 | linux-and-shell-on-a-gpu-machine 1.9 lab 1 (read-launch-records) | Read JSON launch records with jq | jq in the bodha-amd-gpu-lab image, and that every instruction-mix record line on standard error is one JSON object starting with `{` that holds kernel_name and grid |
| 79 | linux-and-shell-on-a-gpu-machine 2.8 lab 1 (options-and-subprocess) | Run a script with options from Python | child Python processes started by the tests attaching to the simulated GPU beside the test's own process (developer-tools 3.1 lab 1 starts them the same way) |
| 80 | linux-and-shell-on-a-gpu-machine 2.9 lab 1 (regex-kernel-log) | Find text with Python regular expressions | files/kernel_log_b.txt (a second recording whose addresses differ) and logs.kernel_log on a Python GPU program under `rj-plugin logging |
| 81 | linux-and-shell-on-a-gpu-machine 2.10 lab 1 (functions-as-values) | Pass functions as values | gpu.sum_on with an empty list on the CPU (the total 0.0 case) |
| 82 | linux-and-shell-on-a-gpu-machine 2.11 lab 1 (lazy-gpu-chunks) | Write a generator | gpu.py's counter of sums (new for this lab) |
| 144 | first-engine-runs 3.2 lab 1 (prefill-against-decode-work) | Read a launch's work-items, waves and workgroups | the reduced TODO list has not run on the lab image |
| 165 | llm-inference-mechanics 5.4 lab 3 (scale-by-root-d) | Mix values by attention | the 15% bands for 4,096 draws on the simulator, to be confirmed on one run |
| 176 | llm-inference-mechanics 7.2 lab 1 (prefill-and-decode) | Read the tile padding of prefill and decode products | the rewritten TODOs and asserts have not run on the lab image |
| 177 | llm-inference-mechanics 7.3 lab 1 (padded-batch-work) | Batch fixed groups | the rewritten TODOs and asserts have not run on the lab image |
| 177 | llm-inference-mechanics 7.3 lab 2 (group-to-waste-less) | Batch fixed groups | the renumbered TODOs (group_waste now supplied) have not run on the lab image |
| 178 | llm-inference-mechanics 7.4 lab 2 (compare-with-static) | Write the engine scheduler | the rewritten TODOs and asserts have not run on the lab image |
| 181 | llm-inference-mechanics 7.7 lab 1 (prefill-decode-intensity) | Find what bounds prefill and decode | the weight-move growth of the memory counter on the lab image; the lab has not run on the lab image |
| 182 | llm-inference-mechanics 7.8 lab 1 (scheduler-intensity) | Place a scheduler's choices on the roofline | the lab has not run on the lab image |
| 200 | llm-inference-mechanics 10.1 lab 1 (draft-and-verify) | Draft and verify by hand | tiny_lm.CountingLM.model_dir in the lab image (it has not run in an image build yet) |
| 200 | llm-inference-mechanics 10.1 lab 2 (passes-per-token) | Draft and verify by hand | tiny_lm.CountingLM.model_dir in the lab image (it has not run in an image build yet) |
| 279 | inference-engine-internals 4.7 lab 1 (budget-steps) | Trade first-token time against token time with a budget | two engine loads in one attempt within the lab time limit; the scheduled_per_request rows at these two settings |
| 279 | inference-engine-internals 4.7 lab 2 (slo-from-records) | Trade first-token time against token time with a budget | the lab has not run on the lab image |
| 319 | multi-gpu-communication 4.2 lab 1 (uneven-split) | Choose where to split a layer's outputs | renumbered from lab 2; its own checks are unchanged and have not run on the lab image |
| 320 | multi-gpu-communication 4.3 lab 1 (join-is-wrong-here) | Add the partial outputs of an input split | renumbered from lab 2; its own checks are unchanged and have not run on the lab image |

Supplied files and models these labs assume. None is built yet; each has to be built and run once on the lab image before the labs that name it are written:

| Supplied | What it is | Lab lines on this path that name it | Lessons |
|---|---|---|---|
| The tiny model at `/opt/bodha/models/tiny-llama` (named directly) | a tiny random Llama model with its tokenizer files, to be placed in the lab image | 117 | 83 (path numbers 87 to 325) |
| `bodha_engine.py` | `load_engine(**settings)` builds the in-process engine on the tiny model with float16 weights and saves the startup log; every lab that names it also needs the tiny model | 16 | 14 (path numbers 247 to 294) |
| `step_report.py` | records one row per engine step: requests running and waiting, tokens produced, KV cache blocks used and free, requests paused | 9 | 7 (path numbers 248 to 294) |
| `tiny_lm.py` | a plain-PyTorch forward pass of the tiny model, on the CPU or the simulated GPU | 3 | 2 (path numbers 200 to 276) |
| `model_file.py` | reads a model file's tensor names, dtypes and shapes without PyTorch | 1 | 1 (path number 162) |
| `files/demo-tokenizer/` | a small byte-pair tokenizer with a chat template, trained by the lab author | 9 | 5 (path numbers 88 to 137) |
| `tiny-llama-int8/`, `tiny-llama-one-layer/` | copies of the tiny model with every weight tensor, or the first layer only, quantized to 8 bits and stored back as floats | 6 | 5 (path numbers 192 to 196) |
| Supplied startup and pipeline logs (`files/*.log`) | logs saved by the lab author on the lab image, parsed by the lab and never compared with a live run | 6 | 6 (path numbers 140 to 281) |
| `lib/bodha_pipeline.py` | the pipeline runner: runs the steps of a YAML pipeline file and prints PASS or FAIL per step | 3 | 2 (path numbers 269 to 294) |
| `decode_step.py`, `sync_counter.py` | one decode step of the tiny model between two markers with planted waits for the GPU, and the wrapper that counts those waits | 10 | 7 (path numbers 156 to 282) |
| `files/aiter_trimmed/` | a cut-down, read-only copy of the AITER source, about 30 files | 1 | 1 (path number 233) |
| `launch.py` | the MoRI launcher: starts the student file once per simulated GPU | 21 | 20 (path numbers 299 to 328) |
