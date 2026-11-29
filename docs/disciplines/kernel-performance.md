# Discipline: GPU Kernel Engineering

Every lab runs in a lab pod; the GPU labs use a simulated data-center GPU. The path starts with the existing course Python Essentials for Agent Builders (62 lessons), which teaches the terminal, VS Code, Python and pytest; it is counted below.

## 1. Discipline card

- **Name:** GPU Kernel Engineering
- **Description:** Write LLM GPU kernels in Triton and HIP, check each against PyTorch, and cut the instructions and bytes they use, counted on a simulated data-center GPU.
- **Person noun:** "What a GPU kernel engineer does"
- **Under the card:** "Triton is a Python language for writing GPU kernels, not the inference server with the same name. HIP is AMD's C++ interface for GPU kernels; you learn C++ from zero. GPU labs run on a simulated data-center GPU, so you count instructions and bytes exactly; nothing is timed on real hardware."
- **Size:** 367 lessons, 490 labs (418 Python, 26 C++, 46 terminal), 23 courses. Each lesson has reading, a quiz of at most 10 questions and one to three labs; on this path 265 lessons have one lab, 81 lessons have two labs and 21 lessons have three labs. 298 lessons have a lab on the simulated GPU.
- **First run on the simulated GPU:** lesson 63 ("Open the lab terminal"). You read your first instruction count in lesson 66 ("Send output to a file").
- **The main hands-on task:** writing a GPU kernel from an empty body, in Triton first and in HIP C++ later, and counting the instructions it executes. You write one line of a supplied Triton kernel in lesson 98 ("Edit a first kernel") and your first whole Triton kernel in lesson 101 ("Load and store blocks"). You write your first HIP C++ kernel in lesson 211 ("Write a HIP kernel"), after every lesson of Triton Kernels (lessons 173 to 198).
- **A stretch with no kernel writing:** Your First GPU Kernel ends at lesson 103. In the 69 lessons after it, lessons 104 to 172, you write no kernel. They are the courses PyTorch: Shapes, Maths: Bits and Matrices, GPU Work and Hardware, PyTorch: Dtypes and Devices, Maths: Change and Chance, Maths: Averages and Plots, PyTorch: Computing With Tensors and LLM Basics, which the Triton lessons need. The GPU labs in that stretch (lessons 104 to 172) run kernels the lab supplies, or PyTorch, and you count or compare what they did. Kernel writing starts again when Triton Kernels starts at lesson 173; the next kernel you write is in lesson 174 ("Handle strides").

## 2. What you'll ship

**Capstone:** llm-kernels 9.4 (Design a causal grouped-query attention backward), lab 1 `causal-gqa-backward`: Write the backward pass of causal grouped-query attention in Triton over the supplied forward kernel, which saves each row's log-sum-exp, and ship it in the kernel repository. Graded by rubric (report + oral): correctness on the hidden simulator tests 30%; design and justification (report) 25%; prediction against counted matrix instructions 15%; the learner's own edge-case tests 10%; honesty about the simulator (no speed claims) 10%; 5-minute oral or written explanation 10%.

**Count what a GPU kernel executes** on a simulated data-center GPU
- Report a kernel launch's instruction count and its mix over the simulator's seven classes
- Rank the GPU kernels a short PyTorch program launches by instructions executed
- Compare two versions of a kernel by instructions executed and by bytes moved


**Estimate efficiency with arithmetic** before you change a kernel
- Count a kernel's FLOPs and bytes from shapes and dtype, and compute its arithmetic intensity
- Place a kernel on the data-center GPU roofline and say whether memory or compute limits it
- Compute wave occupancy from register and shared-memory use, and name the resource that limits it


**Write GPU kernels in Triton** that work for any input size
- Write elementwise, row-reduction and tiled matrix-product kernels with masks for the last partial block
- Fuse multiply-add, SwiGLU and RMSNorm steps into one kernel that reads and writes once
- Fix Triton compile errors and pick block and tile sizes by each run's instruction count


**Tune GPU kernels at the instruction level** using the assembly the compiler emitted
- Read AMDGCN assembly to find loads, stores, matrix instructions, LDS loads and register spills
- Remove LDS bank conflicts by padding, and place a missing barrier the race detector reports
- Lower waves per SIMD until a kernel's register spill disappears, checking registers in the assembly


**Build the kernels LLMs depend on** and prove each against PyTorch
- Write stable softmax and causal attention kernels, then process keys one tile at a time
- Extend attention to grouped-query heads and to keys read from a paged KV cache
- Write FlashAttention's backward pass in Triton and check its gradients against PyTorch


**Debug and regression-test GPU kernels** so a leaner kernel is never a wrong one
- Find the first pipeline step that produces NaN and shrink a failing test to its smallest input
- Write tests against PyTorch for edge shapes and NaNs, and run every check with one command
- Store an instruction-count baseline and fail the check when a change makes a kernel execute more


**Port GPU kernels from CUDA to HIP** and package the change for review
- Write and launch a HIP C++ kernel and check every element against a CPU result
- Rewrite a ten-line CUDA kernel and a host program's CUDA runtime calls as HIP
- Push a kernel with tests and a before-and-after instruction table on a branch with a pull request description


## 3. Skill graph (14 groups)

Each lesson belongs to one group, and each lab you pass moves that group toward 100%. Words keep one meaning: a GPU kernel always carries "GPU"; a model is the LLM; a wave is also called a wave, and a warp in CUDA; a matrix product is also called GEMM or matmul; a work-item is called a thread in HIP and CUDA.

| Order | Name | Description | Lessons | Labs |
|---|---|---|---|---|
| 1 | Instruction-Level Measurement | Measure what a GPU kernel executes on the simulated GPU: instruction count per launch, its mix over seven classes, bytes moved, two versions compared, and the kernels a program launches ranked. | 10 | 13 |
| 2 | Efficiency Estimates & Roofline | Estimate efficiency with arithmetic before changing code: FLOPs and bytes, memory bandwidth, arithmetic intensity, the roofline's ridge point, and wave occupancy with the resource that limits it. | 14 | 18 |
| 3 | GPU Architecture & Execution Model | How a GPU kernel runs on an data-center GPU: ROCm's software layers, the simulator, lanes, waves, workgroups and grids, compute units, the matrix core and the memory levels. | 34 | 41 |
| 4 | GPU Assembly & Register Analysis | Read what the compiler emitted: mnemonics, operands and type suffixes, scalar and vector registers, the EXEC mask, loads and stores, register spills, and the difference between two listings. | 17 | 20 |
| 5 | Shared Memory (LDS) & Synchronization | Use the memory a workgroup's waves share safely: its 64 banks and bank conflicts, wait counters, barriers, atomics, and the simulator's race detector report when a barrier is missing. | 14 | 19 |
| 6 | Triton Kernel Authoring | Write GPU kernels in Triton, the Python kernel language: one block per program, masks for ragged edges, fused elementwise kernels, row reductions, tiles, compile errors and the Triton torch.compile writes. | 22 | 24 |
| 7 | Matrix Core & Low-Precision Arithmetic | Drive the matrix core: decode an MFMA instruction name, choose one for a tile shape and data type, and work with BF16, FP8 and 4-bit numbers and their rounding error. | 18 | 22 |
| 8 | LLM Operator Kernels | Build the kernels an LLM spends its instructions in, checked against PyTorch: stable softmax, causal attention, grouped-query heads, paged-KV decode, expert routing with grouped matrix products, and FlashAttention's backward pass. | 37 | 38 |
| 9 | Kernel Testing & Debugging | Keep kernels correct as they change: tests against a PyTorch reference, edge shapes, tolerances, NaN triage, failures cut to the smallest input, a regression gate and one command for every check. | 19 | 22 |
| 10 | HIP C++ & CUDA Portability | Work in C++ and HIP, AMD's C++ interface for GPU kernels: copy data to the GPU, write and launch kernels, share workgroup memory behind a barrier, and port CUDA kernels to HIP. | 22 | 29 |
| 11 | Maths & PyTorch Tensors | The numbers every kernel lab assumes: binary and hexadecimal, vectors and matrix products, exponentials and probabilities, slopes, and PyTorch tensors with batched products and automatic gradients. | 40 | 56 |
| 12 | How an LLM Computes | What an LLM computes, so each kernel has a purpose: tokens, weights and logits, the generation loop, attention heads, the feed-forward block, experts and the KV cache stored in blocks. | 36 | 58 |
| 13 | Command Line & Git | The lab terminal and the tools around it: pipes, files and exit statuses, shell scripts, log messages, and Git branches, commits and pushes to the lab's remote. | 22 | 32 |
| 14 | Python for GPU Kernel Engineering | The Python every lab is written in, from the Python Essentials for Agent Builders course: scripts, data types, control flow, functions, modules, classes, files and JSON, exceptions and pytest. | 62 | 98 |
| | **Total** | | **367** | **490** |

Which groups each responsibility moves: Count (1); Estimate (2, 3); Write in Triton (6, 11); Tune (4, 5, 7); LLM kernels (8, 7, 12); Debug and regression-test (9); Port and package (10, 9).

## 4. Your courses

**Basics first.** Start with the 165 Basic lessons of this path, in path order: a short end-to-end overview of the whole discipline, with a hands-on lab in every course, before you go deep. They cover the Python you need, with tests and configuration; the lab terminal and the simulated GPU; the ROCm stack and a kernel launch; lanes, waves, workgroups and dispatch grids up to your first whole Triton kernel and a mask for its last partial block; binary, vectors and matrix products; probabilities, averages and run-to-run spread; the parts of the data-center GPU and counting a kernel's instructions; how an LLM runs and trains: the context window and KV cache, prefill and decode, batching, compute-bound and memory-bound work, splitting work across devices and one training step; Triton row sums, row maxima and a stable softmax, checked against PyTorch with tests over edge shapes; C++ from a first program to compiling with hipcc; the ROCm families and HIP logs; FLOPs, memory bandwidth and arithmetic intensity on the simulated GPU; ranking kernels by instructions; logits, embeddings and attention scores; and the running maximum that starts online softmax. 47 of them are Python Essentials lessons; if you pass the Python Essentials placement exam, you skip those. Then take the other 202 lessons, the Advanced ones, including the capstone.

You take these 23 courses in this order, each once. Inside a course you take the chapters counted here, every lesson of each.

| No. | Course | What it teaches | Chapters taken | Lessons taken |
|---|---|---|---|---|
| 1 | Python Essentials for Agent Builders | The existing GenBodha course that takes a learner from the terminal and VS Code through Python's types, control flow, functions, modules, lists, dictionaries, classes, files, JSON, errors, tests, configuration, decorators and context managers, reused as it is at the start of every discipline path. | 13 | 62 |
| 2 | Linux and Shell on a GPU Machine | You learn to work in the lab's Linux terminal on the lab machine's own GPU material: run and join commands on rocminfo reports, the simulator's kernel log and its launch records, write small shell scripts and functions that start programs on the two simulated GPUs, look at the machine, its GPUs and the simulator that plays them, tell a GPU run from a CPU run by the GPU memory counter and the launch records, log a program's GPU work, repeat commands and read JSON records in the shell, and use Python's argparse, subprocess, regular expressions, functions as values and generators, every lab running on the simulated GPU except two that read a saved device list and a saved log. | 2 | 20 |
| 3 | The ROCm Stack | You learn what ROCm is made of and which log lines each of its layers writes, how the lab's simulated GPU runs a GPU kernel and reports what it executed, how to check that installed versions fit together, and how to list a machine's GPUs with their compute units, waves and memory. | 1 | 5 |
| 4 | PyTorch: First Tensors | You create your first PyTorch tensors on the CPU and on the simulated GPU, find the GPU from Python and move a tensor to it and back, predicting the GPU memory each GPU tensor takes, and hand a tensor's numbers to NumPy and back. | 1 | 4 |
| 5 | Your First GPU Kernel | You count a GPU's lanes, work-items, waves and workgroups and check each count against what the simulated GPU reports about itself and its real launches, run and edit a ready-made GPU kernel on the simulator, and then write your own Triton kernels from an empty function and read from their launch records the workgroups, waves and bytes each one used, all on the simulated GPU, which reports counts, never time. | 2 | 12 |
| 6 | PyTorch: Shapes | You learn to read a tensor's shape, take parts of it, reduce it along a dimension, combine tensors of different shapes and count the bytes a tensor takes, all on the simulated GPU, checking each with the GPU memory counter or the launch records of the kernels it ran. | 3 | 5 |
| 7 | Maths: Bits and Matrices | You learn the number work that GPU programs rest on, binary and hexadecimal, how a decimal number is stored in bits, and vectors and matrices up to the matrix product, and you do each on the simulated GPU, checking your predictions of the bytes its memory counter shows and of the kernel launches its launch records list, and, for a vector's norm, of the work-items, waves and workgroups a launch became (a foundation course, not maths credit). | 4 | 10 |
| 8 | GPU Work and Hardware | You count the arithmetic and the bytes a computation needs and check them against the simulated GPU's launch records and memory counter, tour the parts of the data-center GPU that do the work and check them against what the simulated GPU reports, and count and classify the instructions a GPU kernel executed, per wave and per class, with every lab running on the simulated GPU. | 2 | 9 |
| 9 | PyTorch: Dtypes and Devices | Chapters a path takes as it needs them: how a tensor's shape and number format change its memory and accuracy and how to check a GPU result against the CPU, how strides and floating-point formats are laid out, and how to see when a program waits for the GPU and how much GPU memory it holds, each checked on the simulated GPU with its memory counter, launch records or a wait counter. | 2 | 8 |
| 10 | Maths: Change and Chance | You learn to measure how fast a value changes and to read and sample from a list of probabilities, with the logarithm and the slopes of curves for the paths that need them, and you run each on up to a million numbers on the simulated GPU, checking the results against the CPU, seeing where float32 rounding shows, predicting the GPU memory the work takes and reading from the launch records how many launches, workgroups and instructions per wave it became (a foundation course, not maths credit). | 3 | 8 |
| 11 | Maths: Averages and Plots | You learn to combine probabilities over steps, to average over many trials, to measure how much repeated runs differ, and to plot and compare curves, doing each also for up to a million cases on the simulated GPU and reading what the work became there: the GPU memory it took and the kernels it launched (a foundation course, not maths credit). | 1 | 6 |
| 12 | PyTorch: Computing With Tensors | Every path starts with matrix products and softmax on the simulated GPU, read through the launch records of the kernels they start, and the kernel and post-training paths go on to batched products and gradients, a matrix product's two gradients worked out by hand among them, the post-training path to modules, losses and a complete GPU training loop that fine-tunes a small model for one step, checked against the CPU, the launch records and the GPU memory counter. | 3 | 8 |
| 13 | LLM Basics | You learn what a language model reads and writes, what is in its files and how it produces text one token at a time, running a tiny model on the simulated GPU, predicting and checking with the GPU memory counter the memory its IDs and weights take, and counting from the simulator's launch records the kernels a forward pass and a pick launch, with chat templates, weight memory and stop conditions for the paths that go on to serve or fine-tune a model, and a comparison of tokenizer kinds for the inference path; every lab runs on the simulated GPU except the CPU-only tokenizer comparison, which says why. | 2 | 15 |
| 14 | Triton Kernels | You write, test and tune GPU kernels in Triton on the simulated GPU: fused elementwise steps, sums and softmax over rows, and a tiled matrix product, and for each kernel you read from its launch records, the kernel log or its compiled versions how it ran: launches, workgroups, waves, instructions and MFMA counts. | 6 | 26 |
| 15 | C++ and GPU Kernels | You learn enough C++ to compile and read small programs, building every one with hipcc and running its functions on the simulated GPU next to the CPU, write first GPU kernels in HIP C++, build C++ code that Python can call and that launches GPU kernels, and in every lab read how a launch ran from its launch records, the values its work-items stored, the kernel log or the HIP runtime's log. | 4 | 18 |
| 16 | From Framework to GPU | You learn how ROCm's tools, projects and libraries are layered from PyTorch, vLLM and Triton down to the GPU, at the depth your path needs: the families, the main chain of libraries and what a running framework loads on every path, one call traced through the runtime to its kernel, the library behind each kernel and the points where tools attach on the inference and kernel paths, the compile paths to a gfx950 code object and hipBLASLt's own dependencies on the kernel path, and the CUDA names of GPU hardware and tools with their AMD counterparts on the kernel path. | 4 | 13 |
| 17 | ROCm Troubleshooting | You learn to make a failing GPU program tell you where it failed and, on the infrastructure path, to choose which GPUs a program sees and to name the layer of the stack that is at fault. | 1 | 3 |
| 18 | GPU Architecture | You read what a GPU kernel becomes on the hardware (its instructions, masks and branches, registers and spills, loads and stores, LDS use, the waits, barriers and atomics that keep shared data correct within and across workgroups and the memory scope each atomic needs, and how many rounds of workgroups a launch needs) and the limits memory speed puts on it, predicting each count, mask, size and race from listings and specifications and checking it against the compiler's listings and the launch records, memory counter and race reports of runs on the simulated GPU, with time only ever estimated, never measured. | 5 | 35 |
| 19 | Kernel Tuning and Triage | You read the assembly of your own kernels and check it against their launch records on the simulated GPU, measure and compare kernels by the instructions they execute, guard them against getting worse, and track down a kernel that fails; every lab runs on the simulated GPU except two: one tests a regression gate's comparison on fixed report files and one reads a rocprof-compute profile recorded on a real GPU. | 3 | 22 |
| 20 | LLM Inference Mechanics | You open up text generation on the simulated GPU, starting with how the next token is chosen and going on, as far as your path needs, to what one model layer computes (rotary positions, SwiGLU, residuals and norms, a whole mixture-of-experts layer), why keys and values are cached and how a sliding window bounds them, how an engine batches requests, reuses, offloads and routes prefixes, what 8-bit and lower-bit weights cost in accuracy and memory, and how speculative decoding drafts and verifies tokens, with every lab running your code on the simulated GPU and making you check something true about how it ran: the GPU memory each piece takes against your own prediction, which launches change with a setting and which do not, how many workgroups and compute units a product or a softmax could occupy, the CPU's waits for the GPU, and the engine's steps, KV blocks and cached tokens. | 4 | 16 |
| 21 | Model Sizing | You turn a model's config into its parameter count, total and active, its weight bytes at each number format and the GPUs they need, checked on the simulated GPU with the GPU memory counter, and on the kernel and post-training paths also the KV cache, logits and matrix work one token takes and the model's memory before and after quantization, checked with the counter or the launch records; the course needs only the first PyTorch tensors, and every lab runs on the simulated GPU except the bits-per-weight arithmetic, which says why. | 2 | 5 |
| 22 | Developer Tools | Three separate toolkits that a path takes as it needs them, each practised on GPU work: sharing a small GPU project with Git and seeing a branch change what runs on the simulated GPU, pausing and searching PyTorch and GPU-kernel code whose tensors, memory and launches live on the simulated GPU, and starting GPU programs as second processes whose launch records and exit codes you read. | 1 | 3 |
| 23 | LLM Kernels | You write the GPU kernels a language model spends its time in, from a one-pass softmax and its backward pass to attention, decode, backward, sparse and sliding-window attention, a fused mixture-of-experts layer, persistent and quantized matrix products, and kernels in Gluon, FlyDSL and composable_kernel, check each against PyTorch and in its launch records or memory counters on the simulated GPU, and hand one in with tests and numbers as a pull request; two labs (the composable_kernel lane map and the Git branch and push) run no GPU program. | 9 | 54 |
| | **Total** | | **78** | **367** |

## 5. Lesson map

You meet the lessons in the order below, lesson 1 to lesson 367: course by course, and inside a course by chapter and lesson number. Chapter numbers can skip (for example Maths: Bits and Matrices chapters 1, 2, 4 and 5) because a course also holds chapters that other paths take and this one does not; you miss nothing by the skip. A chapter you take, you take whole.

Lab tag: `simulator-gpu` means at least one lab of the lesson runs on the simulated GPU; `simulator-multi` means a lab of the lesson uses two simulated GPUs; `pod-only` means every lab runs in the lab pod without the GPU. Labs is the number of labs in the lesson.

### 1. Python Essentials for Agent Builders (`python-essentials-for-agent-builders`): lessons 1 to 62

#### Chapter 1: Your Dev Environment

Chapter goal: By the end you can move between folders and tell absolute from relative paths with cd, ls and pwd, create, move, copy and delete files and folders from the terminal, set up VS Code with its Python extension, and work in its integrated terminal with a chosen shell and its shortcuts.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 1 | python-essentials-for-agent-builders 1.1 | Navigate filesystem with terminal | 13 Python Programming | pod-only | 1 |
| 2 | python-essentials-for-agent-builders 1.2 | Manage files from command line | 13 Python Programming | pod-only | 1 |
| 3 | python-essentials-for-agent-builders 1.3 | Set up VS Code | 13 Python Programming | pod-only | 1 |
| 4 | python-essentials-for-agent-builders 1.4 | Configure terminal in VS Code | 13 Python Programming | pod-only | 1 |

#### Chapter 2: Python, Git & Package Management

Chapter goal: By the end you can install and check Python and make a virtual environment, write and run a first script from the terminal and from VS Code, try expressions in the REPL, start a Git repository with a .gitignore and a first commit, stage, commit and read the history, and install packages with pip and list them in requirements.txt.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 5 | python-essentials-for-agent-builders 2.1 | Install and verify Python | 13 Python Programming | pod-only | 1 |
| 6 | python-essentials-for-agent-builders 2.2 | Write hello world script | 13 Python Programming | pod-only | 1 |
| 7 | python-essentials-for-agent-builders 2.3 | Use Python REPL | 13 Python Programming | pod-only | 1 |
| 8 | python-essentials-for-agent-builders 2.4 | Initialize Git repository | 13 Python Programming | pod-only | 1 |
| 9 | python-essentials-for-agent-builders 2.5 | Track changes with Git | 13 Python Programming | pod-only | 1 |
| 10 | python-essentials-for-agent-builders 2.6 | Install packages with pip | 13 Python Programming | pod-only | 1 |

#### Chapter 3: Variables & Basic Types

Chapter goal: By the end you can name and reassign variables, work with strings and their methods, compute with integers and floats including integer division and modulo, combine comparisons with and, or and not, and format text and numbers with f-strings.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 11 | python-essentials-for-agent-builders 3.1 | Create and name variables | 13 Python Programming | pod-only | 1 |
| 12 | python-essentials-for-agent-builders 3.2 | Work with strings | 13 Python Programming | pod-only | 1 |
| 13 | python-essentials-for-agent-builders 3.3 | Work with numbers | 13 Python Programming | pod-only | 1 |
| 14 | python-essentials-for-agent-builders 3.4 | Work with booleans | 13 Python Programming | pod-only | 1 |
| 15 | python-essentials-for-agent-builders 3.5 | Format with f-strings | 13 Python Programming | pod-only | 1 |

#### Chapter 4: Control Flow

Chapter goal: By the end you can choose between branches with if, elif and else, loop over ranges, strings and enumerate with for, repeat with while until a condition holds, and leave or skip loop passes with break and continue.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 16 | python-essentials-for-agent-builders 4.1 | Make decisions with if/elif/else | 13 Python Programming | pod-only | 1 |
| 17 | python-essentials-for-agent-builders 4.2 | Iterate with for loops | 13 Python Programming | pod-only | 1 |
| 18 | python-essentials-for-agent-builders 4.3 | Repeat with while loops | 13 Python Programming | pod-only | 1 |
| 19 | python-essentials-for-agent-builders 4.4 | Control loop execution | 13 Python Programming | pod-only | 1 |

#### Chapter 5: Functions

Chapter goal: By the end you can define and call functions, give them parameters with defaults, return one or several values, document them with docstrings, and tell local from global variables.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 20 | python-essentials-for-agent-builders 5.1 | Define and call functions | 13 Python Programming | pod-only | 1 |
| 21 | python-essentials-for-agent-builders 5.2 | Use parameters | 13 Python Programming | pod-only | 1 |
| 22 | python-essentials-for-agent-builders 5.3 | Return values | 13 Python Programming | pod-only | 1 |
| 23 | python-essentials-for-agent-builders 5.4 | Document with docstrings | 13 Python Programming | pod-only | 1 |
| 24 | python-essentials-for-agent-builders 5.5 | Understand scope | 13 Python Programming | pod-only | 1 |

#### Chapter 6: Modules & Imports

Chapter goal: By the end you can import from the standard library, write your own module with a __name__ guard, see and extend where Python looks for modules, and build a package with __init__.py.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 25 | python-essentials-for-agent-builders 6.1 | Import standard library | 13 Python Programming | pod-only | 3 |
| 26 | python-essentials-for-agent-builders 6.2 | Create custom modules | 13 Python Programming | pod-only | 3 |
| 27 | python-essentials-for-agent-builders 6.3 | Understand Python path | 13 Python Programming | pod-only | 3 |
| 28 | python-essentials-for-agent-builders 6.4 | Create packages | 13 Python Programming | pod-only | 3 |

#### Chapter 7: Lists & Tuples

Chapter goal: By the end you can create lists and reach their items by index, change, sort and reverse them, take slices with a step, build them with comprehensions, and use and unpack tuples.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 29 | python-essentials-for-agent-builders 7.1 | Create and access lists | 13 Python Programming | pod-only | 3 |
| 30 | python-essentials-for-agent-builders 7.2 | Modify lists | 13 Python Programming | pod-only | 3 |
| 31 | python-essentials-for-agent-builders 7.3 | Slice lists | 13 Python Programming | pod-only | 3 |
| 32 | python-essentials-for-agent-builders 7.4 | Use list comprehensions | 13 Python Programming | pod-only | 3 |
| 33 | python-essentials-for-agent-builders 7.5 | Work with tuples | 13 Python Programming | pod-only | 3 |

#### Chapter 8: Dictionaries & Sets

Chapter goal: By the end you can create dictionaries and read them safely with get, add, update, delete and merge their entries, loop over keys, values and items, reach into nested dictionaries, and use sets and their operations.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 34 | python-essentials-for-agent-builders 8.1 | Create and access dicts | 13 Python Programming | pod-only | 1 |
| 35 | python-essentials-for-agent-builders 8.2 | Modify dictionaries | 13 Python Programming | pod-only | 1 |
| 36 | python-essentials-for-agent-builders 8.3 | Iterate over dicts | 13 Python Programming | pod-only | 1 |
| 37 | python-essentials-for-agent-builders 8.4 | Work with nested dicts | 13 Python Programming | pod-only | 1 |
| 38 | python-essentials-for-agent-builders 8.5 | Use sets | 13 Python Programming | pod-only | 1 |

#### Chapter 9: Classes & Dataclasses

Chapter goal: By the end you can define a class with __init__, model data with dataclasses and typed fields, add methods and properties, give fields defaults, and extend a class by inheritance with super().

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 39 | python-essentials-for-agent-builders 9.1 | Understand class basics | 13 Python Programming | pod-only | 1 |
| 40 | python-essentials-for-agent-builders 9.2 | Create dataclasses | 13 Python Programming | pod-only | 1 |
| 41 | python-essentials-for-agent-builders 9.3 | Add methods | 13 Python Programming | pod-only | 1 |
| 42 | python-essentials-for-agent-builders 9.4 | Use default values | 13 Python Programming | pod-only | 1 |
| 43 | python-essentials-for-agent-builders 9.5 | Basic inheritance | 13 Python Programming | pod-only | 1 |

#### Chapter 10: Files, JSON & Error Handling

Chapter goal: By the end you can read and write text files with a with statement, read and write JSON, handle paths with pathlib, catch and clean up after exceptions, and define and raise your own exceptions.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 44 | python-essentials-for-agent-builders 10.1 | Read and write files | 13 Python Programming | pod-only | 3 |
| 45 | python-essentials-for-agent-builders 10.2 | Work with JSON | 13 Python Programming | pod-only | 3 |
| 46 | python-essentials-for-agent-builders 10.3 | Use pathlib | 13 Python Programming | pod-only | 3 |
| 47 | python-essentials-for-agent-builders 10.4 | Handle exceptions | 13 Python Programming | pod-only | 3 |
| 48 | python-essentials-for-agent-builders 10.5 | Create custom exceptions | 13 Python Programming | pod-only | 3 |

#### Chapter 11: Basic Testing

Chapter goal: By the end you can check results with assert, write test functions for normal and edge cases, run them with pytest and read its report, and test dataclasses, methods and the errors they raise with simple fixtures.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 49 | python-essentials-for-agent-builders 11.1 | Use assert statements | 13 Python Programming | pod-only | 3 |
| 50 | python-essentials-for-agent-builders 11.2 | Create test functions | 13 Python Programming | pod-only | 3 |
| 51 | python-essentials-for-agent-builders 11.3 | Run pytest | 13 Python Programming | pod-only | 3 |
| 52 | python-essentials-for-agent-builders 11.4 | Test classes | 13 Python Programming | pod-only | 3 |

#### Chapter 12: Environment Variables & Configuration

Chapter goal: By the end you can read environment variables with os.environ, keep secrets in a .env file left out of Git, load it with python-dotenv, handle missing variables with defaults and clear errors, and organise settings in a config module with a .env.example.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 53 | python-essentials-for-agent-builders 12.1 | Understand environment variables | 13 Python Programming | pod-only | 1 |
| 54 | python-essentials-for-agent-builders 12.2 | Use .env files | 13 Python Programming | pod-only | 1 |
| 55 | python-essentials-for-agent-builders 12.3 | Load with python-dotenv | 13 Python Programming | pod-only | 1 |
| 56 | python-essentials-for-agent-builders 12.4 | Handle missing variables | 13 Python Programming | pod-only | 1 |
| 57 | python-essentials-for-agent-builders 12.5 | Organize configuration | 13 Python Programming | pod-only | 1 |

#### Chapter 13: Decorators & Context Managers

Chapter goal: By the end you can read how a decorator wraps a function, write decorators with functools.wraps, use the with statement and several context managers together, write your own context managers, and combine decorators and context managers as LLM libraries do.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 58 | python-essentials-for-agent-builders 13.1 | Understand decorators | 13 Python Programming | pod-only | 1 |
| 59 | python-essentials-for-agent-builders 13.2 | Write simple decorators | 13 Python Programming | pod-only | 1 |
| 60 | python-essentials-for-agent-builders 13.3 | Use context managers | 13 Python Programming | pod-only | 1 |
| 61 | python-essentials-for-agent-builders 13.4 | Write context managers | 13 Python Programming | pod-only | 1 |
| 62 | python-essentials-for-agent-builders 13.5 | Combine patterns | 13 Python Programming | pod-only | 1 |

### 2. Linux and Shell on a GPU Machine (`linux-and-shell-on-a-gpu-machine`): lessons 63 to 82

#### Chapter 1: The Terminal and Shell Scripts

Chapter goal: By the end you can run commands in the lab terminal and list the lab machine's two simulated GPUs with rocminfo, join commands with pipes and filters to pull the one line or number you want out of a rocminfo report or the simulator's kernel log and count a GPU program's kernel launches, send a GPU program's output, its errors and its launch records to separate files, store a command's output, do arithmetic on it and act on the exit status of a GPU check with if, and write scripts and shell functions that take arguments, give back a status, start GPU programs on a chosen GPU and read the size of a launch from its record, repeat commands with for and while loops, print an aligned table with printf, add up a column with awk and wait for a GPU job's result file with sleep, and read a GPU program's JSON launch records with jq.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 63 | linux-and-shell-on-a-gpu-machine 1.1 | Open the lab terminal | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 64 | linux-and-shell-on-a-gpu-machine 1.2 | Keep and count lines with pipes | 11 Command Line, Git, Maths & Tensors | pod-only | 1 |
| 65 | linux-and-shell-on-a-gpu-machine 1.3 | Pick fields with cut, awk and sort | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 66 | linux-and-shell-on-a-gpu-machine 1.4 | Send output to a file | 11 Command Line, Git, Maths & Tensors | simulator-multi | 2 |
| 67 | linux-and-shell-on-a-gpu-machine 1.5 | Capture output and exit status | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 68 | linux-and-shell-on-a-gpu-machine 1.6 | Run a script with arguments | 11 Command Line, Git, Maths & Tensors | simulator-multi | 2 |
| 69 | linux-and-shell-on-a-gpu-machine 1.7 | Write shell functions | 11 Command Line, Git, Maths & Tensors | simulator-multi | 2 |
| 70 | linux-and-shell-on-a-gpu-machine 1.8 | Repeat commands with loops | 11 Command Line, Git, Maths & Tensors | simulator-multi | 1 |
| 71 | linux-and-shell-on-a-gpu-machine 1.9 | Read JSON launch records with jq | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |

#### Chapter 2: The Machine, Its GPU and a Program's Log

Chapter goal: By the end you can show the lab machine's CPU, memory, disk and GPUs and the running programs, among them the simulator that plays the GPU, read your pod's own CPU and memory limits against the node's, tell a program's GPU run from its CPU run by the GPU memory counter, whose growth you predict in 512-byte allocation blocks, and by its addition kernel's launch record, read a device file's numbers, find the device file a driver created and show the simulated GPU working without one, choose the GPUs a program sees with an exported variable and tell them apart by identifier, list the libraries a GPU program loads, count its launch blocks and make it start by putting a missing library's folder back on the library path, log a program's GPU work and read a log back in order, write a Python script that reads its options with argparse and start it from Python with subprocess, find text in a kernel log with Python regular expressions, pass functions as values, and write a generator that adds chunks of a list on the GPU only when asked.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 72 | linux-and-shell-on-a-gpu-machine 2.1 | Meet the Linux machine | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 73 | linux-and-shell-on-a-gpu-machine 2.2 | Read your pod's limits | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 74 | linux-and-shell-on-a-gpu-machine 2.3 | Meet the GPU | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 75 | linux-and-shell-on-a-gpu-machine 2.4 | Read device files | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 76 | linux-and-shell-on-a-gpu-machine 2.5 | Export shell variables | 11 Command Line, Git, Maths & Tensors | simulator-multi | 2 |
| 77 | linux-and-shell-on-a-gpu-machine 2.6 | Inspect shared libraries | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 78 | linux-and-shell-on-a-gpu-machine 2.7 | Write log messages | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 79 | linux-and-shell-on-a-gpu-machine 2.8 | Run a script with options from Python | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 80 | linux-and-shell-on-a-gpu-machine 2.9 | Find text with Python regular expressions | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 81 | linux-and-shell-on-a-gpu-machine 2.10 | Pass functions as values | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 82 | linux-and-shell-on-a-gpu-machine 2.11 | Write a generator | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |

### 3. The ROCm Stack (`rocm-stack`): lessons 83 to 87

#### Chapter 1: The ROCm Stack and the Simulator

Chapter goal: By the end you can read from an error which ROCm library a GPU program could not find and see that only a program that finds it reaches the HIP runtime's log, find the files behind the HIP and ROCr layers, show that a program runs on the simulated GPU with no driver device file because the simulator stands in its place and pick each layer's lines out of a launch log, pick the four steps of a kernel launch out of the launch log and count the launches, show that the lab GPU is the simulator simulator from the message a program gives without it and start a private one, read a kernel's record in the instruction-mix report, its total and its instruction classes, and predict how its instruction count grows with the work.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 83 | rocm-stack 1.1 | Say what ROCm is | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 84 | rocm-stack 1.2 | Map the stack layers | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 85 | rocm-stack 1.3 | Trace a kernel launch | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 86 | rocm-stack 1.4 | Run with and without the simulator | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 87 | rocm-stack 1.5 | Read instruction mixes | 1 Instruction-Level Measurement | simulator-gpu | 2 |

### 4. PyTorch: First Tensors (`pytorch-first-tensors`): lessons 88 to 91

#### Chapter 1: First Tensors and the GPU

Chapter goal: By the end you can create a tensor from a Python list or a fill value directly on the CPU or on the simulated GPU and check both hold the same numbers, predict the bytes a tensor takes and see the GPU memory counter grow by them for the GPU tensor only, check from PyTorch that a GPU is available and print its name, count, architecture and memory size in GiB and whether a number of bytes fits in its free memory, move a tensor to the GPU and back while checking which device holds it and the memory its GPU copy takes and gives back, and hand a GPU tensor's numbers to NumPy through the CPU and back to the GPU.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 88 | pytorch-first-tensors 1.1 | Create tensors | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 89 | pytorch-first-tensors 1.2 | Find the GPU | 3 GPU Architecture & Execution Model | simulator-multi | 1 |
| 90 | pytorch-first-tensors 1.3 | Move tensors to devices | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 91 | pytorch-first-tensors 1.4 | Hand tensors to NumPy and back | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |

### 5. Your First GPU Kernel (`first-gpu-kernel`): lessons 92 to 103

#### Chapter 1: Waves, Workgroups and a First Kernel

Chapter goal: By the end you can count a GPU's lanes from its units (for made-up GPUs together with the instants an array needs, and for the simulated GPU from what it reports: 256 compute units x 4 SIMD units x 64 lanes = 65,536), work out a work-item's global index, wave and lane and predict the waves and empty lanes of a launch, size a dispatch grid and predict the work-items past the end, run a ready-made GPU kernel on the simulator with a full grid and with one a workgroup short, and write the arithmetic line of a three-line Triton kernel, checking every prediction against what the kernel wrote and against the work-items, waves, workgroups and instructions in the launch records of the simulated GPU.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 92 | first-gpu-kernel 1.1 | Count parallel lanes | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 93 | first-gpu-kernel 1.2 | Index a work-item | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 94 | first-gpu-kernel 1.3 | Group lanes into waves | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 95 | first-gpu-kernel 1.4 | Build a workgroup | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 96 | first-gpu-kernel 1.5 | Size a dispatch grid | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 97 | first-gpu-kernel 1.6 | Run a first kernel | 3 GPU Architecture & Execution Model | simulator-gpu | 2 |
| 98 | first-gpu-kernel 1.7 | Edit a first kernel | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |

#### Chapter 2: Blocks, Program IDs and Masks

Chapter goal: By the end you can complete a Triton kernel that adds two arrays and run it on the simulated GPU, launch enough programs to cover a long array, compute which elements each program handles from its program ID and the block size, load a block through a pointer, change it and store it back, mask the last block so it never reads or writes past the end of the array, and find and repair a supplied kernel that writes past the end, reading from the launch records and kernel log of each run its workgroups (one per program), its waves (num_warps per workgroup, every one running even in a masked tail) and the bytes its loads and stores moved.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 99 | first-gpu-kernel 2.1 | Write a JIT kernel | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 100 | first-gpu-kernel 2.2 | Launch a grid | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 101 | first-gpu-kernel 2.3 | Load and store blocks | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 102 | first-gpu-kernel 2.4 | Index with program IDs | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 103 | first-gpu-kernel 2.5 | Mask the tail | 6 Triton Kernel Authoring | simulator-gpu | 2 |

### 6. PyTorch: Shapes (`pytorch-shapes`): lessons 104 to 108

#### Chapter 1: Shapes, Dtypes and Sums Along Dimensions

Chapter goal: By the end you can read a GPU tensor's shape, dtype and device, predict the shape and dtype of a new tensor and check the prediction against one made on the simulated GPU and against the type in the name of its addition kernel, sum and average a GPU tensor along one dimension, and work out from a sum's launch record how many numbers each of its work-items adds up.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 104 | pytorch-shapes 1.1 | Read shapes and dtypes | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 105 | pytorch-shapes 1.2 | Reduce along dimensions | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |

#### Chapter 2: Indexing and Slicing Tensors

Chapter goal: By the end you can select single values, rows, columns and ranges from a tensor on the simulated GPU, counting from the end where needed, and show with the GPU memory counter that a row or a range is a view taking no new memory while a copied row range or column takes the bytes you predict.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 106 | pytorch-shapes 2.1 | Index and slice | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |

#### Chapter 3: Broadcasting and Tensor Bytes

Chapter goal: By the end you can add GPU tensors of different shapes, predict how many elements a broadcast result has and read from its launch records that its work follows the result's size and from the peak memory counter that it holds the result, predict the shape of a broadcast result or the dimension at which two shapes clash and the GPU memory the result takes, checking each on the GPU, and compute how many bytes a tensor uses from its shape and dtype and compare that with the GPU memory it really takes.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 107 | pytorch-shapes 3.1 | Broadcast operations | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 108 | pytorch-shapes 3.2 | Count tensor bytes | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |

### 7. Maths: Bits and Matrices (`maths-bits-and-matrices`): lessons 109 to 118

#### Chapter 1: Binary, Vectors and Matrices

Chapter goal: By the end you can write whole numbers in binary, convert them back and show from their binary digits that the simulated GPU's reported counts of 64 and 256 are powers of two, store numbers as a vector or a matrix and as a GPU tensor, read its length or its shape, rows and columns and where each entry sits in GPU memory, and predict its bytes against the GPU memory counter, flattened view included, compute the dot product of two vectors by hand and on the simulated GPU, use it to pick the stored vector that scores highest against a query and show from the launch records that each GPU dot product is a multiply and an adding-up launch, and multiply a matrix by a vector with one dot product per row and on the GPU, predicting and reading from the launch records that @ is one launch whatever the number of rows while row by row is two launches per row.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 109 | maths-bits-and-matrices 1.1 | Count in binary | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 110 | maths-bits-and-matrices 1.2 | Store a vector | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 111 | maths-bits-and-matrices 1.3 | Store a matrix | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 112 | maths-bits-and-matrices 1.4 | Score two vectors | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 113 | maths-bits-and-matrices 1.5 | Multiply matrix and vector | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |

#### Chapter 2: Fractions in Bits and Matrix Times Matrix

Chapter goal: By the end you can show how a number with a fractional part is stored in bits as a sign, an exponent and digits, that the simulated GPU stores the same 32 bits and that adding 1 to those bits viewed as a whole number runs a whole-number add, find a decimal that is stored slightly wrong and show that 32-bit GPU tensors store it with a larger error than Python's floats, so the GPU's float32 add makes 0.1 + 0.2 equal 0.3, and multiply two matrices after predicting the shape and bytes of the result, checking the shape on the GPU and the bytes against the memory counter after a warm-up product, and show from the launch records that @ is one matrix-library launch at any size while entry by entry takes an adding-up launch per entry.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 114 | maths-bits-and-matrices 2.1 | Store a decimal number | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 115 | maths-bits-and-matrices 2.2 | Multiply two matrices | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |

#### Chapter 4: Hexadecimal and Bytes

Chapter goal: By the end you can read and write numbers in base sixteen, check that each decimal and hexadecimal pair the live rocminfo report prints for the simulated GPUs names the same number, group eight bits into one byte, print the bytes a GPU tensor holds as hexadecimal digits, and predict in hexadecimal the growth of the GPU memory counter for a float32 tensor.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 116 | maths-bits-and-matrices 4.1 | Read hexadecimal | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |

#### Chapter 5: Bit Masks and Memory Addresses

Chapter goal: By the end you can pick out, set and clear single bits of a number with a mask written in hexadecimal and apply the masks to 65,536 numbers on the simulated GPU in one bitwise-and launch, decode a status word into named flags, build one from flag names and count flags over 4,096 words on the GPU, predicting and reading from the launch records four launches per flag, and find a value in a row of numbered memory bytes from its address and size, also in the GPU's memory, where each entry's address follows from the tensor's start and its entry size and a row's bytes show in the GPU memory counter.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 117 | maths-bits-and-matrices 5.1 | Read hexadecimal masks | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 118 | maths-bits-and-matrices 5.2 | Number memory bytes | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |

### 8. GPU Work and Hardware (`gpu-work-and-hardware`): lessons 119 to 127

#### Chapter 1: Matrix Work, FLOPs and Bytes

Chapter goal: By the end you can list the multiply-and-add steps of a small matrix multiply, show they are independent by running them in a shuffled order, and predict the output tiles of a larger product against the workgroups of its launch on the simulated GPU; count the FLOPs of a vector add, a dot product, a matrix times a vector and a matrix multiply and check each count against a version that tallies its steps; and convert byte counts and rates between unit prefixes from bytes to TB, including the simulated GPU's own memory.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 119 | gpu-work-and-hardware 1.1 | See why matrices fit | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 120 | gpu-work-and-hardware 1.2 | Count the FLOPs of vector and matrix operations | 2 Efficiency Estimates & Roofline | simulator-gpu | 1 |
| 121 | gpu-work-and-hardware 1.3 | Convert unit prefixes | 2 Efficiency Estimates & Roofline | simulator-multi | 1 |

#### Chapter 2: Inside the data-center GPU: Parts and Instructions

Chapter goal: By the end you can read from the data-center GPU's specification table its chips, memory stacks and total memory and the parts of one compute unit (SIMD units and their lanes, the matrix core, the LDS) and check them against what the simulated GPU reports (compute units per XCD, SIMD units and wave size), read that workgroups are dealt round-robin across the 8 XCDs, each with its own L2, predict at most how many compute units a launch's workgroups could occupy, show from the instruction-mix records of three kernels the instruction class under which LDS and matrix-core work appears, work out a kernel's instructions per wave and predict its counts on more waves (a partly filled wave counting as a whole one), print a kernel's compiled instructions and match their count to one wave of its record, and sort executed instructions into the report's seven classes.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 122 | gpu-work-and-hardware 2.1 | Stack XCDs and IODs | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 123 | gpu-work-and-hardware 2.2 | Tour a compute unit | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 124 | gpu-work-and-hardware 2.3 | Meet matrix core and LDS | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 125 | gpu-work-and-hardware 2.4 | Count a kernel's instructions | 1 Instruction-Level Measurement | simulator-gpu | 2 |
| 126 | gpu-work-and-hardware 2.5 | Print a kernel's instructions | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |
| 127 | gpu-work-and-hardware 2.6 | Name the instruction classes | 1 Instruction-Level Measurement | simulator-gpu | 2 |

### 9. PyTorch: Dtypes and Devices (`pytorch-dtypes-and-devices`): lessons 128 to 135

#### Chapter 1: Reshaping, Dtype Choice and Device Results

Chapter goal: By the end you can change a GPU tensor's shape without changing its values and show it takes no new GPU memory, predict whether a reshape is possible and when it must copy, checking both on the GPU, compare the bytes of float32, bfloat16 and an 8-bit float for one tensor with the GPU memory the copies take, measure their rounding error on the GPU against the CPU, check that one operation gives matching results on CPU and GPU within a tolerance and that the GPU ran its own kernel for it, and find the tolerance a bfloat16 result needs.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 128 | pytorch-dtypes-and-devices 1.1 | Reshape tensors | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 129 | pytorch-dtypes-and-devices 1.2 | Choose a dtype | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 2 |
| 130 | pytorch-dtypes-and-devices 1.3 | Compare CPU and GPU results | 9 Kernel Testing & Debugging | simulator-gpu | 2 |

#### Chapter 2: Strides and Float Bits

Chapter goal: By the end you can use a GPU tensor's strides to compute where an element sits in its storage, predict the strides of a transpose or slice, show that they take no new GPU memory and that making a transpose contiguous runs a copy kernel into new GPU memory of the size you predict, rebuild 32-bit floats from their sign, exponent and fraction bits in Python and for a million numbers at once on the simulated GPU, show the gap between neighbouring floats growing with the number's size and read from the launch record of the GPU step how many work-items, waves and workgroups it used and how many of the 256 compute units it could occupy at most (a compute unit can hold several workgroups at once), and report the bits and accuracy the same number keeps as BF16 and as FP8, round a whole tensor to both on the GPU with float32 and int32 operations only, measure the GPU memory a million numbers take in float32 and in BF16, and quantize a tensor to MXFP4 blocks with a shared scale, measuring its error, then pack its 4-bit codes two to a byte, predicting the bytes.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 131 | pytorch-dtypes-and-devices 2.1 | Inspect strides | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 132 | pytorch-dtypes-and-devices 2.2 | Read a 32-bit float | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 2 |
| 133 | pytorch-dtypes-and-devices 2.3 | Shrink to BF16 and FP8 | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 2 |
| 134 | pytorch-dtypes-and-devices 2.4 | Scale a block to MXFP4 | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |
| 135 | pytorch-dtypes-and-devices 2.5 | Pack two 4-bit codes and compare the formats | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |

### 10. Maths: Change and Chance (`maths-change-and-chance`): lessons 136 to 143

#### Chapter 1: Slopes, Growth and Probability Lists

Chapter goal: By the end you can measure a straight line's slope as rise divided by run and compute a million slopes at once on the simulated GPU, counting from the launch records that one line of arithmetic became three launches; compute values that grow by the same factor each step and use exp, on the CPU and as float32 GPU tensors, predicting the GPU memory a series holds and seeing where float32 rounding stops (1 + 1/n) to the power n approaching e; check that a list of probabilities is valid, also for up to a million entries on the GPU, reading from each sum's launch record how a reduction gives a few workgroups whose work-items each add up many entries; and draw random outcomes that appear about as often as their probabilities say, measuring how the gap shrinks as the number of draws grows, drawing a million outcomes on the GPU that equal the CPU draws one for one, predicting the bytes of the comparison table the draws rest on and reading how the comparison's workgroups grow with the draws and how many of the 256 compute units it could occupy.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 136 | maths-change-and-chance 1.1 | Measure a slope | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 137 | maths-change-and-chance 1.2 | Grow by repeated multiplying | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 138 | maths-change-and-chance 1.3 | Read a probability list | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 139 | maths-change-and-chance 1.4 | Sample from a list | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |

#### Chapter 2: The Natural Logarithm

Chapter goal: By the end you can take the natural logarithm of numbers above one, of one itself and of numbers between zero and one, say which give negative results, and undo each with exp, then take the logarithms of a million numbers on the simulated GPU, say what it gives for zero and negative numbers, and compare from the launch records of your run how many instructions each wave ran for a logarithm and for an add.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 140 | maths-change-and-chance 2.1 | Meet the logarithm | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |

#### Chapter 3: Slopes of Curves

Chapter goal: By the end you can estimate a curve's slope at a point from two nearby points that move closer, and at a million points at once in float32 on the simulated GPU, finding the step size below which rounding makes the estimate worse and showing from the launch records that the step size changes the accuracy, not the launches; and report one slope per input for a function of two inputs, also at a million points on the GPU, predicting and checking the memory the nudged copies of the inputs take; and find the slope of a function made of two steps with the chain rule, checked against nudged estimates at a million points on the GPU.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 141 | maths-change-and-chance 3.1 | Measure a curve's slope | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 142 | maths-change-and-chance 3.2 | Take one slope per input | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 143 | maths-change-and-chance 3.3 | Chain slopes through two steps | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |

### 11. Maths: Averages and Plots (`maths-averages-and-plots`): lessons 144 to 149

#### Chapter 1: Sequence Probability, Averages, Spread and Plots

Chapter goal: By the end you can find the probability of a sequence of steps by multiplying step probabilities, also for a million sequences on the simulated GPU, predicting the bytes the step table and the scores take, and say which of two sentences a table of next-word probabilities makes more likely, scoring 65,536 sentences on the GPU in two kernels, a look-up and a product; compute an expected value and check it against the average of many samples, averaging a million samples on the GPU in one mean reduction; compute the variance and standard deviation of several runs, also for a million groups on the GPU, comparing the launches of the step-by-step way with PyTorch's one-launch variance; and draw one or two curves as a labelled line plot saved to a file, plotting the workgroups of your GPU adds against their size and reporting where two curves, among them a float32 GPU running total made by a scan kernel and the exact one, first differ by more than a set amount; and put a 95% confidence interval around the mean of a few runs with the sample standard deviation, the standard error and a t value, and count on a million simulated experiments on the GPU how often it holds the true mean.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 144 | maths-averages-and-plots 1.1 | Multiply step probabilities | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 145 | maths-averages-and-plots 1.2 | Average over many trials | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 146 | maths-averages-and-plots 1.3 | Measure run-to-run spread | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 147 | maths-averages-and-plots 1.4 | Plot a curve | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 148 | maths-averages-and-plots 1.5 | Compare two curves | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 149 | maths-averages-and-plots 1.6 | Put an interval around a mean | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |

### 12. PyTorch: Computing With Tensors (`pytorch-computing-with-tensors`): lessons 150 to 157

#### Chapter 1: Matrix Products and Softmax

Chapter goal: By the end you can multiply two matrices on the simulated GPU, predict the shape of the result, transpose a matrix to make a product fit, read from a launch record that a product is one matrix kernel, how many workgroups it became and at most how many of the GPU's 256 compute units they could occupy, predict from the matrix kernel's tile size how many workgroups a product needs, and turn a row or a batch of rows into probabilities that sum to one on the GPU, counting the kernels a hand-written softmax launches against PyTorch's own, seeing that PyTorch picks another softmax kernel for long rows and predicting the waves its short-row kernel runs.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 150 | pytorch-computing-with-tensors 1.1 | Multiply matrices | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 151 | pytorch-computing-with-tensors 1.2 | Compute softmax | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |

#### Chapter 2: Activation Functions

Chapter goal: By the end you can apply an activation function to every element of a GPU tensor, count from the launch records the kernels a hand-written SiLU launches against PyTorch's one, and predict the workgroups an elementwise kernel needs for n numbers.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 152 | pytorch-computing-with-tensors 2.1 | Apply activations | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |

#### Chapter 3: Batched Products and Gradients

Chapter goal: By the end you can multiply a batch of matrices on the GPU in one call and predict and count that it is one matrix kernel launch, have PyTorch record the operations applied to a GPU tensor and show that recording adds no GPU kernel, compute a gradient on the GPU and show that backward launches kernels of its own, show that a second backward call adds to the gradient and that clearing it gives back the GPU memory you predict, run a computation without recording to show that no gradient can then be asked for and that the GPU then keeps none of the bytes you predict backward would need, and work out by hand the two gradients of a matrix product, dX = dY·Wᵀ and dW = Xᵀ·dY, matching autograd on the GPU and counting the two matrix products backward runs.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 153 | pytorch-computing-with-tensors 3.1 | Batch matrix products | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 154 | pytorch-computing-with-tensors 3.2 | Record operations | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 155 | pytorch-computing-with-tensors 3.3 | Call backward | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 156 | pytorch-computing-with-tensors 3.4 | Stop gradient tracking | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 157 | pytorch-computing-with-tensors 3.5 | Work out a matrix product's gradients | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |

### 13. LLM Basics (`llm-basics`): lessons 158 to 172

#### Chapter 1: Tokens, Model Files and the Generation Loop

Chapter goal: By the end you can make a prompt grow one piece at a time with a stand-in and with a tiny model whose weights sit on the simulated GPU, split text into tokens and turn tokens into IDs and back, put token IDs on the GPU as a tensor or a padded batch and predict the GPU memory they take in 512-byte blocks, read a model's layer count, hidden size and vocabulary size from its config and check them against its token embedding on the GPU, list the weight tensors in its file and check the GPU memory they take, read the scores the model on the GPU gives every possible next token, match them with the CPU's and count the kernel launches of a forward pass, pick the top-scoring token from a list and on the GPU, and generate a reply in a loop on the GPU while predicting the forward passes and the tokens they process.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 158 | llm-basics 1.1 | Meet an LLM | 12 How an LLM Computes | simulator-gpu | 1 |
| 159 | llm-basics 1.2 | Split text into tokens | 12 How an LLM Computes | simulator-gpu | 2 |
| 160 | llm-basics 1.3 | Encode and decode IDs | 12 How an LLM Computes | simulator-gpu | 2 |
| 161 | llm-basics 1.4 | Read a model config | 12 How an LLM Computes | simulator-gpu | 1 |
| 162 | llm-basics 1.5 | List weight tensors | 12 How an LLM Computes | simulator-gpu | 2 |
| 163 | llm-basics 1.6 | Read next-token logits | 12 How an LLM Computes | simulator-gpu | 2 |
| 164 | llm-basics 1.7 | Pick the top token | 12 How an LLM Computes | simulator-gpu | 2 |
| 165 | llm-basics 1.8 | Loop for n tokens | 12 How an LLM Computes | simulator-gpu | 2 |

#### Chapter 4: How an LLM Runs and Trains

Chapter goal: By the end you can compute one token's attention over the tokens up to it and read a config's attention heads, count a chat's tokens against a model's context window and size and allocate its KV cache, split a request into its prefill and decode phases and read its time to first token and time per output token, batch several requests and count the passes batching saves, count a matrix product's FLOPs and bytes and say whether it is compute-bound or memory-bound on a roofline, split a matrix product across two devices and check it against one, and write one training step that makes the loss fall.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 166 | llm-basics 4.1 | Meet attention: queries, keys, values and heads | 12 How an LLM Computes | simulator-gpu | 1 |
| 167 | llm-basics 4.2 | Fit a chat in the context window and size its KV cache | 12 How an LLM Computes | simulator-gpu | 1 |
| 168 | llm-basics 4.3 | Split a request into prefill and decode | 12 How an LLM Computes | simulator-gpu | 1 |
| 169 | llm-basics 4.4 | Batch several requests | 12 How an LLM Computes | simulator-gpu | 1 |
| 170 | llm-basics 4.5 | Count work and bytes: compute-bound or memory-bound | 12 How an LLM Computes | simulator-gpu | 1 |
| 171 | llm-basics 4.6 | Split work across devices | 12 How an LLM Computes | simulator-multi | 1 |
| 172 | llm-basics 4.7 | Write one training step | 12 How an LLM Computes | simulator-gpu | 1 |

### 14. Triton Kernels (`triton-kernels`): lessons 173 to 198

#### Chapter 1: Check a Kernel, Strides and Block Size

Chapter goal: By the end you can show whether a kernel matches the same calculation in PyTorch within a tolerance and that the reference ran as its own PyTorch kernel, write a kernel that reads every second element of an array through a stride and compare its load instructions with a stride-1 read, choose a kernel's block size from the instruction count of the launch record named after it after checking the result does not change, and pass the block size as a compile-time constant and show which values add a new compiled version of the kernel.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 173 | triton-kernels 1.1 | Check against PyTorch | 9 Kernel Testing & Debugging | simulator-gpu | 1 |
| 174 | triton-kernels 1.2 | Handle strides | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 175 | triton-kernels 1.3 | Choose a block size | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 176 | triton-kernels 1.4 | Pass compile-time constants | 6 Triton Kernel Authoring | simulator-gpu | 1 |

#### Chapter 2: Elementwise Fusion

Chapter goal: By the end you can write single-pass kernels for scale-and-bias, sigmoid, SiLU and SwiGLU and show from the launch records that each fused kernel is one launch where PyTorch's version is two, compute from array sizes and dtypes how many bytes a fused kernel reads and writes compared with its unfused version and check the difference against the temporary tensor the unfused version allocates on the simulated GPU, and show from the records named after the kernels which instruction class the fusion cut most.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 177 | triton-kernels 2.1 | Fuse scale and bias | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 178 | triton-kernels 2.2 | Write SiLU | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 179 | triton-kernels 2.3 | Fuse SwiGLU | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 180 | triton-kernels 2.4 | Count bytes moved | 1 Instruction-Level Measurement | simulator-gpu | 1 |
| 181 | triton-kernels 2.5 | Compare two instruction mixes | 1 Instruction-Level Measurement | simulator-gpu | 1 |

#### Chapter 3: Row Sums, Maxima and Normalization

Chapter goal: By the end you can write kernels in which each program works on one row of a matrix, launched as one workgroup per row, to sum it, find its largest value while counting the barriers Triton adds to combine it across the waves of a workgroup, rescale it with RMSNorm checked against PyTorch as one launch against PyTorch's several and fuse the residual add and weight into that launch, and take a softmax that cannot overflow, show which rows overflow in a kernel that can and that the stable kernel runs more instructions per wave in the same launch, and report how far a sum of BF16 values lands from the exact answer with a 32-bit accumulator and with a BF16 one and that the two compile to different instructions.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 182 | triton-kernels 3.1 | Sum a row | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 183 | triton-kernels 3.2 | Take a row max | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 184 | triton-kernels 3.3 | Write RMSNorm | 6 Triton Kernel Authoring | simulator-gpu | 2 |
| 185 | triton-kernels 3.4 | Write stable softmax | 8 LLM Operator Kernels | simulator-gpu | 2 |
| 186 | triton-kernels 3.5 | Accumulate in FP32 | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |

#### Chapter 4: A Tiled Matrix Product

Chapter goal: By the end you can split a matrix into tiles and compute each tile's row and column offsets, launched as one workgroup per tile, and write a matrix product in Triton that walks the shared dimension one tile at a time with loads that grow with the passes, multiplies tiles with tl.dot into an accumulator while counting the MFMA instructions that carried its 2 x M x N x K operations, and masks tiles that hang over the edge so any matrix size works with whole tiles.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 187 | triton-kernels 4.1 | Index 2D tiles | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 188 | triton-kernels 4.2 | Loop over K | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 189 | triton-kernels 4.3 | Multiply with tl.dot | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |
| 190 | triton-kernels 4.4 | Handle ragged edges | 6 Triton Kernel Authoring | simulator-gpu | 1 |

#### Chapter 5: Testing Kernels

Chapter goal: By the end you can write pytest tests that compare a kernel with PyTorch and check from the launch records that it launched once, cover sizes of one, exactly one block and one past a block with a check that fails a faulty kernel only at one past a block, the first size that launches a second program, use float32 and BF16 tolerances that pass a correct kernel and fail one with a planted error and see that the BF16 build runs other instructions, and feed extreme values to check the output has no NaN or infinity with the same launch as an ordinary input.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 191 | triton-kernels 5.1 | Build a test harness | 9 Kernel Testing & Debugging | simulator-gpu | 1 |
| 192 | triton-kernels 5.2 | Sweep edge shapes | 9 Kernel Testing & Debugging | simulator-gpu | 1 |
| 193 | triton-kernels 5.3 | Set dtype tolerances | 9 Kernel Testing & Debugging | simulator-gpu | 1 |
| 194 | triton-kernels 5.4 | Catch NaN and Inf | 9 Kernel Testing & Debugging | simulator-gpu | 1 |

#### Chapter 6: Compile Errors, Waves, Tile Size and the Interpreter

Chapter goal: By the end you can fix kernels that fail to compile by reading Triton's error messages so that each compiles to one version, change num_warps and check your predicted workgroup size and waves per program against the simulator's kernel log, set a matrix-product kernel's default tile size from the instruction counts of its launch records, as a stand-in for speed, among the tile sizes whose programs fill the GPU's compute units, predicting each run's programs from the tile size, and find a kernel's wrong offset by printing from inside it under Triton's interpreter.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 195 | triton-kernels 6.1 | Fix compile errors | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 196 | triton-kernels 6.2 | Set the wave count | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 197 | triton-kernels 6.3 | Pick a tile size | 1 Instruction-Level Measurement | simulator-gpu | 1 |
| 198 | triton-kernels 6.4 | Debug in the interpreter | 9 Kernel Testing & Debugging | simulator-gpu | 1 |

### 15. C++ and GPU Kernels (`cpp-and-gpu-kernels`): lessons 199 to 216

#### Chapter 1: First C++ Programs

Chapter goal: By the end you can compile and run a one-file C++ program with g++ and a one-file GPU program with the GPU compiler and read its launch's workgroups from its launch record, print text and numbers and a report of a real launch whose work-item count comes from its launch record, write loops and branches and port a Python loop-and-if program to C++ on the CPU, then functions with typed parameters and return values that are built for the CPU and the GPU and give the CPU's results when the simulated GPU runs them once per work-item, predict the waves a launch needs and check it against the wave numbers the work-items stored, see that functions called inside a kernel add no launch, and find and correct the first compiler error, including one only the GPU build gives, reading from the launch records that the repaired kernels ran.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 199 | cpp-and-gpu-kernels 1.1 | Compile a C++ program | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |
| 200 | cpp-and-gpu-kernels 1.2 | Print values | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |
| 201 | cpp-and-gpu-kernels 1.3 | Loop and branch | 10 HIP C++ & CUDA Portability | pod-only | 2 |
| 202 | cpp-and-gpu-kernels 1.4 | Read compiler errors | 10 HIP C++ & CUDA Portability | simulator-gpu | 2 |
| 203 | cpp-and-gpu-kernels 1.5 | Split into functions | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |

#### Chapter 2: Types, Pointers and Arrays

Chapter goal: By the end you can declare integer, floating-point and boolean variables, show which assignments inside a GPU kernel the compiler rejects and which instructions a type gives, report each basic type's size in bytes and match it to the width of the GPU's loads, store a variable's address in a pointer and find how many bytes apart the elements of an array lie, read and change variables through pointers and return a fallback value for a null pointer, and read and write fixed-size arrays in a loop without leaving their bounds, showing for each that the simulated GPU, running your functions once per work-item, gives the CPU's results, and reading from the launch records the loads and stores each wave runs.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 204 | cpp-and-gpu-kernels 2.1 | Declare typed variables | 10 HIP C++ & CUDA Portability | simulator-gpu | 2 |
| 205 | cpp-and-gpu-kernels 2.2 | Size the basic types | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |
| 206 | cpp-and-gpu-kernels 2.3 | Take an address | 10 HIP C++ & CUDA Portability | pod-only | 1 |
| 207 | cpp-and-gpu-kernels 2.4 | Follow a pointer | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |
| 208 | cpp-and-gpu-kernels 2.5 | Index a raw array | 10 HIP C++ & CUDA Portability | simulator-gpu | 2 |

#### Chapter 3: First HIP Kernels

Chapter goal: By the end you can compile a C++ program with hipcc and run it on the simulated GPU to print the GPU's name, the number of GPUs and the architecture it reports, copy an array to GPU memory and back unchanged, find both copies in the HIP runtime's log and see from its elements' addresses that its floats lie 4 bytes apart, write a HIP kernel that adds two arrays one element per thread, check it against the CPU and read its workgroups and waves from the launch records, guard a kernel whose array does not fill its last block and see the guarded store run only in the waves that hold an element, and rewrite a ten-line CUDA kernel as HIP and find its launch call in the runtime's log.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 209 | cpp-and-gpu-kernels 3.1 | Compile with hipcc | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |
| 210 | cpp-and-gpu-kernels 3.2 | Copy data to the GPU | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |
| 211 | cpp-and-gpu-kernels 3.3 | Write a HIP kernel | 10 HIP C++ & CUDA Portability | simulator-gpu | 2 |
| 212 | cpp-and-gpu-kernels 3.4 | Rewrite a CUDA kernel as HIP | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |

#### Chapter 4: Launch Grids, CUDA Calls, Wave Functions and Graphs

Chapter goal: By the end you can choose a block size and a grid size so that every array element is covered exactly once and read both from the kernel log, rename a host program's CUDA runtime calls to their HIP names from a lookup table and with hipify-perl so that it compiles with hipcc, prints the expected output and makes HIP's calls in the runtime's log, reduce across a 64-lane wave with lane shuffles and HIP's one-call reduction and read their lane moves from the launch record and the assembly, and capture ten launches into a HIP graph that replays with one call.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 213 | cpp-and-gpu-kernels 4.1 | Launch over a grid | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |
| 214 | cpp-and-gpu-kernels 4.2 | Map CUDA calls to HIP | 10 HIP C++ & CUDA Portability | simulator-gpu | 2 |
| 215 | cpp-and-gpu-kernels 4.3 | Reduce across a wave | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |
| 216 | cpp-and-gpu-kernels 4.4 | Capture launches in a HIP graph | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |

### 16. From Framework to GPU (`from-framework-to-gpu`): lessons 217 to 229

#### Chapter 1: Families, the Main Chain and What a Framework Loads

Chapter goal: By the end you can say in plain words what ROCm, HIP and ROCr are, find how ROCm is installed on the lab image and which ROCm packages PyTorch requires, follow the main chain of libraries from PyTorch's GPU library through hipBLASLt, HIP and ROCr to the driver interface, show that importing PyTorch loads every math library while kernel files arrive only when a matrix product of each dtype first runs on the simulated GPU, and sort ROCm's components into eight families and find each one's file or show that it is absent.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 217 | from-framework-to-gpu 1.1 | Find how ROCm is installed | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 218 | from-framework-to-gpu 1.2 | Follow the main chain to the GPU | 3 GPU Architecture & Execution Model | pod-only | 1 |
| 219 | from-framework-to-gpu 1.3 | See what a running framework loads | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 220 | from-framework-to-gpu 1.4 | Map the ROCm families | 3 GPU Architecture & Execution Model | pod-only | 1 |

#### Chapter 2: The Runtime Path From a Call to a Kernel

Chapter goal: By the end you can follow one float32 matrix product through hipBLASLt's and the HIP runtime's logs to the code-object files it opens, the Cijk_ kernel it finds and its launch, and switch it to rocBLAS, name the library or framework that produced each kernel of a PyTorch program and of a vLLM engine and prove it from that library's own files, count what the engine loads at each step, show where the simulator, rocminfo and the profiler hooks attach to the stack and which tools (amd-smi, rocm-smi, rocprofv3) need a real GPU, show how Triton, AITER and MoRI keep compiled kernels in caches keyed by architecture and versions and what a cache pointed at the wrong folder does, and replay a TunableOp tuning file that changes the kernel a matrix product runs.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 221 | from-framework-to-gpu 2.1 | Trace one call from PyTorch to a kernel | 3 GPU Architecture & Execution Model | simulator-gpu | 2 |
| 222 | from-framework-to-gpu 2.2 | Name the library behind each kernel | 3 GPU Architecture & Execution Model | simulator-gpu | 3 |
| 223 | from-framework-to-gpu 2.3 | Find where the tools attach | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 224 | from-framework-to-gpu 2.4 | Ship compiled-kernel caches | 3 GPU Architecture & Execution Model | simulator-multi | 2 |
| 225 | from-framework-to-gpu 2.5 | Replay a TunableOp tuning file | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |

#### Chapter 3: Build Paths and Library Dependencies

Chapter goal: By the end you can list the steps by which hipcc and Triton's AMD backend turn source into a gfx950 code object and read the target from the code object and from the Triton cache, show that a build without gfx950 launches nothing on the gfx950 GPU, follow hipBLASLt's own dependencies: which libraries need it, what it needs, that a running matrix product has loaded all of them, and the kinds of gfx950 kernel files it reads at run time, and follow torch.compile to the fused Triton kernels it writes and launches.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 226 | from-framework-to-gpu 3.1 | Follow the hipcc and Triton compile paths | 4 GPU Assembly & Register Analysis | simulator-gpu | 2 |
| 227 | from-framework-to-gpu 3.2 | Follow hipBLASLt's own dependencies | 3 GPU Architecture & Execution Model | simulator-gpu | 2 |
| 228 | from-framework-to-gpu 3.3 | Follow torch.compile to the Triton it writes | 6 Triton Kernel Authoring | simulator-gpu | 1 |

#### Chapter 4: CUDA Names on AMD Hardware

Chapter goal: By the end you can map CUDA and NVIDIA names for GPU hardware and tools to their AMD counterparts, say which pair differs in size, check the AMD wave size and LDS size on the simulated GPU, and widen a 32-lane mask from CUDA code to the 64 lanes of a wave.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 229 | from-framework-to-gpu 4.1 | Map CUDA names to AMD hardware and tools | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |

### 17. ROCm Troubleshooting (`rocm-troubleshooting`): lessons 230 to 232

#### Chapter 1: HIP Logs, Blocking Launches and Errors

Chapter goal: By the end you can turn on HIP logging to find the first log line that reports a failure, use blocking launches to make a failing program stop at the faulty kernel launch instead of running on, and write a function that returns the error code and cause of a HIP error message and use it on the live HIP log of a program that asks the simulated GPUs for a device that does not exist.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 230 | rocm-troubleshooting 1.1 | Raise HIP log levels | 9 Kernel Testing & Debugging | simulator-gpu | 1 |
| 231 | rocm-troubleshooting 1.2 | Force blocking launches | 9 Kernel Testing & Debugging | simulator-gpu | 1 |
| 232 | rocm-troubleshooting 1.3 | Read runtime errors | 9 Kernel Testing & Debugging | simulator-multi | 1 |

### 18. GPU Architecture (`gpu-architecture`): lessons 233 to 267

#### Chapter 1: Resident Waves, Memory Levels and Instruction Names

Chapter goal: By the end you can compute the resident waves a compute unit and the whole GPU hold from the simulated GPU's configuration and what share of them real launches could fill, find with a step model how many resident waves hide a memory wait and how large a launch must be to give every SIMD unit that many, order the GPU's memory levels by size, say who can see each one (a lane, a wave, a workgroup, a compute unit, an XCD or the whole GPU) and place a tensor whose bytes you predicted and checked against the GPU memory counter, and read any line of a kernel listing (its mnemonic, whether it acts once per wave or once per lane, its operands, registers including accumulation registers, and data type, and the shape, types and FLOPs in an MFMA name, whose one execution is one wave on one of the GPU's 1,024 matrix cores), checking each against the compiler's listing and the instruction-mix record of a real kernel run on the simulated GPU.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 233 | gpu-architecture 1.1 | Count waves per SIMD | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 234 | gpu-architecture 1.2 | Hide memory latency | 3 GPU Architecture & Execution Model | simulator-gpu | 2 |
| 235 | gpu-architecture 1.3 | Climb the memory pyramid | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 236 | gpu-architecture 1.4 | Read a mnemonic | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |
| 237 | gpu-architecture 1.5 | Tell scalar from vector | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |
| 238 | gpu-architecture 1.6 | Name the operands | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |
| 239 | gpu-architecture 1.7 | Decode a type suffix | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |
| 240 | gpu-architecture 1.8 | Decode an MFMA name | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |

#### Chapter 2: Program Counter, EXEC Masks and Occupancy

Chapter goal: By the end you can compute the EXEC mask that switches off unused lanes and check it against the masks the simulated GPU held, follow the program counter through a listing with a jump and predict how many waves of a real launch skip a guarded block, show from instruction-mix records that a masked instruction still costs its wave one execution and that a divergent wave runs both sides of an if/else, whose then-side EXEC mask equals the wave's ballot of the condition, compute a kernel's vector register bytes, its occupancy (registers given in granules of 8, accumulation registers included) and the resource that limits it, for made-up kernels and for real builds whose register counts, LDS bytes and occupancy the compiler reports, and tell from a listing and a launch record a wave-uniform scalar branch, a divergent branch that saves and restores EXEC, and a select.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 241 | gpu-architecture 2.1 | Mask lanes with EXEC | 4 GPU Assembly & Register Analysis | simulator-gpu | 2 |
| 242 | gpu-architecture 2.2 | Track the program counter | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |
| 243 | gpu-architecture 2.3 | Trace a divergent wave | 4 GPU Assembly & Register Analysis | simulator-gpu | 2 |
| 244 | gpu-architecture 2.4 | Give each lane registers | 2 Efficiency Estimates & Roofline | simulator-gpu | 1 |
| 245 | gpu-architecture 2.5 | Compute wave occupancy | 2 Efficiency Estimates & Roofline | simulator-gpu | 1 |
| 246 | gpu-architecture 2.6 | Find the binding limiter | 2 Efficiency Estimates & Roofline | simulator-gpu | 2 |
| 247 | gpu-architecture 2.7 | Keep branches wave-uniform | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |

#### Chapter 3: Loads, Spills and LDS Banks

Chapter goal: By the end you can find a listing's global and buffer loads and stores and predict the global-class instructions each wave of a real launch executes, find and count the spill stores and loads of kernels you build with too few registers, read where each kind of spill goes (vector registers to per-lane scratch memory, scalar registers into vector register lanes, never the LDS) and that the spilled builds still compute the same results, predict from a listing which LDS instructions a launch executes and how many times and show that each workgroup reads back only its own LDS values, compute which LDS bank a 32-bit access falls in and confirm from a launch record that one wave's 64 addresses are one LDS store, count bank conflicts and remove them by padding or by an XOR swizzle, seeing that a conflict adds no instruction and predicting the LDS bytes the padding costs, and count the 128-byte cache lines one wave's load touches for neighbouring and strided addresses, each checked against the listings and launch records of runs on the simulated GPU.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 248 | gpu-architecture 3.1 | Find loads and stores | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |
| 249 | gpu-architecture 3.2 | Spot a register spill | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |
| 250 | gpu-architecture 3.3 | Share data in LDS | 5 LDS & Synchronization | simulator-gpu | 2 |
| 251 | gpu-architecture 3.4 | Map addresses to banks | 5 LDS & Synchronization | simulator-gpu | 1 |
| 252 | gpu-architecture 3.5 | Avoid bank conflicts | 5 LDS & Synchronization | simulator-gpu | 2 |
| 253 | gpu-architecture 3.6 | Coalesce global loads | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |
| 254 | gpu-architecture 3.7 | See where spills go | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |

#### Chapter 4: Waits, Barriers and Races

Chapter goal: By the end you can track a wave's wait counter through a listing, find the loads pending at a real kernel's first wait and predict its launch's wait executions, choose the listing whose wait sits before the first use of the loaded data and find the same placement in the compiler's own listing, say where a barrier must go so LDS stores finish before any load, find the s_waitcnt lgkmcnt(0) the compiler puts before it and predict its executions from a listing and the waves, map CUDA's synchronization calls to what gfx950 has, read a race from the simulator's race detector report on standard error, write or repair a kernel that shares an array so the detector's report comes back clean, triage four kernels against a do's-and-don'ts checklist from listings, spill notes, worked-out addresses and race reports, sum numbers across workgroups with one atomic per workgroup and with a second kernel, counting the atomics each runs, and pick the narrowest memory scope an atomic needs from who reads its result, telling each scope from the cache instructions it adds in the compiler's listing.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 255 | gpu-architecture 4.1 | Count pending loads | 5 LDS & Synchronization | simulator-gpu | 1 |
| 256 | gpu-architecture 4.2 | Place a wait | 5 LDS & Synchronization | simulator-gpu | 1 |
| 257 | gpu-architecture 4.3 | Synchronize with a barrier | 5 LDS & Synchronization | simulator-gpu | 1 |
| 258 | gpu-architecture 4.4 | Catch a race | 5 LDS & Synchronization | simulator-gpu | 2 |
| 259 | gpu-architecture 4.5 | Share memory in a workgroup | 10 HIP C++ & CUDA Portability | simulator-gpu | 2 |
| 260 | gpu-architecture 4.6 | Find a missing barrier | 5 LDS & Synchronization | simulator-gpu | 3 |
| 261 | gpu-architecture 4.7 | Reduce with one atomic per workgroup | 5 LDS & Synchronization | simulator-gpu | 1 |
| 262 | gpu-architecture 4.8 | Pick an atomic's memory scope | 5 LDS & Synchronization | simulator-gpu | 1 |

#### Chapter 5: Bandwidth, Peak FLOPs and the Roofline

Chapter goal: By the end you can compute a GPU's memory bandwidth from its bus width and transfer rate, a matrix multiply's arithmetic intensity in FLOPs per byte and how it grows with size, the FLOPs a matrix multiply carries counted from its matrix-core instructions, and the seconds a count of FLOPs or of bytes would take at a GPU's peak, and use the ridge point to say whether a kernel is limited by memory or by compute and to find the smallest matrix multiply that is limited by compute, taking the bytes of additions and matrix multiplies you run on the simulated GPU from the growth of its memory counter, and count a matrix multiply's output tiles and the rounds of workgroups they need on 256 compute units, checked against the workgroups of Triton matrix multiplies on the simulated GPU; every time is an estimate, nothing is timed.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 263 | gpu-architecture 5.1 | Derive memory bandwidth | 2 Efficiency Estimates & Roofline | simulator-gpu | 1 |
| 264 | gpu-architecture 5.2 | Compute arithmetic intensity | 2 Efficiency Estimates & Roofline | simulator-gpu | 2 |
| 265 | gpu-architecture 5.3 | Rate peak FLOPs | 2 Efficiency Estimates & Roofline | simulator-gpu | 1 |
| 266 | gpu-architecture 5.4 | Find the roofline ridge | 2 Efficiency Estimates & Roofline | simulator-multi | 2 |
| 267 | gpu-architecture 5.5 | Count rounds of workgroups | 2 Efficiency Estimates & Roofline | simulator-gpu | 1 |

### 19. Kernel Tuning and Triage (`kernel-tuning-and-triage`): lessons 268 to 289

#### Chapter 1: Read Your Own Kernel's Assembly

Chapter goal: By the end you can print a Triton kernel's final GPU assembly and find its load, add and store instructions and, in a matrix-product kernel, its MFMA instructions, predicting how often they run against the launch record, and its LDS loads and direct-to-LDS loads, seen running in the record, set waves per SIMD unit and the MFMA tile size by the register and instruction counts they give, compute the kernel's wave occupancy and the resource that limits it, and pipeline the K loop with num_stages, reading the direct-to-LDS loads, waits and LDS bytes each stage count gives, and load through a buffer descriptor in a HIP kernel and see lanes past the end of the buffer read 0.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 268 | kernel-tuning-and-triage 1.1 | Read AMDGCN assembly | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |
| 269 | kernel-tuning-and-triage 1.2 | Find MFMA instructions | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |
| 270 | kernel-tuning-and-triage 1.3 | Spot LDS loads | 5 LDS & Synchronization | simulator-gpu | 1 |
| 271 | kernel-tuning-and-triage 1.4 | Set waves per unit | 2 Efficiency Estimates & Roofline | simulator-gpu | 1 |
| 272 | kernel-tuning-and-triage 1.5 | Choose the instruction size | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |
| 273 | kernel-tuning-and-triage 1.6 | Compute your kernel's occupancy | 2 Efficiency Estimates & Roofline | simulator-gpu | 1 |
| 274 | kernel-tuning-and-triage 1.7 | Pipeline the K loop | 5 LDS & Synchronization | simulator-gpu | 1 |
| 275 | kernel-tuning-and-triage 1.8 | Load through a buffer descriptor in HIP | 5 LDS & Synchronization | simulator-gpu | 1 |

#### Chapter 2: Measure, Diff and Guard a Kernel

Chapter goal: By the end you can say which side of the data-center GPU's ridge point a kernel falls on, checking its operations and bytes against the MFMA and memory instructions of its launch record, and find the K at which a matrix product crosses it, rank a program's kernels by instructions executed with the unnamed records left out, replace costly math with cheaper exact forms by their transcendental instructions, registers and error in ULPs, remove a register spill by lowering waves_per_eu without changing the result, list the instruction names an option change or loop unrolling added or removed, save one kernel's instruction counts from its launch record as a baseline with a check that fails when a later run executes more instructions, shown on a supplied kernel and a changed version of it, key tuned configs by a hash of the kernel's text and accept a config only on a bit-exact output, gate an agent-written kernel with seeded random cases, and read a rocprof-compute analysis of a profile recorded on a real GPU.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 276 | kernel-tuning-and-triage 2.1 | Place on the roofline | 2 Efficiency Estimates & Roofline | simulator-gpu | 2 |
| 277 | kernel-tuning-and-triage 2.2 | Rank kernels by instructions | 1 Instruction-Level Measurement | simulator-gpu | 1 |
| 278 | kernel-tuning-and-triage 2.3 | Replace costly math | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |
| 279 | kernel-tuning-and-triage 2.4 | Remove a register spill | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |
| 280 | kernel-tuning-and-triage 2.5 | Diff two assemblies | 4 GPU Assembly & Register Analysis | simulator-gpu | 1 |
| 281 | kernel-tuning-and-triage 2.6 | Record an instruction baseline | 1 Instruction-Level Measurement | simulator-gpu | 1 |
| 282 | kernel-tuning-and-triage 2.7 | Gate on a regression | 9 Kernel Testing & Debugging | simulator-gpu | 2 |
| 283 | kernel-tuning-and-triage 2.8 | Pin a tuned config by kernel text | 9 Kernel Testing & Debugging | simulator-gpu | 1 |
| 284 | kernel-tuning-and-triage 2.9 | Gate an agent-written kernel | 9 Kernel Testing & Debugging | simulator-gpu | 1 |
| 285 | kernel-tuning-and-triage 2.10 | Read a real profile | 1 Instruction-Level Measurement | pod-only | 1 |

#### Chapter 3: Triage, Reduce and One-Command Checks

Chapter goal: By the end you can find the first step of a kernel pipeline that produces NaN by halving the search, seeing that each probe runs exactly the first k step kernels, cut a failing test's input down to the smallest shape that still fails in the same way, a one-workgroup launch, write one script that runs a kernel's tests and baseline check from a single command and prints one pass or fail, and stop a HIP kernel at a breakpoint and at a fault in ROCgdb and read a faulting wave's dump.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 286 | kernel-tuning-and-triage 3.1 | Triage a NaN | 9 Kernel Testing & Debugging | simulator-gpu | 1 |
| 287 | kernel-tuning-and-triage 3.2 | Run every check at once | 9 Kernel Testing & Debugging | simulator-gpu | 1 |
| 288 | kernel-tuning-and-triage 3.3 | Reduce a failing kernel | 9 Kernel Testing & Debugging | simulator-gpu | 1 |
| 289 | kernel-tuning-and-triage 3.4 | Debug a kernel fault with ROCgdb | 9 Kernel Testing & Debugging | simulator-gpu | 1 |

### 20. LLM Inference Mechanics (`llm-inference-mechanics`): lessons 290 to 305

#### Chapter 1: Temperature and Sampling

Chapter goal: By the end you can divide logits by a temperature and apply softmax on the simulated GPU to flatten or sharpen the probabilities, show from the launch records of your softmax that the temperature changes the numbers and not the GPU work, and build a sampled reply token by token from probabilities computed on the GPU and drawn on the CPU from a seeded generator, one CPU wait per token, that repeats with the same seed and changes with another.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 290 | llm-inference-mechanics 1.1 | Sharpen with temperature | 12 How an LLM Computes | simulator-gpu | 1 |
| 291 | llm-inference-mechanics 1.2 | Sample a token | 12 How an LLM Computes | simulator-gpu | 1 |

#### Chapter 2: Top-k Filtering

Chapter goal: By the end you can keep only the k most likely tokens of a probability row on the simulated GPU before sampling one, predict and measure that the filtered row takes the full row's GPU memory, and show with seeded draws and launch records what k = 1 and k equal to the vocabulary size change and what they do not.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 292 | llm-inference-mechanics 2.1 | Filter with top-k | 12 How an LLM Computes | simulator-gpu | 2 |

#### Chapter 5: Embeddings and Attention

Chapter goal: By the end you can read token IDs' rows from a model file's embedding table on the simulated GPU and check with the GPU memory counter the bytes the table and a prompt's embeddings take, show that one forward pass on the GPU returns logits for every prompt position and holds the whole grid in GPU memory, and compute attention on GPU tensors: score earlier tokens with dot products of query and key vectors, predicting the compute units the scores product could occupy and checking them in its launch record, turn the scores into weights with a softmax that is one workgroup however long the row, average the value vectors, predict and measure how the memory of the attention weights grows with the context, and rotate queries and keys by their positions so that a score depends only on how far apart two tokens are, counting the launches the rotation adds.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 293 | llm-inference-mechanics 5.1 | Look up token embeddings | 12 How an LLM Computes | simulator-gpu | 2 |
| 294 | llm-inference-mechanics 5.2 | Read logits per position | 12 How an LLM Computes | simulator-gpu | 1 |
| 295 | llm-inference-mechanics 5.3 | Compute attention scores | 12 How an LLM Computes | simulator-gpu | 2 |
| 296 | llm-inference-mechanics 5.4 | Mix values by attention | 12 How an LLM Computes | simulator-gpu | 3 |
| 297 | llm-inference-mechanics 5.5 | Rotate queries and keys (RoPE) | 12 How an LLM Computes | simulator-gpu | 2 |

#### Chapter 6: Inside a Layer and the KV Cache

Chapter goal: By the end you can compute the parts of one layer on the simulated GPU, which are attention with a causal mask and several heads, a SwiGLU feed-forward block, and a router that sends each token to two of eight such blocks with outputs weighted by the gate scores beside a shared block, and count from launch records what masking, batching the heads, routing and batching the tokens change in the work the GPU launches and how many workgroups each feed-forward step became; keep keys and values in a KV cache of GPU tensors set aside in advance so that each new step computes one token, checking its memory with the GPU memory counter and the saved work in the launch records; store the cache in fixed-size blocks of one GPU pool tracked by a block table, measuring the memory the unused slots waste; follow one token through a whole layer, norms and residual adds included, against the model's own layer; and run a whole mixture-of-experts layer with its router scores, expert load, capacity and load-balancing loss, and the expert kernels an engine launches for it.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 298 | llm-inference-mechanics 6.1 | Mask future tokens | 12 How an LLM Computes | simulator-gpu | 2 |
| 299 | llm-inference-mechanics 6.2 | Split attention into heads | 12 How an LLM Computes | simulator-gpu | 2 |
| 300 | llm-inference-mechanics 6.3 | Open a feed-forward block | 12 How an LLM Computes | simulator-gpu | 1 |
| 301 | llm-inference-mechanics 6.4 | Route tokens to experts | 12 How an LLM Computes | simulator-gpu | 2 |
| 302 | llm-inference-mechanics 6.5 | Cache keys and values | 12 How an LLM Computes | simulator-gpu | 2 |
| 303 | llm-inference-mechanics 6.6 | Store the cache in blocks | 12 How an LLM Computes | simulator-gpu | 2 |
| 304 | llm-inference-mechanics 6.7 | Follow one token through a layer | 12 How an LLM Computes | simulator-gpu | 2 |
| 305 | llm-inference-mechanics 6.8 | Run a whole MoE layer | 12 How an LLM Computes | simulator-gpu | 2 |

### 21. Model Sizing (`model-sizing`): lessons 306 to 310

#### Chapter 1: Size a Model from Its Config

Chapter goal: By the end you can count a model's parameters component by component from its config, total and active for a mixture of experts, and check the count against its file header and the parameters placed on the simulated GPU; and turn parameters into bytes, GB and GiB at each number format, check a 16-bit load with the GPU memory counter, and work out how many GPUs a model's weights need by bytes.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 306 | model-sizing 1.1 | Count a dense model's parameters | 12 How an LLM Computes | simulator-gpu | 1 |
| 307 | model-sizing 1.2 | Count an MoE model's total and active parameters | 12 How an LLM Computes | simulator-gpu | 1 |
| 308 | model-sizing 1.3 | Turn parameters into memory and GPUs | 12 How an LLM Computes | simulator-gpu | 2 |

#### Chapter 2: Size the Cache and Quantized Weights

Chapter goal: By the end you can compute the KV cache bytes per token for full and grouped-query attention, the tokens that fit beside the weights, the bytes of a pass's logits and the matrix work per token, checking a KV cache, a logits grid and the output head's matrix product on the GPU, and say why tensor parallelism makes the GPU count a power of two and the context a per-GPU budget; and predict a model's memory before and after quantization from its bits per weight, scales and 512-byte blocks included, checked on the GPU memory counter.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 309 | model-sizing 2.1 | Size the KV cache, logits and work per token | 12 How an LLM Computes | simulator-gpu | 2 |
| 310 | model-sizing 2.2 | Predict memory before and after quantization | 12 How an LLM Computes | simulator-gpu | 2 |

### 22. Developer Tools (`developer-tools`): lessons 311 to 313

#### Chapter 1: Clone, Branch and Push With Git

Chapter goal: By the end you can copy a small GPU project's Git repository to your lab machine, list its folders and run its program on the simulated GPU, counting its addition's launch record, fix a setting on a new branch so that the program's result is held on the GPU while main still runs on the CPU, show what a branch holds that main does not and that its larger setting makes the GPU's addition run as more workgroups, and record the lab's GPUs with their identifiers on a branch, push it to a remote and read the report there.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 311 | developer-tools 1.1 | Clone a public repository | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |
| 312 | developer-tools 1.2 | Work on a branch | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 2 |
| 313 | developer-tools 1.3 | Push a branch | 11 Command Line, Git, Maths & Tensors | simulator-gpu | 1 |

### 23. LLM Kernels (`llm-kernels`): lessons 314 to 367

#### Chapter 1: Online Softmax

Chapter goal: By the end you can compute softmax over data that arrives in chunks, first in two passes with a running maximum and then in one pass by correcting the running sum whenever the maximum grows, from per-chunk results that supplied Triton kernels compute on the simulated GPU with one program per chunk, checking from the launch records the programs each launch runs and that one launch gives every chunk's maximum and sum, write online softmax as a Triton kernel that matches PyTorch and compare its load executions with a two-pass kernel's, test it on very large, very small and all-equal rows with tests that fail a kernel missing the rescale, seeing that extreme rows run the same launch, and work out softmax's backward pass for a row, matching autograd on the simulated GPU.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 314 | llm-kernels 1.1 | Keep a running max | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 315 | llm-kernels 1.2 | Rescale earlier sums | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 316 | llm-kernels 1.3 | Write online softmax | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 317 | llm-kernels 1.4 | Test extreme rows | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 318 | llm-kernels 1.5 | Work out softmax's backward pass | 8 LLM Operator Kernels | simulator-gpu | 1 |

#### Chapter 2: Tiled GEMM and Causal Attention

Chapter goal: By the end you can choose the MFMA instruction for a tile shape and dtype and confirm it is the one the compiler emits and the launch record executes for a tl.dot kernel, emulate a float32 product with three BF16 products and count their matrix instructions, write a tiled BF16 matrix product with an FP32 accumulator that matches PyTorch and predict its MFMA executions, pick matrix sizes that fill whole tiles from workgroup and MFMA counts, find a matrix product's transpose reads and wave-priority changes in its assembly, rotate queries and keys in one launch, and build a causal attention kernel in steps, each checked in its launch records or memory counters: masked scores whose matrix instructions grow with the vector size, softmax times values as two equal products, tiling over keys with online softmax so that no full score matrix appears at the peak, the output rescale and the instructions it adds, and separate ranges for fully visible, edge and skipped tiles that make fewer tile passes, count the tiles skipped and run fewer wave instructions.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 319 | llm-kernels 2.1 | Pick matrix instructions | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |
| 320 | llm-kernels 2.2 | Emulate FP32 with BF16 products | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |
| 321 | llm-kernels 2.3 | Write a tiled GEMM | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |
| 322 | llm-kernels 2.4 | Fill whole matrix tiles | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |
| 323 | llm-kernels 2.5 | Ping-pong and the transpose read | 5 LDS & Synchronization | simulator-gpu | 1 |
| 324 | llm-kernels 2.6 | Rotate queries and keys in one launch | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 325 | llm-kernels 2.7 | Compute the score matrix | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 326 | llm-kernels 2.8 | Apply softmax and values | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 327 | llm-kernels 2.9 | Tile over keys | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 328 | llm-kernels 2.10 | Rescale the output | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 329 | llm-kernels 2.11 | Split the causal loop | 8 LLM Operator Kernels | simulator-gpu | 1 |

#### Chapter 3: Attention Variants

Chapter goal: By the end you can change an attention kernel so several query heads share one key and value head, computing the bytes the sharing saves and matching them with the GPU memory counter, test it against PyTorch's attention pinned to its math path across shapes and dtypes with tests that fail a faulty kernel, name the kernel each of PyTorch's attention paths and flash_attn launch, make it read keys through a block table, seeing the loads the table adds, and store one latent vector per token instead of keys and values, folding the rebuild matrix into the query so the scores match, and compute the cache bytes per token for standard, shared and latent heads.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 330 | llm-kernels 3.1 | Share KV heads | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 331 | llm-kernels 3.2 | Test against PyTorch | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 332 | llm-kernels 3.3 | Name the attention kernel that ran | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 333 | llm-kernels 3.4 | Read paged keys | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 334 | llm-kernels 3.5 | Absorb the latent projection | 8 LLM Operator Kernels | simulator-gpu | 1 |

#### Chapter 4: Expert Routing Kernels

Chapter goal: By the end you can build the kernels that route tokens to experts, each checked in its launch records: pick each token's k highest-scoring experts in one launch, name the sort kernel PyTorch's top-k switches to as k grows, sort the tokens into one group per expert with an order that can be undone, pad each group to whole tiles and map each tile to its expert for a launch of one program per tile, multiply each group by its own expert's weights, padding rows included, keep the token counts on the GPU so the layer makes no host sync and can be captured as a graph, and add the SwiGLU step to the grouped GEMM's epilogue so it is one launch instead of four.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 335 | llm-kernels 4.1 | Pick top-k experts | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 336 | llm-kernels 4.2 | Choose a top-k algorithm by k | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 337 | llm-kernels 4.3 | Sort tokens by expert | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 338 | llm-kernels 4.4 | Pad to tile boundaries | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 339 | llm-kernels 4.5 | Write a grouped GEMM | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 340 | llm-kernels 4.6 | Keep expert counts on the GPU | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 341 | llm-kernels 4.7 | Fuse the activation | 8 LLM Operator Kernels | simulator-gpu | 1 |

#### Chapter 5: Decode, Backward and Persistent Kernels

Chapter goal: By the end you can split one decode token's attention over chunks of the KV cache and merge the parts with their log-sum-exp, decode through a shuffled block table, name AITER's decode kernels and the cache layout they need, compute FlashAttention's backward pass in three kernels that match autograd, build a block-masked FlexAttention kernel with torch.compile, run a matrix product as one persistent launch of 256 programs, with an atomic tile counter and as stream-K, and remap workgroups so that neighbouring tiles share one XCD, checking each in its launch records or the GPU runtime's log.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 342 | llm-kernels 5.1 | Split decode over the KV cache | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 343 | llm-kernels 5.2 | Decode through a block table | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 344 | llm-kernels 5.3 | Name AITER's decode kernels | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 345 | llm-kernels 5.4 | Write FlashAttention's backward pass | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 346 | llm-kernels 5.5 | Mask attention with FlexAttention | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 347 | llm-kernels 5.6 | Run persistent and stream-K kernels | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 348 | llm-kernels 5.7 | Keep neighbouring tiles on one die | 3 GPU Architecture & Execution Model | simulator-gpu | 1 |

#### Chapter 6: Decode GEMMs and Quantized GEMMs

Chapter goal: By the end you can split a skinny decode product along K over 32 workgroups and show that one row costs the matrix work of eight, quantize BF16 rows and blocks to FP8 bit-equal to PyTorch and multiply FP8 tiles with native FP8 matrix instructions, multiply BF16 activations by packed 4-bit weights with group scales, multiply MXFP4 blocks with the native scaled instruction and see it convert to BF16 at one wave, rotate blocks before 4-bit quantization to shrink an outlier's error, and price fusing activation quantization into a matrix product in repeated instructions against intermediate bytes.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 349 | llm-kernels 6.1 | Split a skinny GEMM along K | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 350 | llm-kernels 6.2 | Quantize to FP8 and multiply | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 2 |
| 351 | llm-kernels 6.3 | Multiply by 4-bit weights | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |
| 352 | llm-kernels 6.4 | Multiply MXFP4 blocks | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |
| 353 | llm-kernels 6.5 | Rotate before 4-bit quantization | 7 Matrix Core & Low-Precision Arithmetic | simulator-gpu | 1 |
| 354 | llm-kernels 6.6 | Price a fusion | 2 Efficiency Estimates & Roofline | simulator-gpu | 1 |

#### Chapter 7: Sparse and Long-Context Attention

Chapter goal: By the end you can compute attention over a kept-block list whose matrix instructions are exactly 48 per kept block pair, keep only a window of recent keys in a ring buffer with a learned sink logit or StreamingLLM's kept first tokens, matching full attention under the same mask with fixed KV bytes, score keys with a DeepSeek-style FP8 indexer whose key bytes grow eightfold with eight key heads, gather the top-k tokens or blocks and count their bytes and cache lines, and run linear attention whose state stays 8,448 bytes however long the sequence, its chunked form matching the recurrent one.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 355 | llm-kernels 7.1 | Skip blocks with a kept-block list | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 356 | llm-kernels 7.2 | Keep a sliding window and sinks | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 357 | llm-kernels 7.3 | Score keys with an indexer | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 358 | llm-kernels 7.4 | Select tokens or blocks | 8 LLM Operator Kernels | simulator-gpu | 1 |
| 359 | llm-kernels 7.5 | Keep a constant state | 8 LLM Operator Kernels | simulator-gpu | 1 |

#### Chapter 8: Gluon, FlyDSL and composable_kernel

Chapter goal: By the end you can write a kernel in Gluon with an explicit layout and an async copy into LDS, run FlyDSL's vector add after setting its target, decode a composable_kernel tile kernel's name from a launch record, and print which matrix elements each lane holds from a CK tile distribution.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 360 | llm-kernels 8.1 | Write a kernel in Gluon | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 361 | llm-kernels 8.2 | Write a kernel in FlyDSL | 6 Triton Kernel Authoring | simulator-gpu | 1 |
| 362 | llm-kernels 8.3 | Decode a CK tile kernel name | 10 HIP C++ & CUDA Portability | simulator-gpu | 1 |
| 363 | llm-kernels 8.4 | Map lanes with a tile distribution | 10 HIP C++ & CUDA Portability | pod-only | 1 |

#### Chapter 9: Ship the Kernel: Tests, Report and Pull Request

Chapter goal: By the end you can put a kernel, its tests and its baseline file into a kernel repository's layout and pass the one-command check there, build a before-and-after table of instruction counts, bytes moved, peak temporary bytes and test results from runs on the simulated GPU, and push the change as one commit on a branch with a pull request description that includes the table and the result of the change's tests; then, in the capstone, design, test and ship the backward pass of causal grouped-query attention with no scaffold.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 364 | llm-kernels 9.1 | Package the tests | 9 Kernel Testing & Debugging | simulator-gpu | 1 |
| 365 | llm-kernels 9.2 | Report the numbers | 1 Instruction-Level Measurement | simulator-gpu | 1 |
| 366 | llm-kernels 9.3 | Write the pull request | 9 Kernel Testing & Debugging | simulator-gpu | 2 |
| 367 | llm-kernels 9.4 | Design a causal grouped-query attention backward | 8 LLM Operator Kernels | simulator-gpu | 1 |

## 6. Totals

| Measure | Value |
|---|---|
| Lessons | 367 |
| Labs | 490 |
| Labs by kind | python 418, cpp 26, terminal 46 |
| Lessons by lab tag | simulator-gpu 287, simulator-multi 11, pod-only 69 |
| Lessons by number of labs | 1 lab: 265; 2 labs: 81; 3 labs: 21 |
| Courses | 23 |
| Chapters | 78 |

| No. | Course | Chapters | Lessons | Labs | Python labs | C++ labs | Terminal labs | simulator-gpu | simulator-multi | pod-only | First lesson |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Python Essentials for Agent Builders | 13 | 62 | 98 | 98 | 0 | 0 | 0 | 0 | 62 | 1 |
| 2 | Linux and Shell on a GPU Machine | 2 | 20 | 29 | 6 | 0 | 23 | 14 | 5 | 1 | 63 |
| 3 | The ROCm Stack | 1 | 5 | 6 | 2 | 0 | 4 | 5 | 0 | 0 | 83 |
| 4 | PyTorch: First Tensors | 1 | 4 | 4 | 4 | 0 | 0 | 3 | 1 | 0 | 88 |
| 5 | Your First GPU Kernel | 2 | 12 | 14 | 14 | 0 | 0 | 12 | 0 | 0 | 92 |
| 6 | PyTorch: Shapes | 3 | 5 | 8 | 8 | 0 | 0 | 5 | 0 | 0 | 104 |
| 7 | Maths: Bits and Matrices | 4 | 10 | 15 | 15 | 0 | 0 | 10 | 0 | 0 | 109 |
| 8 | GPU Work and Hardware | 2 | 9 | 11 | 11 | 0 | 0 | 8 | 1 | 0 | 119 |
| 9 | PyTorch: Dtypes and Devices | 2 | 8 | 14 | 14 | 0 | 0 | 8 | 0 | 0 | 128 |
| 10 | Maths: Change and Chance | 3 | 8 | 10 | 10 | 0 | 0 | 8 | 0 | 0 | 136 |
| 11 | Maths: Averages and Plots | 1 | 6 | 7 | 7 | 0 | 0 | 6 | 0 | 0 | 144 |
| 12 | PyTorch: Computing With Tensors | 3 | 8 | 11 | 11 | 0 | 0 | 8 | 0 | 0 | 150 |
| 13 | LLM Basics | 2 | 15 | 21 | 21 | 0 | 0 | 14 | 1 | 0 | 158 |
| 14 | Triton Kernels | 6 | 26 | 28 | 28 | 0 | 0 | 26 | 0 | 0 | 173 |
| 15 | C++ and GPU Kernels | 4 | 18 | 24 | 0 | 19 | 5 | 16 | 0 | 2 | 199 |
| 16 | From Framework to GPU | 4 | 13 | 19 | 19 | 0 | 0 | 10 | 1 | 2 | 217 |
| 17 | ROCm Troubleshooting | 1 | 3 | 3 | 1 | 0 | 2 | 2 | 1 | 0 | 230 |
| 18 | GPU Architecture | 5 | 35 | 47 | 42 | 3 | 2 | 34 | 1 | 0 | 233 |
| 19 | Kernel Tuning and Triage | 3 | 22 | 24 | 19 | 2 | 3 | 21 | 0 | 1 | 268 |
| 20 | LLM Inference Mechanics | 4 | 16 | 29 | 29 | 0 | 0 | 16 | 0 | 0 | 290 |
| 21 | Model Sizing | 2 | 5 | 8 | 8 | 0 | 0 | 5 | 0 | 0 | 306 |
| 22 | Developer Tools | 1 | 3 | 4 | 0 | 0 | 4 | 3 | 0 | 0 | 311 |
| 23 | LLM Kernels | 9 | 54 | 56 | 51 | 2 | 3 | 53 | 0 | 1 | 314 |
| | **Total** | **78** | **367** | **490** | **418** | **26** | **46** | **287** | **11** | **69** | |

## 7. Still to verify on the lab image

Lab lines on this path marked `UNTESTED:`: 15 labs in 15 lessons. Each check is one run on the lab image.

| No. | Lesson | Lab | Check owed |
|---|---|---|---|
| 70 | linux-and-shell-on-a-gpu-machine 1.8 Repeat commands with loops | lab 1 `loops-and-waits` | files/launch_size.sh and files/gpu_name.py on the lab image, and the timing of the wait step against the test's background writer |
| 71 | linux-and-shell-on-a-gpu-machine 1.9 Read JSON launch records with jq | lab 1 `read-launch-records` | jq in the bodha-amd-gpu-lab image, and that every instruction-mix record line on standard error is one JSON object starting with `{` that holds kernel_name and grid |
| 79 | linux-and-shell-on-a-gpu-machine 2.8 Run a script with options from Python | lab 1 `options-and-subprocess` | child Python processes started by the tests attaching to the simulated GPU beside the test's own process (developer-tools 3.1 lab 1 starts them the same way) |
| 80 | linux-and-shell-on-a-gpu-machine 2.9 Find text with Python regular expressions | lab 1 `regex-kernel-log` | files/kernel_log_b.txt (a second recording whose addresses differ) and logs.kernel_log on a Python GPU program under `rj-plugin logging |
| 81 | linux-and-shell-on-a-gpu-machine 2.10 Pass functions as values | lab 1 `functions-as-values` | gpu.sum_on with an empty list on the CPU (the total 0.0 case) |
| 82 | linux-and-shell-on-a-gpu-machine 2.11 Write a generator | lab 1 `lazy-gpu-chunks` | gpu.py's counter of sums (new for this lab) |
| 120 | gpu-work-and-hardware 1.2 Count the FLOPs of vector and matrix operations | lab 1 `count-flops` | the whole lab (new design): counting.py, the four counts and the GPU results were not run on the lab image |
| 130 | pytorch-dtypes-and-devices 1.3 Compare CPU and GPU results | lab 2 `tolerance-by-dtype` | the lab's own float32 then bfloat16 64 x 64 matrix product, its seconds and its lab and simulator peaks at gpu-large |
| 183 | triton-kernels 3.2 Take a row max | lab 1 `row-max` | the tests without the DPP-line check were not re-run on the lab image |
| 195 | triton-kernels 6.1 Fix compile errors | lab 1 `fix-compile-errors` | the messages Triton raises for broken_2 and broken_3 were not measured on the lab image |
| 215 | cpp-and-gpu-kernels 4.3 Reduce across a wave | lab 1 `wave-sum` | the build with -Wall -Wextra -Werror and -save-temps=obj (no warning from `__reduce_add_sync` or the saved temporaries; the listing's name and folder) has not been run on the lab image |
| 296 | llm-inference-mechanics 5.4 Mix values by attention | lab 3 `scale-by-root-d` | the 15% bands for 4,096 draws on the simulator, to be confirmed on one run |
| 343 | llm-kernels 5.2 Decode through a block table | lab 1 `paged-decode` | TODOs 4 and 5 (the decode and prefill roofline step) and files/gpu.json were not run on the lab image; their values are arithmetic |
| 345 | llm-kernels 5.4 Write FlashAttention's backward pass | lab 1 `flash-backward` | the guided scaffold (the five TODO signatures, block 32 and predicted_products) was not run on the lab image; the three-kernel design and its numbers were measured |
| 367 | llm-kernels 9.4 Design a causal grouped-query attention backward | lab 1 `causal-gqa-backward` | the whole lab: the causal grouped-query forward kernel, the reference design, the hidden tests, the T 80 case, the repository check and the counts were not run on the lab image; the counts are predicted from the llm-kernels 5.4 design |

Supplied programs, models and repositories these labs assume. The plan holds lab lines only; none of these is recorded as built.

| Kind | Item | Lessons that use it |
|---|---|---|
