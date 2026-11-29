# GPU Infrastructure Engineering

GPU node software, two-GPU jobs and failure triage on GPUs.

## 1. Card

**GPU Infrastructure Engineering.** Verify ROCm and the GPUs on an AMD node, run two-GPU jobs, triage failures and automate node checks, all on a simulated GPU.

- **178 lessons**, the first 57 from the existing Python course, **245 labs**, in **15 courses** taken one after the other. Each lesson has reading, a quiz of at most 10 questions and 1 to 3 labs; on this path a lesson has 1 to 3. 204 are Python labs and 41 are terminal labs, where you save working commands as the steps of a shell script.
- Every lab runs in a lab pod: a Linux machine in your browser. After the Python course the lab pod has a simulated data-center GPU (the simulator simulator). You work with the real ROCm software a GPU node runs. There is no real hardware, so nothing on this path measures speed.
- You need no programming before you start. Lesson 1 starts the existing course Python Essentials for Agent Builders, which teaches the terminal, VS Code, Python and pytest; the lab terminal follows it, and every other term on this page is taught on the path before it is used.
- In lesson 58, "Open the lab terminal", you run your first program on the simulated GPU. In lesson 119, "Say what ROCm is", you make your first check of a GPU node's software from the terminal, the main hands-on task of this path, and in lesson 132, "List GPUs", you list the node's GPUs.
- What this path covers: the GPU node, the ROCm software stack on it, communication between two GPUs and the triage of failed GPU jobs. Serving models and inference engines are not part of it: the GPU Inference Engineering path covers them.
- Not covered: Kubernetes and other cluster schedulers, jobs spread over many machines, and health or speed readings from real hardware.

## 2. What you'll ship

**Capstone:** gpu-node-triage 1.10 (Attribute a failure to its root rank), lab 1 `root-cause`: From the logs of every rank of a failing two-rank MoRI job, write rules that attribute the failure to one root rank and one cause, handle the cases the evidence cannot decide, and write an incident report. Graded by rubric (report + oral): correctness on the hidden simulator tests 30%; design and justification (report) 25%; prediction against counted matches (each log set's verdict and rule matches predicted before the run) 15%; the learner's own edge-case tests 10%; honesty about the simulator (no speed claims) 10%; 5-minute oral or written explanation 10%.

**1. Verify a GPU node's software stack** (driver, ROCm and PyTorch versions)
- Find the files behind ROCm's two library layers and pick a kernel launch's four steps from a log
- Read the installed ROCm and PyTorch versions and check that driver, ROCm and PyTorch go together
- Name the layer that failed when a GPU program will not start, then rerun it fixed

**2. Inventory and select GPUs** on a node, from the terminal and PyTorch
- List every GPU with rocminfo, read names and memory from PyTorch, and save the list as JSON
- Choose which of two GPUs a program sees with a visibility variable, matched by unique identifier
- Work out from a model's config how many GPUs its weights need at a 0.9 memory share

**3. Run and check two-GPU jobs** with MoRI, AMD's GPU-to-GPU library
- Split work on one tensor across two GPUs and join the results by way of the CPU
- Share memory between two GPUs with MoRI and launch a kernel that writes into the other GPU
- Exchange tensors between two GPUs and check on both that the totals match one GPU

**4. Triage failed GPU jobs** from logs, error messages and hung ranks
- Tell a version mismatch from a runtime error using recorded error messages and ROCm's logs
- Find which process of a hung two-GPU job never reached the MoRI barrier and which waits there
- Cut a failing two-GPU job to its fewest failing stages and write a replayable failure report

**5. Automate node checks** that run on every commit
- Write a rerunnable node check that fails on a wrong ROCm version, GPU count or free disk space
- Run the checks on every Git commit and find the failing check and line in a saved log
- Fail the checks when a GPU program's simulator instruction count rises above a stored baseline

## 3. Skill graph

Every lesson belongs to one skill group. Every lab you pass scores 0 to 5 against the lesson's skill group and moves that group from 0 towards 100%.

| # | Skill group | What it covers | Lessons | Labs |
|---|---|---|---|---|
| 1 | ROCm Stack & Versions | What a GPU is, ROCm's library layers between a Python program and the driver, the steps of a kernel launch, the simulator, and checking that driver, ROCm and PyTorch versions go together. | 16 | 17 |
| 2 | GPU Inventory & Selection | List a node's GPUs with rocminfo, read each one's name and memory from PyTorch, save the list as JSON, choose which GPU a program sees, and work out what a budget buys. | 8 | 8 |
| 3 | Multi-GPU Communication (MoRI) | Make two GPUs work on one job: ranks, split work, what an all-reduce computes, then MoRI's communicator, symmetric memory, windows, barriers, one-sided writes and an all-reduce checked against one GPU. | 21 | 22 |
| 4 | Failure Triage & Reproduction | After a failure: version mismatches, HIP logs, runtime errors, naming the failed layer, the stuck rank in a hung job, a job cut down to its failing stages, and the root rank. | 10 | 11 |
| 5 | Node Checks & Regression Checks | Make checks repeatable: a scripted node check, a setup step safe to run twice, checks on every Git commit, failed-run logs, and an instruction-count baseline that catches a regression. | 7 | 9 |
| 6 | PyTorch Tensors & Model Sizing | The data two-GPU jobs move and the models nodes run: creating, slicing, summing and moving tensors, tokens, a model's config and weights, and the GPUs a model's weights need. | 38 | 54 |
| 7 | Linux & Python Tools for GPU Nodes | The ground under everything else: the lab terminal, pipes and filters, files, exit statuses, scripts and shell functions, device files, shell variables, shared libraries, log messages and subprocesses. | 21 | 31 |
| 8 | Python for GPU Infrastructure Engineering | The Python every lab is written in, from the Python Essentials for Agent Builders course: scripts, data types, control flow, functions, modules, classes, files and JSON, exceptions and pytest. | 57 | 93 |
| | **Total** | | **178** | **245** |

## 4. Your courses

**Basics first.** Start with the 134 Basic lessons of this path, in path order: a short end-to-end overview of the whole discipline, with a hands-on lab in every course, before you go deep. They cover the Python you need; the lab terminal, the Linux machine, your pod's limits, shell and Python tools and your first GPU run; subprocesses; tensors on the GPU and their shapes; the maths of vectors, matrices and the matrix product, stored numbers, softmax and the logarithm; how attention works and how an LLM runs and trains; what is in a model, its parameter count and the GPUs its weights need; the ROCm stack, the driver and userspace pair, version compatibility and listing GPUs; HIP logs, blocking launches and runtime errors, hidden GPUs and naming the layer that failed; how ROCm is installed and its families; ranks, splitting work and all-reduce across two GPUs; MoRI's first steps: its environment, a communicator, symmetric memory, a barrier and the stuck rank of a hung job; and a scripted node check, run on every commit, with its failed log read. 44 of them are Python Essentials lessons; if you pass the Python Essentials placement exam, you skip those. Then take the other 44 lessons, the Advanced ones, including the capstone.

You take the courses in this order, each one once. A course can hold chapters that other paths use and this one does not; you take only the chapters counted here.

| # | Course | What you learn | Chapters taken | Lessons taken |
|---|---|---|---|---|
| 1 | Python Essentials for Agent Builders (`python-essentials-for-agent-builders`) | The existing GenBodha course that takes a learner from the terminal and VS Code through Python's types, control flow, functions, modules, lists, dictionaries, classes, files, JSON, errors, tests, configuration, decorators and context managers, reused as it is at the start of every discipline path. | 12 of 13 | 57 of 62 |
| 2 | Linux and Shell on a GPU Machine (`linux-and-shell-on-a-gpu-machine`) | You learn to work in the lab's Linux terminal on the lab machine's own GPU material: run and join commands on rocminfo reports, the simulator's kernel log and its launch records, write small shell scripts and functions that start programs on the two simulated GPUs, look at the machine, its GPUs and the simulator that plays them, tell a GPU run from a CPU run by the GPU memory counter and the launch records, log a program's GPU work, repeat commands and read JSON records in the shell, and use Python's argparse, subprocess, regular expressions, functions as values and generators, every lab running on the simulated GPU except two that read a saved device list and a saved log. | 2 of 2 | 20 of 20 |
| 3 | Developer Tools (`developer-tools`) | Three separate toolkits that a path takes as it needs them, each practised on GPU work: sharing a small GPU project with Git and seeing a branch change what runs on the simulated GPU, pausing and searching PyTorch and GPU-kernel code whose tensors, memory and launches live on the simulated GPU, and starting GPU programs as second processes whose launch records and exit codes you read. | 1 of 3 | 2 of 10 |
| 4 | PyTorch: First Tensors (`pytorch-first-tensors`) | You create your first PyTorch tensors on the CPU and on the simulated GPU, find the GPU from Python and move a tensor to it and back, predicting the GPU memory each GPU tensor takes, and hand a tensor's numbers to NumPy and back. | 1 of 1 | 4 of 4 |
| 5 | PyTorch: Shapes (`pytorch-shapes`) | You learn to read a tensor's shape, take parts of it, reduce it along a dimension, combine tensors of different shapes and count the bytes a tensor takes, all on the simulated GPU, checking each with the GPU memory counter or the launch records of the kernels it ran. | 2 of 3 | 3 of 5 |
| 6 | Maths: Bits and Matrices (`maths-bits-and-matrices`) | You learn the number work that GPU programs rest on, binary and hexadecimal, how a decimal number is stored in bits, and vectors and matrices up to the matrix product, and you do each on the simulated GPU, checking your predictions of the bytes its memory counter shows and of the kernel launches its launch records list, and, for a vector's norm, of the work-items, waves and workgroups a launch became (a foundation course, not maths credit). | 2 of 5 | 7 of 12 |
| 7 | Maths: Change and Chance (`maths-change-and-chance`) | You learn to measure how fast a value changes and to read and sample from a list of probabilities, with the logarithm and the slopes of curves for the paths that need them, and you run each on up to a million numbers on the simulated GPU, checking the results against the CPU, seeing where float32 rounding shows, predicting the GPU memory the work takes and reading from the launch records how many launches, workgroups and instructions per wave it became (a foundation course, not maths credit). | 2 of 4 | 5 of 9 |
| 8 | PyTorch: Computing With Tensors (`pytorch-computing-with-tensors`) | Every path starts with matrix products and softmax on the simulated GPU, read through the launch records of the kernels they start, and the kernel and post-training paths go on to batched products and gradients, a matrix product's two gradients worked out by hand among them, the post-training path to modules, losses and a complete GPU training loop that fine-tunes a small model for one step, checked against the CPU, the launch records and the GPU memory counter. | 1 of 5 | 2 of 18 |
| 9 | LLM Basics (`llm-basics`) | You learn what a language model reads and writes, what is in its files and how it produces text one token at a time, running a tiny model on the simulated GPU, predicting and checking with the GPU memory counter the memory its IDs and weights take, and counting from the simulator's launch records the kernels a forward pass and a pick launch, with chat templates, weight memory and stop conditions for the paths that go on to serve or fine-tune a model, and a comparison of tokenizer kinds for the inference path; every lab runs on the simulated GPU except the CPU-only tokenizer comparison, which says why. | 2 of 4 | 15 of 20 |
| 10 | Model Sizing (`model-sizing`) | You turn a model's config into its parameter count, total and active, its weight bytes at each number format and the GPUs they need, checked on the simulated GPU with the GPU memory counter, and on the kernel and post-training paths also the KV cache, logits and matrix work one token takes and the model's memory before and after quantization, checked with the counter or the launch records; the course needs only the first PyTorch tensors, and every lab runs on the simulated GPU except the bits-per-weight arithmetic, which says why. | 1 of 2 | 3 of 5 |
| 11 | The ROCm Stack (`rocm-stack`) | You learn what ROCm is made of and which log lines each of its layers writes, how the lab's simulated GPU runs a GPU kernel and reports what it executed, how to check that installed versions fit together, and how to list a machine's GPUs with their compute units, waves and memory. | 3 of 4 | 16 of 18 |
| 12 | ROCm Troubleshooting (`rocm-troubleshooting`) | You learn to make a failing GPU program tell you where it failed and, on the infrastructure path, to choose which GPUs a program sees and to name the layer of the stack that is at fault. | 2 of 2 | 8 of 8 |
| 13 | From Framework to GPU (`from-framework-to-gpu`) | You learn how ROCm's tools, projects and libraries are layered from PyTorch, vLLM and Triton down to the GPU, at the depth your path needs: the families, the main chain of libraries and what a running framework loads on every path, one call traced through the runtime to its kernel, the library behind each kernel and the points where tools attach on the inference and kernel paths, the compile paths to a gfx950 code object and hipBLASLt's own dependencies on the kernel path, and the CUDA names of GPU hardware and tools with their AMD counterparts on the kernel path. | 1 of 4 | 4 of 13 |
| 14 | Multi-GPU Communication (`multi-gpu-communication`) | You learn why the GPUs of one job must exchange data, build that exchange step by step on two simulated GPUs, from copies through the CPU that the launch records show to one-sided writes with MoRI and the collectives built from them, split one model layer and one attention computation across them, and, on the inference path, run prefill on one GPU and decode on the other. | 3 of 5 | 22 of 33 |
| 15 | GPU Node Triage (`gpu-node-triage`) | You learn to cut a failing GPU job down to a report someone else can reproduce, and to write node checks that are safe to rerun and run on every commit. | 1 of 1 | 10 of 10 |
| | **Total** | | **36** | **178** |

## 5. Lesson map

You meet the lessons in the order below, lesson 1 to lesson 178: course by course, and inside a course by chapter and lesson number. "No." is the lesson's place on this path; "Lesson" is its course, chapter and lesson number. Where a course's chapter numbers skip, the chapters left out belong to other paths and you miss nothing.

Lab tag: `simulator-gpu` = at least one of the lesson's labs runs on one simulated GPU; `simulator-multi` = at least one lab uses two simulated GPUs; `pod-only` = every lab runs in the lab pod without the GPU. "Labs" is the number of labs in the lesson.

### Course 1: Python Essentials for Agent Builders (`python-essentials-for-agent-builders`)

#### Chapter 1: Your Dev Environment (lessons 1 to 4)

By the end you can move between folders and tell absolute from relative paths with cd, ls and pwd, create, move, copy and delete files and folders from the terminal, set up VS Code with its Python extension, and work in its integrated terminal with a chosen shell and its shortcuts.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 1 | python-essentials-for-agent-builders 1.1 | Navigate filesystem with terminal | Python Programming | pod-only | 1 |
| 2 | python-essentials-for-agent-builders 1.2 | Manage files from command line | Python Programming | pod-only | 1 |
| 3 | python-essentials-for-agent-builders 1.3 | Set up VS Code | Python Programming | pod-only | 1 |
| 4 | python-essentials-for-agent-builders 1.4 | Configure terminal in VS Code | Python Programming | pod-only | 1 |

#### Chapter 2: Python, Git & Package Management (lessons 5 to 10)

By the end you can install and check Python and make a virtual environment, write and run a first script from the terminal and from VS Code, try expressions in the REPL, start a Git repository with a .gitignore and a first commit, stage, commit and read the history, and install packages with pip and list them in requirements.txt.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 5 | python-essentials-for-agent-builders 2.1 | Install and verify Python | Python Programming | pod-only | 1 |
| 6 | python-essentials-for-agent-builders 2.2 | Write hello world script | Python Programming | pod-only | 1 |
| 7 | python-essentials-for-agent-builders 2.3 | Use Python REPL | Python Programming | pod-only | 1 |
| 8 | python-essentials-for-agent-builders 2.4 | Initialize Git repository | Python Programming | pod-only | 1 |
| 9 | python-essentials-for-agent-builders 2.5 | Track changes with Git | Python Programming | pod-only | 1 |
| 10 | python-essentials-for-agent-builders 2.6 | Install packages with pip | Python Programming | pod-only | 1 |

#### Chapter 3: Variables & Basic Types (lessons 11 to 15)

By the end you can name and reassign variables, work with strings and their methods, compute with integers and floats including integer division and modulo, combine comparisons with and, or and not, and format text and numbers with f-strings.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 11 | python-essentials-for-agent-builders 3.1 | Create and name variables | Python Programming | pod-only | 1 |
| 12 | python-essentials-for-agent-builders 3.2 | Work with strings | Python Programming | pod-only | 1 |
| 13 | python-essentials-for-agent-builders 3.3 | Work with numbers | Python Programming | pod-only | 1 |
| 14 | python-essentials-for-agent-builders 3.4 | Work with booleans | Python Programming | pod-only | 1 |
| 15 | python-essentials-for-agent-builders 3.5 | Format with f-strings | Python Programming | pod-only | 1 |

#### Chapter 4: Control Flow (lessons 16 to 19)

By the end you can choose between branches with if, elif and else, loop over ranges, strings and enumerate with for, repeat with while until a condition holds, and leave or skip loop passes with break and continue.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 16 | python-essentials-for-agent-builders 4.1 | Make decisions with if/elif/else | Python Programming | pod-only | 1 |
| 17 | python-essentials-for-agent-builders 4.2 | Iterate with for loops | Python Programming | pod-only | 1 |
| 18 | python-essentials-for-agent-builders 4.3 | Repeat with while loops | Python Programming | pod-only | 1 |
| 19 | python-essentials-for-agent-builders 4.4 | Control loop execution | Python Programming | pod-only | 1 |

#### Chapter 5: Functions (lessons 20 to 24)

By the end you can define and call functions, give them parameters with defaults, return one or several values, document them with docstrings, and tell local from global variables.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 20 | python-essentials-for-agent-builders 5.1 | Define and call functions | Python Programming | pod-only | 1 |
| 21 | python-essentials-for-agent-builders 5.2 | Use parameters | Python Programming | pod-only | 1 |
| 22 | python-essentials-for-agent-builders 5.3 | Return values | Python Programming | pod-only | 1 |
| 23 | python-essentials-for-agent-builders 5.4 | Document with docstrings | Python Programming | pod-only | 1 |
| 24 | python-essentials-for-agent-builders 5.5 | Understand scope | Python Programming | pod-only | 1 |

#### Chapter 6: Modules & Imports (lessons 25 to 28)

By the end you can import from the standard library, write your own module with a __name__ guard, see and extend where Python looks for modules, and build a package with __init__.py.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 25 | python-essentials-for-agent-builders 6.1 | Import standard library | Python Programming | pod-only | 3 |
| 26 | python-essentials-for-agent-builders 6.2 | Create custom modules | Python Programming | pod-only | 3 |
| 27 | python-essentials-for-agent-builders 6.3 | Understand Python path | Python Programming | pod-only | 3 |
| 28 | python-essentials-for-agent-builders 6.4 | Create packages | Python Programming | pod-only | 3 |

#### Chapter 7: Lists & Tuples (lessons 29 to 33)

By the end you can create lists and reach their items by index, change, sort and reverse them, take slices with a step, build them with comprehensions, and use and unpack tuples.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 29 | python-essentials-for-agent-builders 7.1 | Create and access lists | Python Programming | pod-only | 3 |
| 30 | python-essentials-for-agent-builders 7.2 | Modify lists | Python Programming | pod-only | 3 |
| 31 | python-essentials-for-agent-builders 7.3 | Slice lists | Python Programming | pod-only | 3 |
| 32 | python-essentials-for-agent-builders 7.4 | Use list comprehensions | Python Programming | pod-only | 3 |
| 33 | python-essentials-for-agent-builders 7.5 | Work with tuples | Python Programming | pod-only | 3 |

#### Chapter 8: Dictionaries & Sets (lessons 34 to 38)

By the end you can create dictionaries and read them safely with get, add, update, delete and merge their entries, loop over keys, values and items, reach into nested dictionaries, and use sets and their operations.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 34 | python-essentials-for-agent-builders 8.1 | Create and access dicts | Python Programming | pod-only | 1 |
| 35 | python-essentials-for-agent-builders 8.2 | Modify dictionaries | Python Programming | pod-only | 1 |
| 36 | python-essentials-for-agent-builders 8.3 | Iterate over dicts | Python Programming | pod-only | 1 |
| 37 | python-essentials-for-agent-builders 8.4 | Work with nested dicts | Python Programming | pod-only | 1 |
| 38 | python-essentials-for-agent-builders 8.5 | Use sets | Python Programming | pod-only | 1 |

#### Chapter 9: Classes & Dataclasses (lessons 39 to 43)

By the end you can define a class with __init__, model data with dataclasses and typed fields, add methods and properties, give fields defaults, and extend a class by inheritance with super().

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 39 | python-essentials-for-agent-builders 9.1 | Understand class basics | Python Programming | pod-only | 1 |
| 40 | python-essentials-for-agent-builders 9.2 | Create dataclasses | Python Programming | pod-only | 1 |
| 41 | python-essentials-for-agent-builders 9.3 | Add methods | Python Programming | pod-only | 1 |
| 42 | python-essentials-for-agent-builders 9.4 | Use default values | Python Programming | pod-only | 1 |
| 43 | python-essentials-for-agent-builders 9.5 | Basic inheritance | Python Programming | pod-only | 1 |

#### Chapter 10: Files, JSON & Error Handling (lessons 44 to 48)

By the end you can read and write text files with a with statement, read and write JSON, handle paths with pathlib, catch and clean up after exceptions, and define and raise your own exceptions.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 44 | python-essentials-for-agent-builders 10.1 | Read and write files | Python Programming | pod-only | 3 |
| 45 | python-essentials-for-agent-builders 10.2 | Work with JSON | Python Programming | pod-only | 3 |
| 46 | python-essentials-for-agent-builders 10.3 | Use pathlib | Python Programming | pod-only | 3 |
| 47 | python-essentials-for-agent-builders 10.4 | Handle exceptions | Python Programming | pod-only | 3 |
| 48 | python-essentials-for-agent-builders 10.5 | Create custom exceptions | Python Programming | pod-only | 3 |

#### Chapter 11: Basic Testing (lessons 49 to 52)

By the end you can check results with assert, write test functions for normal and edge cases, run them with pytest and read its report, and test dataclasses, methods and the errors they raise with simple fixtures.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 49 | python-essentials-for-agent-builders 11.1 | Use assert statements | Python Programming | pod-only | 3 |
| 50 | python-essentials-for-agent-builders 11.2 | Create test functions | Python Programming | pod-only | 3 |
| 51 | python-essentials-for-agent-builders 11.3 | Run pytest | Python Programming | pod-only | 3 |
| 52 | python-essentials-for-agent-builders 11.4 | Test classes | Python Programming | pod-only | 3 |

#### Chapter 12: Environment Variables & Configuration (lessons 53 to 57)

By the end you can read environment variables with os.environ, keep secrets in a .env file left out of Git, load it with python-dotenv, handle missing variables with defaults and clear errors, and organise settings in a config module with a .env.example.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 53 | python-essentials-for-agent-builders 12.1 | Understand environment variables | Python Programming | pod-only | 1 |
| 54 | python-essentials-for-agent-builders 12.2 | Use .env files | Python Programming | pod-only | 1 |
| 55 | python-essentials-for-agent-builders 12.3 | Load with python-dotenv | Python Programming | pod-only | 1 |
| 56 | python-essentials-for-agent-builders 12.4 | Handle missing variables | Python Programming | pod-only | 1 |
| 57 | python-essentials-for-agent-builders 12.5 | Organize configuration | Python Programming | pod-only | 1 |

### Course 2: Linux and Shell on a GPU Machine (`linux-and-shell-on-a-gpu-machine`)

#### Chapter 1: The Terminal and Shell Scripts (lessons 58 to 66)

By the end you can run commands in the lab terminal and list the lab machine's two simulated GPUs with rocminfo, join commands with pipes and filters to pull the one line or number you want out of a rocminfo report or the simulator's kernel log and count a GPU program's kernel launches, send a GPU program's output, its errors and its launch records to separate files, store a command's output, do arithmetic on it and act on the exit status of a GPU check with if, and write scripts and shell functions that take arguments, give back a status, start GPU programs on a chosen GPU and read the size of a launch from its record, repeat commands with for and while loops, print an aligned table with printf, add up a column with awk and wait for a GPU job's result file with sleep, and read a GPU program's JSON launch records with jq.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 58 | linux-and-shell-on-a-gpu-machine 1.1 | Open the lab terminal | Linux & Python Tools for GPU Nodes | simulator-gpu | 1 |
| 59 | linux-and-shell-on-a-gpu-machine 1.2 | Keep and count lines with pipes | Linux & Python Tools for GPU Nodes | pod-only | 1 |
| 60 | linux-and-shell-on-a-gpu-machine 1.3 | Pick fields with cut, awk and sort | Linux & Python Tools for GPU Nodes | simulator-multi | 1 |
| 61 | linux-and-shell-on-a-gpu-machine 1.4 | Send output to a file | Linux & Python Tools for GPU Nodes | simulator-multi | 2 |
| 62 | linux-and-shell-on-a-gpu-machine 1.5 | Capture output and exit status | Linux & Python Tools for GPU Nodes | simulator-multi | 2 |
| 63 | linux-and-shell-on-a-gpu-machine 1.6 | Run a script with arguments | Linux & Python Tools for GPU Nodes | simulator-multi | 2 |
| 64 | linux-and-shell-on-a-gpu-machine 1.7 | Write shell functions | Linux & Python Tools for GPU Nodes | simulator-multi | 2 |
| 65 | linux-and-shell-on-a-gpu-machine 1.8 | Repeat commands with loops | Linux & Python Tools for GPU Nodes | simulator-multi | 1 |
| 66 | linux-and-shell-on-a-gpu-machine 1.9 | Read JSON launch records with jq | Linux & Python Tools for GPU Nodes | simulator-gpu | 1 |

#### Chapter 2: The Machine, Its GPU and a Program's Log (lessons 67 to 77)

By the end you can show the lab machine's CPU, memory, disk and GPUs and the running programs, among them the simulator that plays the GPU, read your pod's own CPU and memory limits against the node's, tell a program's GPU run from its CPU run by the GPU memory counter, whose growth you predict in 512-byte allocation blocks, and by its addition kernel's launch record, read a device file's numbers, find the device file a driver created and show the simulated GPU working without one, choose the GPUs a program sees with an exported variable and tell them apart by identifier, list the libraries a GPU program loads, count its launch blocks and make it start by putting a missing library's folder back on the library path, log a program's GPU work and read a log back in order, write a Python script that reads its options with argparse and start it from Python with subprocess, find text in a kernel log with Python regular expressions, pass functions as values, and write a generator that adds chunks of a list on the GPU only when asked.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 67 | linux-and-shell-on-a-gpu-machine 2.1 | Meet the Linux machine | Linux & Python Tools for GPU Nodes | simulator-gpu | 2 |
| 68 | linux-and-shell-on-a-gpu-machine 2.2 | Read your pod's limits | Linux & Python Tools for GPU Nodes | simulator-multi | 1 |
| 69 | linux-and-shell-on-a-gpu-machine 2.3 | Meet the GPU | ROCm Stack & Versions | simulator-gpu | 1 |
| 70 | linux-and-shell-on-a-gpu-machine 2.4 | Read device files | Linux & Python Tools for GPU Nodes | simulator-gpu | 2 |
| 71 | linux-and-shell-on-a-gpu-machine 2.5 | Export shell variables | Linux & Python Tools for GPU Nodes | simulator-multi | 2 |
| 72 | linux-and-shell-on-a-gpu-machine 2.6 | Inspect shared libraries | Linux & Python Tools for GPU Nodes | simulator-gpu | 2 |
| 73 | linux-and-shell-on-a-gpu-machine 2.7 | Write log messages | Linux & Python Tools for GPU Nodes | simulator-gpu | 2 |
| 74 | linux-and-shell-on-a-gpu-machine 2.8 | Run a script with options from Python | Linux & Python Tools for GPU Nodes | simulator-gpu | 1 |
| 75 | linux-and-shell-on-a-gpu-machine 2.9 | Find text with Python regular expressions | Linux & Python Tools for GPU Nodes | simulator-gpu | 1 |
| 76 | linux-and-shell-on-a-gpu-machine 2.10 | Pass functions as values | Linux & Python Tools for GPU Nodes | simulator-gpu | 1 |
| 77 | linux-and-shell-on-a-gpu-machine 2.11 | Write a generator | Linux & Python Tools for GPU Nodes | simulator-gpu | 1 |

### Course 3: Developer Tools (`developer-tools`)

#### Chapter 3: Subprocesses and Background Processes (lessons 78 to 79)

By the end you can run a GPU program as a separate program with a time limit and read its output, its exit code and the launch records on its own standard error, tell a GPU program that failed, and the last line of its error output, from one that ran past its limit, and start a GPU worker that keeps running beside yours, check it is alive by its process id, stop it, and show that the next GPU program runs.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 78 | developer-tools 3.1 | Run code in a subprocess | Linux & Python Tools for GPU Nodes | simulator-multi | 2 |
| 79 | developer-tools 3.2 | Start a second process | Linux & Python Tools for GPU Nodes | simulator-multi | 1 |

### Course 4: PyTorch: First Tensors (`pytorch-first-tensors`)

#### Chapter 1: First Tensors and the GPU (lessons 80 to 83)

By the end you can create a tensor from a Python list or a fill value directly on the CPU or on the simulated GPU and check both hold the same numbers, predict the bytes a tensor takes and see the GPU memory counter grow by them for the GPU tensor only, check from PyTorch that a GPU is available and print its name, count, architecture and memory size in GiB and whether a number of bytes fits in its free memory, move a tensor to the GPU and back while checking which device holds it and the memory its GPU copy takes and gives back, and hand a GPU tensor's numbers to NumPy through the CPU and back to the GPU.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 80 | pytorch-first-tensors 1.1 | Create tensors | Tensors on a GPU | simulator-gpu | 1 |
| 81 | pytorch-first-tensors 1.2 | Find the GPU | Tensors on a GPU | simulator-multi | 1 |
| 82 | pytorch-first-tensors 1.3 | Move tensors to devices | Tensors on a GPU | simulator-gpu | 1 |
| 83 | pytorch-first-tensors 1.4 | Hand tensors to NumPy and back | Tensors on a GPU | simulator-gpu | 1 |

### Course 5: PyTorch: Shapes (`pytorch-shapes`)

#### Chapter 1: Shapes, Dtypes and Sums Along Dimensions (lessons 84 to 85)

By the end you can read a GPU tensor's shape, dtype and device, predict the shape and dtype of a new tensor and check the prediction against one made on the simulated GPU and against the type in the name of its addition kernel, sum and average a GPU tensor along one dimension, and work out from a sum's launch record how many numbers each of its work-items adds up.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 84 | pytorch-shapes 1.1 | Read shapes and dtypes | Tensors on a GPU | simulator-gpu | 2 |
| 85 | pytorch-shapes 1.2 | Reduce along dimensions | Tensors on a GPU | simulator-gpu | 1 |

#### Chapter 2: Indexing and Slicing Tensors (lesson 86)

By the end you can select single values, rows, columns and ranges from a tensor on the simulated GPU, counting from the end where needed, and show with the GPU memory counter that a row or a range is a view taking no new memory while a copied row range or column takes the bytes you predict.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 86 | pytorch-shapes 2.1 | Index and slice | Tensors on a GPU | simulator-gpu | 2 |

### Course 6: Maths: Bits and Matrices (`maths-bits-and-matrices`)

#### Chapter 1: Binary, Vectors and Matrices (lessons 87 to 91)

By the end you can write whole numbers in binary, convert them back and show from their binary digits that the simulated GPU's reported counts of 64 and 256 are powers of two, store numbers as a vector or a matrix and as a GPU tensor, read its length or its shape, rows and columns and where each entry sits in GPU memory, and predict its bytes against the GPU memory counter, flattened view included, compute the dot product of two vectors by hand and on the simulated GPU, use it to pick the stored vector that scores highest against a query and show from the launch records that each GPU dot product is a multiply and an adding-up launch, and multiply a matrix by a vector with one dot product per row and on the GPU, predicting and reading from the launch records that @ is one launch whatever the number of rows while row by row is two launches per row.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 87 | maths-bits-and-matrices 1.1 | Count in binary | Tensors on a GPU | simulator-multi | 1 |
| 88 | maths-bits-and-matrices 1.2 | Store a vector | Tensors on a GPU | simulator-gpu | 1 |
| 89 | maths-bits-and-matrices 1.3 | Store a matrix | Tensors on a GPU | simulator-gpu | 1 |
| 90 | maths-bits-and-matrices 1.4 | Score two vectors | Tensors on a GPU | simulator-gpu | 2 |
| 91 | maths-bits-and-matrices 1.5 | Multiply matrix and vector | Tensors on a GPU | simulator-multi | 1 |

#### Chapter 2: Fractions in Bits and Matrix Times Matrix (lessons 92 to 93)

By the end you can show how a number with a fractional part is stored in bits as a sign, an exponent and digits, that the simulated GPU stores the same 32 bits and that adding 1 to those bits viewed as a whole number runs a whole-number add, find a decimal that is stored slightly wrong and show that 32-bit GPU tensors store it with a larger error than Python's floats, so the GPU's float32 add makes 0.1 + 0.2 equal 0.3, and multiply two matrices after predicting the shape and bytes of the result, checking the shape on the GPU and the bytes against the memory counter after a warm-up product, and show from the launch records that @ is one matrix-library launch at any size while entry by entry takes an adding-up launch per entry.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 92 | maths-bits-and-matrices 2.1 | Store a decimal number | Tensors on a GPU | simulator-gpu | 2 |
| 93 | maths-bits-and-matrices 2.2 | Multiply two matrices | Tensors on a GPU | simulator-gpu | 2 |

### Course 7: Maths: Change and Chance (`maths-change-and-chance`)

#### Chapter 1: Slopes, Growth and Probability Lists (lessons 94 to 97)

By the end you can measure a straight line's slope as rise divided by run and compute a million slopes at once on the simulated GPU, counting from the launch records that one line of arithmetic became three launches; compute values that grow by the same factor each step and use exp, on the CPU and as float32 GPU tensors, predicting the GPU memory a series holds and seeing where float32 rounding stops (1 + 1/n) to the power n approaching e; check that a list of probabilities is valid, also for up to a million entries on the GPU, reading from each sum's launch record how a reduction gives a few workgroups whose work-items each add up many entries; and draw random outcomes that appear about as often as their probabilities say, measuring how the gap shrinks as the number of draws grows, drawing a million outcomes on the GPU that equal the CPU draws one for one, predicting the bytes of the comparison table the draws rest on and reading how the comparison's workgroups grow with the draws and how many of the 256 compute units it could occupy.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 94 | maths-change-and-chance 1.1 | Measure a slope | Tensors on a GPU | simulator-gpu | 1 |
| 95 | maths-change-and-chance 1.2 | Grow by repeated multiplying | Tensors on a GPU | simulator-gpu | 2 |
| 96 | maths-change-and-chance 1.3 | Read a probability list | Tensors on a GPU | simulator-multi | 1 |
| 97 | maths-change-and-chance 1.4 | Sample from a list | Tensors on a GPU | simulator-gpu | 2 |

#### Chapter 2: The Natural Logarithm (lesson 98)

By the end you can take the natural logarithm of numbers above one, of one itself and of numbers between zero and one, say which give negative results, and undo each with exp, then take the logarithms of a million numbers on the simulated GPU, say what it gives for zero and negative numbers, and compare from the launch records of your run how many instructions each wave ran for a logarithm and for an add.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 98 | maths-change-and-chance 2.1 | Meet the logarithm | Tensors on a GPU | simulator-gpu | 1 |

### Course 8: PyTorch: Computing With Tensors (`pytorch-computing-with-tensors`)

#### Chapter 1: Matrix Products and Softmax (lessons 99 to 100)

By the end you can multiply two matrices on the simulated GPU, predict the shape of the result, transpose a matrix to make a product fit, read from a launch record that a product is one matrix kernel, how many workgroups it became and at most how many of the GPU's 256 compute units they could occupy, predict from the matrix kernel's tile size how many workgroups a product needs, and turn a row or a batch of rows into probabilities that sum to one on the GPU, counting the kernels a hand-written softmax launches against PyTorch's own, seeing that PyTorch picks another softmax kernel for long rows and predicting the waves its short-row kernel runs.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 99 | pytorch-computing-with-tensors 1.1 | Multiply matrices | Tensors on a GPU | simulator-multi | 2 |
| 100 | pytorch-computing-with-tensors 1.2 | Compute softmax | Tensors on a GPU | simulator-gpu | 2 |

### Course 9: LLM Basics (`llm-basics`)

#### Chapter 1: Tokens, Model Files and the Generation Loop (lessons 101 to 108)

By the end you can make a prompt grow one piece at a time with a stand-in and with a tiny model whose weights sit on the simulated GPU, split text into tokens and turn tokens into IDs and back, put token IDs on the GPU as a tensor or a padded batch and predict the GPU memory they take in 512-byte blocks, read a model's layer count, hidden size and vocabulary size from its config and check them against its token embedding on the GPU, list the weight tensors in its file and check the GPU memory they take, read the scores the model on the GPU gives every possible next token, match them with the CPU's and count the kernel launches of a forward pass, pick the top-scoring token from a list and on the GPU, and generate a reply in a loop on the GPU while predicting the forward passes and the tokens they process.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 101 | llm-basics 1.1 | Meet an LLM | Tensors on a GPU | simulator-gpu | 1 |
| 102 | llm-basics 1.2 | Split text into tokens | Tensors on a GPU | simulator-gpu | 2 |
| 103 | llm-basics 1.3 | Encode and decode IDs | Tensors on a GPU | simulator-gpu | 2 |
| 104 | llm-basics 1.4 | Read a model config | Tensors on a GPU | simulator-gpu | 1 |
| 105 | llm-basics 1.5 | List weight tensors | Tensors on a GPU | simulator-gpu | 2 |
| 106 | llm-basics 1.6 | Read next-token logits | Tensors on a GPU | simulator-gpu | 2 |
| 107 | llm-basics 1.7 | Pick the top token | Tensors on a GPU | simulator-gpu | 2 |
| 108 | llm-basics 1.8 | Loop for n tokens | Tensors on a GPU | simulator-gpu | 2 |

#### Chapter 4: How an LLM Runs and Trains (lessons 109 to 115)

By the end you can compute one token's attention over the tokens up to it and read a config's attention heads, count a chat's tokens against a model's context window and size and allocate its KV cache, split a request into its prefill and decode phases and read its time to first token and time per output token, batch several requests and count the passes batching saves, count a matrix product's FLOPs and bytes and say whether it is compute-bound or memory-bound on a roofline, split a matrix product across two devices and check it against one, and write one training step that makes the loss fall.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 109 | llm-basics 4.1 | Meet attention: queries, keys, values and heads | Tensors on a GPU | simulator-gpu | 1 |
| 110 | llm-basics 4.2 | Fit a chat in the context window and size its KV cache | Tensors on a GPU | simulator-gpu | 1 |
| 111 | llm-basics 4.3 | Split a request into prefill and decode | Tensors on a GPU | simulator-gpu | 1 |
| 112 | llm-basics 4.4 | Batch several requests | Tensors on a GPU | simulator-gpu | 1 |
| 113 | llm-basics 4.5 | Count work and bytes: compute-bound or memory-bound | Tensors on a GPU | simulator-gpu | 1 |
| 114 | llm-basics 4.6 | Split work across devices | Two-GPU Communication | simulator-multi | 1 |
| 115 | llm-basics 4.7 | Write one training step | Tensors on a GPU | simulator-gpu | 1 |

### Course 10: Model Sizing (`model-sizing`)

#### Chapter 1: Size a Model from Its Config (lessons 116 to 118)

By the end you can count a model's parameters component by component from its config, total and active for a mixture of experts, and check the count against its file header and the parameters placed on the simulated GPU; and turn parameters into bytes, GB and GiB at each number format, check a 16-bit load with the GPU memory counter, and work out how many GPUs a model's weights need by bytes.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 116 | model-sizing 1.1 | Count a dense model's parameters | Tensors on a GPU | simulator-gpu | 1 |
| 117 | model-sizing 1.2 | Count an MoE model's total and active parameters | Tensors on a GPU | simulator-gpu | 1 |
| 118 | model-sizing 1.3 | Turn parameters into memory and GPUs | Tensors on a GPU | simulator-gpu | 2 |

### Course 11: The ROCm Stack (`rocm-stack`)

#### Chapter 1: The ROCm Stack and the Simulator (lessons 119 to 123)

By the end you can read from an error which ROCm library a GPU program could not find and see that only a program that finds it reaches the HIP runtime's log, find the files behind the HIP and ROCr layers, show that a program runs on the simulated GPU with no driver device file because the simulator stands in its place and pick each layer's lines out of a launch log, pick the four steps of a kernel launch out of the launch log and count the launches, show that the lab GPU is the simulator simulator from the message a program gives without it and start a private one, read a kernel's record in the instruction-mix report, its total and its instruction classes, and predict how its instruction count grows with the work.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 119 | rocm-stack 1.1 | Say what ROCm is | ROCm Stack & Versions | simulator-gpu | 1 |
| 120 | rocm-stack 1.2 | Map the stack layers | ROCm Stack & Versions | simulator-gpu | 1 |
| 121 | rocm-stack 1.3 | Trace a kernel launch | ROCm Stack & Versions | simulator-gpu | 1 |
| 122 | rocm-stack 1.4 | Run with and without the simulator | ROCm Stack & Versions | simulator-gpu | 1 |
| 123 | rocm-stack 1.5 | Read instruction mixes | Node Checks & Regression Checks | simulator-gpu | 2 |

#### Chapter 3: GPU Model, Versions and Compatibility (lessons 124 to 131)

By the end you can read the GPU model and count from a simulator config and tell which config matches the simulated GPUs PyTorch sees, find the installed ROCm version from its version file and compare it with the ROCm version the PyTorch that runs on the simulated GPU was built for, check against a table that a GPU (taken from the simulated GPUs themselves), operating system, driver and ROCm version work together, show from the HIP log that the machine's userspace starts a GPU kernel where the simulator stands in for the driver, choose the PyTorch wheel that matches a ROCm version and show the running build computes on the simulated GPU's gfx950 chip, name the pair of versions behind a recorded error, or show from a live library error that the path, not a version, is at fault, check the device files and groups a ROCm container is given and show how the lab pod reaches its GPUs without them, and build for the GPU architecture you run on, guarding architecture-specific choices such as the FP8 encoding.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 124 | rocm-stack 3.1 | Read a simulator config | ROCm Stack & Versions | simulator-multi | 1 |
| 125 | rocm-stack 3.2 | Read the compatibility table | ROCm Stack & Versions | simulator-multi | 1 |
| 126 | rocm-stack 3.3 | Match driver and userspace | ROCm Stack & Versions | simulator-gpu | 1 |
| 127 | rocm-stack 3.4 | Check installed versions | ROCm Stack & Versions | simulator-gpu | 1 |
| 128 | rocm-stack 3.5 | Pick a framework build | ROCm Stack & Versions | simulator-gpu | 1 |
| 129 | rocm-stack 3.6 | Diagnose version mismatches | Failure Triage & Reproduction | simulator-gpu | 1 |
| 130 | rocm-stack 3.7 | Run ROCm in a container | ROCm Stack & Versions | simulator-gpu | 1 |
| 131 | rocm-stack 3.8 | Build for the GPU you run on | ROCm Stack & Versions | simulator-gpu | 2 |

#### Chapter 4: Listing GPUs and Their Properties (lessons 132 to 134)

By the end you can list the lab machine's devices with rocminfo, count its GPUs and give the index of the last one, pull a GPU agent's device type, compute units, instruction set and wave size out of rocminfo's full report, save a GPU inventory of names, memory, compute units, wave size and largest workgroup as a JSON file whose length and compute units you check against rocminfo.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 132 | rocm-stack 4.1 | List GPUs | GPU Inventory & Selection | simulator-multi | 1 |
| 133 | rocm-stack 4.2 | Enumerate runtime devices | GPU Inventory & Selection | simulator-multi | 1 |
| 134 | rocm-stack 4.3 | Query GPUs from Python | GPU Inventory & Selection | simulator-multi | 1 |

### Course 12: ROCm Troubleshooting (`rocm-troubleshooting`)

#### Chapter 1: HIP Logs, Blocking Launches and Errors (lessons 135 to 137)

By the end you can turn on HIP logging to find the first log line that reports a failure, use blocking launches to make a failing program stop at the faulty kernel launch instead of running on, and write a function that returns the error code and cause of a HIP error message and use it on the live HIP log of a program that asks the simulated GPUs for a device that does not exist.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 135 | rocm-troubleshooting 1.1 | Raise HIP log levels | Failure Triage & Reproduction | simulator-gpu | 1 |
| 136 | rocm-troubleshooting 1.2 | Force blocking launches | Failure Triage & Reproduction | simulator-gpu | 1 |
| 137 | rocm-troubleshooting 1.3 | Read runtime errors | Failure Triage & Reproduction | simulator-multi | 1 |

#### Chapter 2: Select Devices and Name the Failing Layer (lessons 138 to 142)

By the end you can hide a GPU from a program or choose which one it sees as device 0 with environment variables, telling same-named GPUs apart by their unique identifiers, run one program separately on each of two GPUs, and tell from a marker line in a failing program's saved output which layer failed (a missing ROCm library, hidden GPUs or an unreachable simulator) and run it again with the fault removed, and cap the GPU memory of two jobs sharing one GPU so that the one that overruns fails alone, then right-size its cap from its measured peak.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 138 | rocm-troubleshooting 2.1 | Hide devices with ROCR | GPU Inventory & Selection | simulator-multi | 1 |
| 139 | rocm-troubleshooting 2.2 | Order devices with HIP | GPU Inventory & Selection | simulator-multi | 1 |
| 140 | rocm-troubleshooting 2.3 | Target two GPUs | GPU Inventory & Selection | simulator-multi | 1 |
| 141 | rocm-troubleshooting 2.4 | Name the failing layer | Failure Triage & Reproduction | simulator-multi | 2 |
| 142 | rocm-troubleshooting 2.5 | Cap each workload's GPU memory | GPU Inventory & Selection | simulator-gpu | 1 |

### Course 13: From Framework to GPU (`from-framework-to-gpu`)

#### Chapter 1: Families, the Main Chain and What a Framework Loads (lessons 143 to 146)

By the end you can say in plain words what ROCm, HIP and ROCr are, find how ROCm is installed on the lab image and which ROCm packages PyTorch requires, follow the main chain of libraries from PyTorch's GPU library through hipBLASLt, HIP and ROCr to the driver interface, show that importing PyTorch loads every math library while kernel files arrive only when a matrix product of each dtype first runs on the simulated GPU, and sort ROCm's components into eight families and find each one's file or show that it is absent.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 143 | from-framework-to-gpu 1.1 | Find how ROCm is installed | ROCm Stack & Versions | simulator-gpu | 1 |
| 144 | from-framework-to-gpu 1.2 | Follow the main chain to the GPU | ROCm Stack & Versions | pod-only | 1 |
| 145 | from-framework-to-gpu 1.3 | See what a running framework loads | ROCm Stack & Versions | simulator-gpu | 1 |
| 146 | from-framework-to-gpu 1.4 | Map the ROCm families | ROCm Stack & Versions | pod-only | 1 |

### Course 14: Multi-GPU Communication (`multi-gpu-communication`)

#### Chapter 1: Two GPUs, Ranks and All-Reduce (lessons 147 to 153)

By the end you can place tensors on two GPUs and move one across by way of the CPU, seeing in the launch records that the moves are copies, list what each GPU must send the other in a split job and count its bytes, start a job as two ranks with mpirun with each rank on its own simulated GPU, told apart by identifier, sum a tensor split into one shard per rank, carry out an all-reduce by hand so that every rank holds the total on its own GPU while the GPUs only copy, count how often the CPU has to start one over many steps and predict each start as one more kernel launch in the simulator's launch records, and label each rank's GPU metrics by GPU identifier and rank so that two ranks' series never collide.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 147 | multi-gpu-communication 1.1 | Use two GPUs | Two-GPU Communication | simulator-multi | 1 |
| 148 | multi-gpu-communication 1.2 | See why GPUs talk | Two-GPU Communication | simulator-multi | 1 |
| 149 | multi-gpu-communication 1.3 | Number the ranks | Two-GPU Communication | simulator-multi | 1 |
| 150 | multi-gpu-communication 1.4 | Split work across GPUs | Two-GPU Communication | simulator-multi | 1 |
| 151 | multi-gpu-communication 1.5 | Sum with all-reduce | Two-GPU Communication | simulator-multi | 1 |
| 152 | multi-gpu-communication 1.6 | Count collectives per layer | Two-GPU Communication | simulator-gpu | 1 |
| 153 | multi-gpu-communication 1.7 | Label GPU metrics by GPU and rank | Node Checks & Regression Checks | simulator-multi | 1 |

#### Chapter 2: MoRI Communicators, Symmetric Memory and Barriers (lessons 154 to 162)

By the end you can import MoRI, find the calls behind its three services and see a two-rank job on the simulated GPUs make them, set the environment it needs, join two ranks on two simulated GPUs through a communicator, allocate symmetric memory, register a window the other rank can reach and create the device communicator through which both ranks' launches of MoRI's put kernel reach the other rank's window, hold both ranks at a barrier, tell from the last log lines of a hung job which rank never reached the barrier, and make every rank choose its exchange path from a value all ranks agree on so that none waits for a put that never comes.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 154 | multi-gpu-communication 2.1 | Meet MoRI | Two-GPU Communication | simulator-multi | 1 |
| 155 | multi-gpu-communication 2.2 | Set MoRI's environment | Two-GPU Communication | simulator-multi | 1 |
| 156 | multi-gpu-communication 2.3 | Create a CCO communicator | Two-GPU Communication | simulator-multi | 1 |
| 157 | multi-gpu-communication 2.4 | Allocate symmetric memory | Two-GPU Communication | simulator-multi | 1 |
| 158 | multi-gpu-communication 2.5 | Register a window | Two-GPU Communication | simulator-multi | 1 |
| 159 | multi-gpu-communication 2.6 | Create a device communicator | Two-GPU Communication | simulator-multi | 1 |
| 160 | multi-gpu-communication 2.7 | Synchronize with barriers | Two-GPU Communication | simulator-multi | 1 |
| 161 | multi-gpu-communication 2.8 | Find the stuck rank | Failure Triage & Reproduction | simulator-multi | 1 |
| 162 | multi-gpu-communication 2.9 | Take the same path on every rank | Two-GPU Communication | simulator-multi | 1 |

#### Chapter 3: One-Sided Writes and a MoRI All-Reduce (lessons 163 to 168)

By the end you can have both ranks' GPUs write their rank numbers straight into the other rank's window, exchange halves of each rank's tensor through windows of symmetric memory, read back what the other rank wrote once a barrier shows the write has finished and see that an earlier read finds zeros, build an all-reduce from an exchange and a sum, and again from a reduce-scatter and an all-gather, whose total matches the sum computed on a single GPU, and name what you built as the field's standard collectives, as MPI and torch.distributed call them.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 163 | multi-gpu-communication 3.1 | Write one-sided | Two-GPU Communication | simulator-multi | 1 |
| 164 | multi-gpu-communication 3.2 | Exchange tensors all-to-all | Two-GPU Communication | simulator-multi | 1 |
| 165 | multi-gpu-communication 3.3 | Read back a peer's write | Two-GPU Communication | simulator-multi | 1 |
| 166 | multi-gpu-communication 3.4 | Build an all-reduce | Two-GPU Communication | simulator-multi | 2 |
| 167 | multi-gpu-communication 3.5 | Check against one GPU | Two-GPU Communication | simulator-multi | 1 |
| 168 | multi-gpu-communication 3.6 | Name the standard collectives | Two-GPU Communication | pod-only | 1 |

### Course 15: GPU Node Triage (`gpu-node-triage`)

#### Chapter 1: Failure Reports and Automated Node Checks (lessons 169 to 178)

By the end you can cut a failing two-GPU job down to the fewest stages that still fail the same way and write a report, holding the versions and the simulated GPUs it ran on, from which the failure can be repeated, write a node check script that judges free disk against the pod's own scratch limit, that asks the simulated GPUs, work out a job's energy, its cost and the GPU-hours a shared budget gives from stated power, time and prices, make the check safe to rerun, have a Git hook run the GPU checks on every commit, find the failing check and line in a saved log and in a live one, and make the checks fail when a kernel's instruction count gets worse, telling a regression from a count that stayed the same or got better and working out from the launch records that only the instructions per wave changed, write one matching rule as a Python regular expression with test lines and test it with pytest tests of your own, and attribute a two-rank failure to the rank and cause it started from with tested rules, keeping the other ranks' errors as symptoms.

| No. | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 169 | gpu-node-triage 1.1 | Reduce a failing job | Failure Triage & Reproduction | simulator-multi | 1 |
| 170 | gpu-node-triage 1.2 | Write a failure report | Failure Triage & Reproduction | simulator-gpu | 1 |
| 171 | gpu-node-triage 1.3 | Script a node check | Failure Triage & Reproduction | simulator-gpu | 1 |
| 172 | gpu-node-triage 1.4 | Work out energy, cost and access | Node Checks & Regression Checks | pod-only | 1 |
| 173 | gpu-node-triage 1.5 | Make a check safe to rerun | Node Checks & Regression Checks | simulator-gpu | 1 |
| 174 | gpu-node-triage 1.6 | Run checks on every commit | Node Checks & Regression Checks | simulator-gpu | 1 |
| 175 | gpu-node-triage 1.7 | Read a failed check log | Node Checks & Regression Checks | simulator-gpu | 1 |
| 176 | gpu-node-triage 1.8 | Fail on a worse count | Node Checks & Regression Checks | simulator-gpu | 2 |
| 177 | gpu-node-triage 1.9 | Write and test one matching rule | Failure Triage & Reproduction | simulator-gpu | 1 |
| 178 | gpu-node-triage 1.10 | Attribute a failure to its root rank | Failure Triage & Reproduction | simulator-multi | 1 |

## 6. Totals

| Measure | Value |
|---|---|
| Lessons | 178 |
| Labs | 245 |
| Labs by kind | python 204, cpp 0, terminal 41 |
| Lessons by lab tag | simulator-gpu 68, simulator-multi 48, pod-only 62 |
| Courses | 15 |
| Chapters | 36 |

| Course | Chapters | Lessons | Labs | python | cpp | terminal | simulator-gpu | simulator-multi | pod-only |
|---|---|---|---|---|---|---|---|---|---|
| Python Essentials for Agent Builders | 12 | 57 | 93 | 93 | 0 | 0 | 0 | 0 | 57 |
| Linux and Shell on a GPU Machine | 2 | 20 | 29 | 6 | 0 | 23 | 11 | 8 | 1 |
| Developer Tools | 1 | 2 | 3 | 3 | 0 | 0 | 0 | 2 | 0 |
| PyTorch: First Tensors | 1 | 4 | 4 | 4 | 0 | 0 | 3 | 1 | 0 |
| PyTorch: Shapes | 2 | 3 | 5 | 5 | 0 | 0 | 3 | 0 | 0 |
| Maths: Bits and Matrices | 2 | 7 | 10 | 10 | 0 | 0 | 5 | 2 | 0 |
| Maths: Change and Chance | 2 | 5 | 7 | 7 | 0 | 0 | 4 | 1 | 0 |
| PyTorch: Computing With Tensors | 1 | 2 | 4 | 4 | 0 | 0 | 1 | 1 | 0 |
| LLM Basics | 2 | 15 | 21 | 21 | 0 | 0 | 14 | 1 | 0 |
| Model Sizing | 1 | 3 | 4 | 4 | 0 | 0 | 3 | 0 | 0 |
| The ROCm Stack | 3 | 16 | 18 | 10 | 0 | 8 | 11 | 5 | 0 |
| ROCm Troubleshooting | 2 | 8 | 9 | 2 | 0 | 7 | 3 | 5 | 0 |
| From Framework to GPU | 1 | 4 | 4 | 4 | 0 | 0 | 2 | 0 | 2 |
| Multi-GPU Communication | 3 | 22 | 23 | 22 | 0 | 1 | 1 | 20 | 1 |
| GPU Node Triage | 1 | 10 | 11 | 9 | 0 | 2 | 7 | 2 | 1 |
| **Total** | **36** | **178** | **245** | 204 | 0 | 41 | 68 | 48 | 62 |

## 7. Still to verify on the lab image

Lab lines on this path marked `UNTESTED:` (7 of 245), each with the check it owes:

| No. | Lesson | Lab | Check owed |
|---|---|---|---|
| 65 | linux-and-shell-on-a-gpu-machine 1.8 "Repeat commands with loops" | 1 loops-and-waits | files/launch_size.sh and files/gpu_name.py on the lab image, and the timing of the wait step against the test's background writer |
| 66 | linux-and-shell-on-a-gpu-machine 1.9 "Read JSON launch records with jq" | 1 read-launch-records | jq in the bodha-amd-gpu-lab image, and that every instruction-mix record line on standard error is one JSON object starting with `{` that holds kernel_name and grid |
| 74 | linux-and-shell-on-a-gpu-machine 2.8 "Run a script with options from Python" | 1 options-and-subprocess | child Python processes started by the tests attaching to the simulated GPU beside the test's own process (developer-tools 3.1 lab 1 starts them the same way) |
| 75 | linux-and-shell-on-a-gpu-machine 2.9 "Find text with Python regular expressions" | 1 regex-kernel-log | files/kernel_log_b.txt (a second recording whose addresses differ) and logs.kernel_log on a Python GPU program under `rj-plugin logging |
| 76 | linux-and-shell-on-a-gpu-machine 2.10 "Pass functions as values" | 1 functions-as-values | gpu.sum_on with an empty list on the CPU (the total 0.0 case) |
| 77 | linux-and-shell-on-a-gpu-machine 2.11 "Write a generator" | 1 lazy-gpu-chunks | gpu.py's counter of sums (new for this lab) |
| 177 | gpu-node-triage 1.9 "Write and test one matching rule" | 1 one-rule | files/oom_job.py's out-of-memory line from one process alone (measured only inside the two-rank capstone job), and the visible test running pytest on the student file in a subprocess |

Supplied files these labs assume that are not built yet (compiled programs, and helper files supplied to more than one lesson); no lab on this path assumes a model:

| Supplied file | Kind | Lessons (No.) |
|---|---|---|
