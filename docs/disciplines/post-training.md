# LLM Post-Training Engineering

## 1. Card

- **Name:** LLM Post-Training Engineering
- **Description:** Fine-tune a small language model, then train it further with reinforcement learning on a simulated GPU, and prove on held-out data whether each step helped.
- **Person noun:** post-training engineer ("What a post-training engineer does")
- **Size:** 301 lessons, 426 labs, 16 courses

In plain words: *fine-tuning* means you keep training a model that already works, on your own examples, so it gets better at one task. *Reinforcement learning* means you train it from scores for its answers instead of from the right answers. *Post-training* is the name for both, because they happen after the model's first, expensive training.

**Where you work.** Everything runs in a browser lab; there is nothing to install on your own computer. The labs on this path are 403 python labs and 23 terminal labs. The GPU in the lab is a simulator of an data-center GPU. It runs the same GPU programs a real one would and is used to check that results are right; it does not measure speed. The language models are tiny ones supplied with the labs: `sum-tiny-base` (one layer, width 32, 17,822 parameters; pretrained so that it writes numbers but gets most sums wrong), `sum-tiny-ft` (the same model already fine-tuned on sums) and `sum-deep-base` (the same design with four layers, named in 6 labs; fine-tuning-in-practice 5.4 runs it split over the two simulated GPUs). A training lab runs at most 30 training steps, or 12 GRPO updates, per script, so it finishes in lab time; every technique is the one used on large models. Every lab starts from supplied files, never from files you made in an earlier lab.

**What comes first.** You need no programming before you start. The path starts with the existing course Python Essentials for Agent Builders (chapters 1 to 11 and 13), which teaches the terminal, VS Code, Python and pytest that every lab uses. The lab terminal comes next: Linux and Shell on a GPU Machine course teaches the commands, scripts and shell functions, the lab machine and its simulated GPU, and the GPU memory counter that the training labs read. The maths is school level and is taught inside the path, in three short maths courses, each placed before the course that first uses it.

**How the path runs (301 lessons, 426 labs, 16 courses).** Each lesson has reading, a quiz of at most 10 questions and one to three labs: 198 lessons have one, 81 lessons have two and 22 lessons have three. You take the 16 courses one after another in the order of section 4, and inside a course the chapters this path uses, in order, with every lesson of each of those chapters. Lesson numbers on this page are positions on this path. Chapter numbers inside a course sometimes skip (for example LLM Basics goes from chapter 2 to chapter 4); the skipped chapters are not needed for this job and are left out on purpose.

**Your first run on the simulated GPU is lesson 63** (Linux and Shell on a GPU Machine, Open the lab terminal).

**The main task of this job comes first at lesson 155** (Your First Fine-Tune, Fine-tune for one epoch): you fine-tune the small pretrained language model on the simulated GPU and show that its loss on held-out data fell. 146 foundation lessons come before the course that holds it: 62 of Python, in the existing Python course, 20 on the lab terminal and machine, 19 on how a language model runs, 27 on PyTorch tensors, gradients and training loops and 18 of school-level maths. Then the first 8 lessons of Your First Fine-Tune prepare the training data, load the model and measure its starting loss, and the next lesson is the fine-tune.

## 2. What you'll ship

**Capstone:** reinforcement-learning-for-llms 10.4 (Apply GRPO to a pretrained model), lab 1 `grpo-capstone`: Design the reward for the sums task, defend it against reward hacking, and run GRPO with the verifier and a frozen reference on sum-tiny-ft for 12 updates at each of the seeds 0, 1 and 2. Graded by rubric (report + oral): correctness on the hidden simulator tests 30%; design and justification (report) 25%; prediction against counted memory 15%; the learner's own edge-case tests 10%; honesty about the simulator (no speed claims) 10%; 5-minute oral or written explanation 10%.

**1. Prepare training data** that a fine-tuning run can trust
- Turn prompt and response pairs into JSONL, apply a chat template and build a loss mask
- Clean and deduplicate examples, then split training from held-out data with no overlap
- Batch examples by length with padding and show a padded batch gives the same loss

**2. Fine-tune a small pretrained language model** in full and with LoRA adapters
- Run supervised fine-tuning end to end and stop when held-out loss starts to rise
- Add LoRA adapters to named layers of a frozen model and compare adapter ranks and targets
- Merge a trained adapter into the base weights and check that the outputs still match

**3. Train a language model from rewards** with policy-gradient RL, from REINFORCE to GRPO
- Implement REINFORCE on a small policy, then add a baseline, importance ratios and clipping
- Build the GRPO loss from group-scored answers, a clipped ratio and a KL penalty to a reference
- Apply GRPO across three seeds and judge held-out accuracy gains with a paired confidence interval

**4. Build graders and rewards** that score answers without being fooled
- Write verifiers that extract a final answer and accept equal values such as 1/2 and 0.5
- Compose a reward from correctness, format and length, and give truncated answers zero
- Find answers that earn reward without solving the task and change the reward to stop them

**5. Collect rollouts and train on them** including multi-turn ones
- Generate on the simulated GPU and record each answer's tokens, logprobs and reward
- Let an environment reply between turns and mask the loss to tokens the model wrote
- Run GRPO updates on two-turn rollouts and compare held-out reward before and after

**6. Prove the model improved** on held-out data and catch what got worse
- Report held-out loss, perplexity and task accuracy for the base and fine-tuned models side by side
- Run a second test set to detect the skills fine-tuning made worse
- Repeat runs across seeds and report a change only when its paired 95% interval excludes zero

**7. Account for a training run's memory** and cut it while the results stay right
- Estimate training memory from weights, gradients, optimizer state and activations, then compare the peak counter
- Cut memory with BF16 activations, recomputation and gradient accumulation, and show results stay right
- Compare GPU memory after one step of full fine-tuning and one step of LoRA

**8. Track, debug and hand over a run** so another engineer can repeat it
- Log every run's settings, seed and metrics, resume a stopped run and check a rerun repeats
- Find where training blew up, roll back to a healthy checkpoint and write a reproduction report
- Save a model folder a fresh program can load, quantize it to 8 bits and measure the drop

## 3. Skill graph (11 groups)

Each lesson has one to three labs and belongs to one skill group. A passed lab moves its lesson's group toward 100%. Groups 8 to 11 are the foundations; they fill first, so progress shows from the first lessons.

| Order | Name | Description | Weight | Lessons | Labs |
|---|---|---|---|---|---|
| 1 | Supervised Fine-Tuning & LoRA | Fine-tune a small pretrained model on your own examples: the training loop, learning-rate schedules, early stopping, LoRA adapters on a frozen base, rank and target choice, merging, DPO and distillation. | 1.5 | 15 | 21 |
| 2 | Policy-Gradient RL for LLMs | Train a language model from rewards: REINFORCE, baselines and advantages, importance ratios, clipping, group-relative advantages, a KL penalty to a reference model, and the GRPO loss on recorded rollouts. | 1.4 | 30 | 37 |
| 3 | Rewards, Environments & Rollouts | Produce training samples you can trust: verifiers that check answers as text or exact values, composite rewards, zero for cut-off answers, reward-hacking fixes, environments and multi-turn rollouts with loss masks. | 1.3 | 19 | 24 |
| 4 | Training Data Preparation | Chat-format training data: JSONL examples, chat templates, cleaning and deduplication, leak-free splits, loss masks, padded batches, and packing several sequences into one row. | 1.2 | 8 | 9 |
| 5 | Held-Out Evaluation & Regression Checks | Decide whether a checkpoint beat the one before it: held-out loss, perplexity, task accuracy, before-and-after reports, forgetting checks and repeats across seeds with confidence intervals. | 1.2 | 11 | 15 |
| 6 | Training Memory & Precision | Know where a training run's memory goes and keep results right: tensor bytes, memory estimates with activations, allocator counters, bfloat16 mixed precision, gradient accumulation, recomputation and two-GPU splits. | 1.1 | 24 | 34 |
| 7 | Run Tracking, Diagnosis & Handover | Keep runs reproducible and hand them over: run logs, resuming, determinism, gradient blow-ups and rollback, reproduction reports, a loadable model folder and the accuracy cost of 8-bit quantization. | 1.0 | 17 | 26 |
| 8 | Language Model Basics | What a language model does when it runs: tokens, chat templates, config and weights, logits, the generation loop, sampling and logprobs, attention, the feed-forward block, experts and the KV cache. | 0.6 | 38 | 61 |
| 9 | PyTorch & Lab Foundations | The lab terminal and machine every training lab rests on: pipes, scripts, the simulated GPU and its memory counter, then PyTorch tensors, automatic gradients, modules, losses, optimizers and the training loop. | 0.5 | 53 | 71 |
| 10 | Maths for Training | The school-level maths the rest uses, taught just before it is needed: bits and stored decimals, vectors and matrices, slopes, exp and logarithms, probability, expected value, spread and plots. | 0.5 | 24 | 30 |
| 11 | Python for Post-Training Engineering | The Python every lab is written in, from the Python Essentials for Agent Builders course: scripts, data types, control flow, functions, modules, classes, files and JSON, exceptions and pytest. | 0.4 | 62 | 98 |
|  | **Total** |  | **10.7** | **301** | **426** |

Which groups each responsibility fills: 1 -> group 4; 2 -> group 1; 3 -> group 2; 4 -> group 3; 5 -> groups 3 and 2; 6 -> group 5; 7 -> group 6; 8 -> group 7.

## 4. Your courses

**Basics first.** Start with the 158 Basic lessons of this path, in path order: a short end-to-end overview of the whole discipline, with a hands-on lab in every course, before you go deep. They cover the Python you need; the lab terminal and the simulated GPU; vectors, slopes, probabilities and logarithms; PyTorch shapes, gradients, modules, losses, optimizers and a training loop; how an LLM runs and trains: tokens, logits, attention, the KV cache, prefill and decode, batching, work and bytes, devices and one training step; preparing chat data and your first fine-tune with a held-out check; sampling and attention scores; averaging over many trials; the ROCm families and hidden syncs; a parameter count; freezing the base model, adding a LoRA adapter and training only it, and scoring task accuracy; and reinforcement learning up to a reward-driven REINFORCE update, an exact-answer verifier and a first look at GRPO and DPO. 51 of them are Python Essentials lessons; if you pass the Python Essentials placement exam, you skip those. Then take the other 143 lessons, the Advanced ones, including the capstone.

You take the courses in this order. A course is taken once; where this path does not need a chapter, the chapter is left out.

| Order | Course | What it teaches | Chapters taken | Lessons taken |
|---|---|---|---|---|
| 1 | Python Essentials for Agent Builders | The existing GenBodha course that takes a learner from the terminal and VS Code through Python's types, control flow, functions, modules, lists, dictionaries, classes, files, JSON, errors, tests, configuration, decorators and context managers, reused as it is at the start of every discipline path. | 13 of 13 | 62 |
| 2 | Linux and Shell on a GPU Machine | You learn to work in the lab's Linux terminal on the lab machine's own GPU material: run and join commands on rocminfo reports, the simulator's kernel log and its launch records, write small shell scripts and functions that start programs on the two simulated GPUs, look at the machine, its GPUs and the simulator that plays them, tell a GPU run from a CPU run by the GPU memory counter and the launch records, log a program's GPU work, repeat commands and read JSON records in the shell, and use Python's argparse, subprocess, regular expressions, functions as values and generators, every lab running on the simulated GPU except two that read a saved device list and a saved log. | 2 of 2 | 20 |
| 3 | PyTorch: First Tensors | You create your first PyTorch tensors on the CPU and on the simulated GPU, find the GPU from Python and move a tensor to it and back, predicting the GPU memory each GPU tensor takes, and hand a tensor's numbers to NumPy and back. | 1 of 1 | 4 |
| 4 | Maths: Bits and Matrices | You learn the number work that GPU programs rest on, binary and hexadecimal, how a decimal number is stored in bits, and vectors and matrices up to the matrix product, and you do each on the simulated GPU, checking your predictions of the bytes its memory counter shows and of the kernel launches its launch records list, and, for a vector's norm, of the work-items, waves and workgroups a launch became (a foundation course, not maths credit). | 3 of 5 | 9 |
| 5 | PyTorch: Shapes | You learn to read a tensor's shape, take parts of it, reduce it along a dimension, combine tensors of different shapes and count the bytes a tensor takes, all on the simulated GPU, checking each with the GPU memory counter or the launch records of the kernels it ran. | 3 of 3 | 5 |
| 6 | LLM Basics | You learn what a language model reads and writes, what is in its files and how it produces text one token at a time, running a tiny model on the simulated GPU, predicting and checking with the GPU memory counter the memory its IDs and weights take, and counting from the simulator's launch records the kernels a forward pass and a pick launch, with chat templates, weight memory and stop conditions for the paths that go on to serve or fine-tune a model, and a comparison of tokenizer kinds for the inference path; every lab runs on the simulated GPU except the CPU-only tokenizer comparison, which says why. | 3 of 4 | 19 |
| 7 | Maths: Change and Chance | You learn to measure how fast a value changes and to read and sample from a list of probabilities, with the logarithm and the slopes of curves for the paths that need them, and you run each on up to a million numbers on the simulated GPU, checking the results against the CPU, seeing where float32 rounding shows, predicting the GPU memory the work takes and reading from the launch records how many launches, workgroups and instructions per wave it became (a foundation course, not maths credit). | 4 of 4 | 9 |
| 8 | PyTorch: Computing With Tensors | Every path starts with matrix products and softmax on the simulated GPU, read through the launch records of the kernels they start, and the kernel and post-training paths go on to batched products and gradients, a matrix product's two gradients worked out by hand among them, the post-training path to modules, losses and a complete GPU training loop that fine-tunes a small model for one step, checked against the CPU, the launch records and the GPU memory counter. | 5 of 5 | 18 |
| 9 | Your First Fine-Tune | You prepare chat training data, load a small pretrained language model and fine-tune it for one epoch, checking the result on held-out examples it never saw, with the token batches, loss masks, losses, generated replies and training steps running on the simulated GPU while you read the GPU memory they take and the kernel launches they become, and the cleaning and splitting of the data running on the CPU. | 2 of 2 | 9 |
| 10 | Maths: Averages and Plots | You learn to combine probabilities over steps, to average over many trials, to measure how much repeated runs differ, and to plot and compare curves, doing each also for up to a million cases on the simulated GPU and reading what the work became there: the GPU memory it took and the kernels it launched (a foundation course, not maths credit). | 1 of 1 | 6 |
| 11 | LLM Inference Mechanics | You open up text generation on the simulated GPU, starting with how the next token is chosen and going on, as far as your path needs, to what one model layer computes (rotary positions, SwiGLU, residuals and norms, a whole mixture-of-experts layer), why keys and values are cached and how a sliding window bounds them, how an engine batches requests, reuses, offloads and routes prefixes, what 8-bit and lower-bit weights cost in accuracy and memory, and how speculative decoding drafts and verifies tokens, with every lab running your code on the simulated GPU and making you check something true about how it ran: the GPU memory each piece takes against your own prediction, which launches change with a setting and which do not, how many workgroups and compute units a product or a softmax could occupy, the CPU's waits for the GPU, and the engine's steps, KV blocks and cached tokens. | 5 of 10 | 18 |
| 12 | From Framework to GPU | You learn how ROCm's tools, projects and libraries are layered from PyTorch, vLLM and Triton down to the GPU, at the depth your path needs: the families, the main chain of libraries and what a running framework loads on every path, one call traced through the runtime to its kernel, the library behind each kernel and the points where tools attach on the inference and kernel paths, the compile paths to a gfx950 code object and hipBLASLt's own dependencies on the kernel path, and the CUDA names of GPU hardware and tools with their AMD counterparts on the kernel path. | 1 of 4 | 4 |
| 13 | PyTorch: Dtypes and Devices | Chapters a path takes as it needs them: how a tensor's shape and number format change its memory and accuracy and how to check a GPU result against the CPU, how strides and floating-point formats are laid out, and how to see when a program waits for the GPU and how much GPU memory it holds, each checked on the simulated GPU with its memory counter, launch records or a wait counter. | 2 of 3 | 7 |
| 14 | Model Sizing | You turn a model's config into its parameter count, total and active, its weight bytes at each number format and the GPUs they need, checked on the simulated GPU with the GPU memory counter, and on the kernel and post-training paths also the KV cache, logits and matrix work one token takes and the model's memory before and after quantization, checked with the counter or the launch records; the course needs only the first PyTorch tensors, and every lab runs on the simulated GPU except the bits-per-weight arithmetic, which says why. | 2 of 2 | 5 |
| 15 | Fine-Tuning in Practice | You learn to fine-tune well: learning-rate schedules and low-rank adapters written by hand and with PEFT, honest evaluation against the base model across seeds, fitting a run into memory with optimizer-state estimates, bfloat16 autocast and float32 master copies, the matrix products of a training step, gradient accumulation, sequence packing, adapters, recomputed activations, CPU offload, a fused loss, a compiled step and memory snapshots, saving and quantizing the result with torchao, quantization-aware training and adapters over an 8-bit base, tracking, resuming, hashing and diagnosing runs, and data-parallel, sharded and pipelined training on two GPUs, with the training, evaluation, saving and quantizing running on the simulated GPU while you check your predictions of the GPU memory each model copy, gradient, optimizer state and kept activation takes and read from the launch records and runtime logs the kernels each step, adapter, batch and seed launched, and a few of its labs (deciding from hand-written loss curves and seed results, scoring reply text, building a report table, logging, finding and plotting saved runs, and mapping a framework recipe) working on the CPU. | 5 of 5 | 48 |
| 16 | Reinforcement Learning for LLMs | You learn reinforcement learning from a slot-machine game up to training a language model with rewards: policies, policy gradients, reuse of old samples, group advantages, replaying saved tokens, rollout-trainer mismatches from quantized layers and flipped experts, KL penalties and GRPO, training on preference pairs with DPO, weight sync to a rollout worker, distillation, verifiers and reward design, multi-turn rollouts and the diagnosis of a failing run, with most of its labs running on the simulated GPU as batches of thousands of bandit pulls, episodes, policies, answer groups or rollouts at once while you read from the launch records, the GPU memory counter and the count of CPU waits what each batch became there, and the rest (the grid's single-episode contract, the verifiers and other text checks, token re-encoding and reading saved logs) working on the CPU. | 10 of 10 | 58 |
| | **Total** | | **62** | **301** |

## 5. Lesson map

The lessons in the order you meet them. Lab tag: `simulator-gpu` = at least one of the lesson's labs runs on the simulated GPU; `simulator-multi` = a lab of the lesson uses two simulated GPUs; `pod-only` = every lab runs in the lab pod without the GPU. Labs = how many labs the lesson has.

### Course 1: Python Essentials for Agent Builders (`python-essentials-for-agent-builders`)

#### Chapter 1: Your Dev Environment

Chapter goal: By the end you can move between folders and tell absolute from relative paths with cd, ls and pwd, create, move, copy and delete files and folders from the terminal, set up VS Code with its Python extension, and work in its integrated terminal with a chosen shell and its shortcuts.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 1 | python-essentials-for-agent-builders 1.1 | Navigate filesystem with terminal | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 2 | python-essentials-for-agent-builders 1.2 | Manage files from command line | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 3 | python-essentials-for-agent-builders 1.3 | Set up VS Code | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 4 | python-essentials-for-agent-builders 1.4 | Configure terminal in VS Code | 9. PyTorch & Lab Foundations | pod-only | 1 |

#### Chapter 2: Python, Git & Package Management

Chapter goal: By the end you can install and check Python and make a virtual environment, write and run a first script from the terminal and from VS Code, try expressions in the REPL, start a Git repository with a .gitignore and a first commit, stage, commit and read the history, and install packages with pip and list them in requirements.txt.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 5 | python-essentials-for-agent-builders 2.1 | Install and verify Python | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 6 | python-essentials-for-agent-builders 2.2 | Write hello world script | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 7 | python-essentials-for-agent-builders 2.3 | Use Python REPL | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 8 | python-essentials-for-agent-builders 2.4 | Initialize Git repository | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 9 | python-essentials-for-agent-builders 2.5 | Track changes with Git | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 10 | python-essentials-for-agent-builders 2.6 | Install packages with pip | 9. PyTorch & Lab Foundations | pod-only | 1 |

#### Chapter 3: Variables & Basic Types

Chapter goal: By the end you can name and reassign variables, work with strings and their methods, compute with integers and floats including integer division and modulo, combine comparisons with and, or and not, and format text and numbers with f-strings.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 11 | python-essentials-for-agent-builders 3.1 | Create and name variables | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 12 | python-essentials-for-agent-builders 3.2 | Work with strings | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 13 | python-essentials-for-agent-builders 3.3 | Work with numbers | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 14 | python-essentials-for-agent-builders 3.4 | Work with booleans | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 15 | python-essentials-for-agent-builders 3.5 | Format with f-strings | 9. PyTorch & Lab Foundations | pod-only | 1 |

#### Chapter 4: Control Flow

Chapter goal: By the end you can choose between branches with if, elif and else, loop over ranges, strings and enumerate with for, repeat with while until a condition holds, and leave or skip loop passes with break and continue.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 16 | python-essentials-for-agent-builders 4.1 | Make decisions with if/elif/else | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 17 | python-essentials-for-agent-builders 4.2 | Iterate with for loops | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 18 | python-essentials-for-agent-builders 4.3 | Repeat with while loops | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 19 | python-essentials-for-agent-builders 4.4 | Control loop execution | 9. PyTorch & Lab Foundations | pod-only | 1 |

#### Chapter 5: Functions

Chapter goal: By the end you can define and call functions, give them parameters with defaults, return one or several values, document them with docstrings, and tell local from global variables.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 20 | python-essentials-for-agent-builders 5.1 | Define and call functions | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 21 | python-essentials-for-agent-builders 5.2 | Use parameters | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 22 | python-essentials-for-agent-builders 5.3 | Return values | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 23 | python-essentials-for-agent-builders 5.4 | Document with docstrings | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 24 | python-essentials-for-agent-builders 5.5 | Understand scope | 9. PyTorch & Lab Foundations | pod-only | 1 |

#### Chapter 6: Modules & Imports

Chapter goal: By the end you can import from the standard library, write your own module with a __name__ guard, see and extend where Python looks for modules, and build a package with __init__.py.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 25 | python-essentials-for-agent-builders 6.1 | Import standard library | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 26 | python-essentials-for-agent-builders 6.2 | Create custom modules | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 27 | python-essentials-for-agent-builders 6.3 | Understand Python path | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 28 | python-essentials-for-agent-builders 6.4 | Create packages | 9. PyTorch & Lab Foundations | pod-only | 3 |

#### Chapter 7: Lists & Tuples

Chapter goal: By the end you can create lists and reach their items by index, change, sort and reverse them, take slices with a step, build them with comprehensions, and use and unpack tuples.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 29 | python-essentials-for-agent-builders 7.1 | Create and access lists | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 30 | python-essentials-for-agent-builders 7.2 | Modify lists | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 31 | python-essentials-for-agent-builders 7.3 | Slice lists | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 32 | python-essentials-for-agent-builders 7.4 | Use list comprehensions | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 33 | python-essentials-for-agent-builders 7.5 | Work with tuples | 9. PyTorch & Lab Foundations | pod-only | 3 |

#### Chapter 8: Dictionaries & Sets

Chapter goal: By the end you can create dictionaries and read them safely with get, add, update, delete and merge their entries, loop over keys, values and items, reach into nested dictionaries, and use sets and their operations.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 34 | python-essentials-for-agent-builders 8.1 | Create and access dicts | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 35 | python-essentials-for-agent-builders 8.2 | Modify dictionaries | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 36 | python-essentials-for-agent-builders 8.3 | Iterate over dicts | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 37 | python-essentials-for-agent-builders 8.4 | Work with nested dicts | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 38 | python-essentials-for-agent-builders 8.5 | Use sets | 9. PyTorch & Lab Foundations | pod-only | 1 |

#### Chapter 9: Classes & Dataclasses

Chapter goal: By the end you can define a class with __init__, model data with dataclasses and typed fields, add methods and properties, give fields defaults, and extend a class by inheritance with super().

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 39 | python-essentials-for-agent-builders 9.1 | Understand class basics | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 40 | python-essentials-for-agent-builders 9.2 | Create dataclasses | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 41 | python-essentials-for-agent-builders 9.3 | Add methods | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 42 | python-essentials-for-agent-builders 9.4 | Use default values | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 43 | python-essentials-for-agent-builders 9.5 | Basic inheritance | 9. PyTorch & Lab Foundations | pod-only | 1 |

#### Chapter 10: Files, JSON & Error Handling

Chapter goal: By the end you can read and write text files with a with statement, read and write JSON, handle paths with pathlib, catch and clean up after exceptions, and define and raise your own exceptions.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 44 | python-essentials-for-agent-builders 10.1 | Read and write files | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 45 | python-essentials-for-agent-builders 10.2 | Work with JSON | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 46 | python-essentials-for-agent-builders 10.3 | Use pathlib | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 47 | python-essentials-for-agent-builders 10.4 | Handle exceptions | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 48 | python-essentials-for-agent-builders 10.5 | Create custom exceptions | 9. PyTorch & Lab Foundations | pod-only | 3 |

#### Chapter 11: Basic Testing

Chapter goal: By the end you can check results with assert, write test functions for normal and edge cases, run them with pytest and read its report, and test dataclasses, methods and the errors they raise with simple fixtures.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 49 | python-essentials-for-agent-builders 11.1 | Use assert statements | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 50 | python-essentials-for-agent-builders 11.2 | Create test functions | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 51 | python-essentials-for-agent-builders 11.3 | Run pytest | 9. PyTorch & Lab Foundations | pod-only | 3 |
| 52 | python-essentials-for-agent-builders 11.4 | Test classes | 9. PyTorch & Lab Foundations | pod-only | 3 |

#### Chapter 12: Environment Variables & Configuration

Chapter goal: By the end you can read environment variables with os.environ, keep secrets in a .env file left out of Git, load it with python-dotenv, handle missing variables with defaults and clear errors, and organise settings in a config module with a .env.example.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 53 | python-essentials-for-agent-builders 12.1 | Understand environment variables | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 54 | python-essentials-for-agent-builders 12.2 | Use .env files | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 55 | python-essentials-for-agent-builders 12.3 | Load with python-dotenv | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 56 | python-essentials-for-agent-builders 12.4 | Handle missing variables | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 57 | python-essentials-for-agent-builders 12.5 | Organize configuration | 9. PyTorch & Lab Foundations | pod-only | 1 |

#### Chapter 13: Decorators & Context Managers

Chapter goal: By the end you can read how a decorator wraps a function, write decorators with functools.wraps, use the with statement and several context managers together, write your own context managers, and combine decorators and context managers as LLM libraries do.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 58 | python-essentials-for-agent-builders 13.1 | Understand decorators | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 59 | python-essentials-for-agent-builders 13.2 | Write simple decorators | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 60 | python-essentials-for-agent-builders 13.3 | Use context managers | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 61 | python-essentials-for-agent-builders 13.4 | Write context managers | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 62 | python-essentials-for-agent-builders 13.5 | Combine patterns | 9. PyTorch & Lab Foundations | pod-only | 1 |

### Course 2: Linux and Shell on a GPU Machine (`linux-and-shell-on-a-gpu-machine`)

#### Chapter 1: The Terminal and Shell Scripts

Chapter goal: By the end you can run commands in the lab terminal and list the lab machine's two simulated GPUs with rocminfo, join commands with pipes and filters to pull the one line or number you want out of a rocminfo report or the simulator's kernel log and count a GPU program's kernel launches, send a GPU program's output, its errors and its launch records to separate files, store a command's output, do arithmetic on it and act on the exit status of a GPU check with if, and write scripts and shell functions that take arguments, give back a status, start GPU programs on a chosen GPU and read the size of a launch from its record, repeat commands with for and while loops, print an aligned table with printf, add up a column with awk and wait for a GPU job's result file with sleep, and read a GPU program's JSON launch records with jq.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 63 | linux-and-shell-on-a-gpu-machine 1.1 | Open the lab terminal | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 64 | linux-and-shell-on-a-gpu-machine 1.2 | Keep and count lines with pipes | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 65 | linux-and-shell-on-a-gpu-machine 1.3 | Pick fields with cut, awk and sort | 9. PyTorch & Lab Foundations | simulator-multi | 1 |
| 66 | linux-and-shell-on-a-gpu-machine 1.4 | Send output to a file | 9. PyTorch & Lab Foundations | simulator-multi | 2 |
| 67 | linux-and-shell-on-a-gpu-machine 1.5 | Capture output and exit status | 9. PyTorch & Lab Foundations | simulator-multi | 2 |
| 68 | linux-and-shell-on-a-gpu-machine 1.6 | Run a script with arguments | 9. PyTorch & Lab Foundations | simulator-multi | 2 |
| 69 | linux-and-shell-on-a-gpu-machine 1.7 | Write shell functions | 9. PyTorch & Lab Foundations | simulator-multi | 2 |
| 70 | linux-and-shell-on-a-gpu-machine 1.8 | Repeat commands with loops | 9. PyTorch & Lab Foundations | simulator-multi | 1 |
| 71 | linux-and-shell-on-a-gpu-machine 1.9 | Read JSON launch records with jq | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |

#### Chapter 2: The Machine, Its GPU and a Program's Log

Chapter goal: By the end you can show the lab machine's CPU, memory, disk and GPUs and the running programs, among them the simulator that plays the GPU, read your pod's own CPU and memory limits against the node's, tell a program's GPU run from its CPU run by the GPU memory counter, whose growth you predict in 512-byte allocation blocks, and by its addition kernel's launch record, read a device file's numbers, find the device file a driver created and show the simulated GPU working without one, choose the GPUs a program sees with an exported variable and tell them apart by identifier, list the libraries a GPU program loads, count its launch blocks and make it start by putting a missing library's folder back on the library path, log a program's GPU work and read a log back in order, write a Python script that reads its options with argparse and start it from Python with subprocess, find text in a kernel log with Python regular expressions, pass functions as values, and write a generator that adds chunks of a list on the GPU only when asked.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 72 | linux-and-shell-on-a-gpu-machine 2.1 | Meet the Linux machine | 9. PyTorch & Lab Foundations | simulator-gpu | 2 |
| 73 | linux-and-shell-on-a-gpu-machine 2.2 | Read your pod's limits | 9. PyTorch & Lab Foundations | simulator-multi | 1 |
| 74 | linux-and-shell-on-a-gpu-machine 2.3 | Meet the GPU | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 75 | linux-and-shell-on-a-gpu-machine 2.4 | Read device files | 9. PyTorch & Lab Foundations | simulator-gpu | 2 |
| 76 | linux-and-shell-on-a-gpu-machine 2.5 | Export shell variables | 9. PyTorch & Lab Foundations | simulator-multi | 2 |
| 77 | linux-and-shell-on-a-gpu-machine 2.6 | Inspect shared libraries | 9. PyTorch & Lab Foundations | simulator-multi | 2 |
| 78 | linux-and-shell-on-a-gpu-machine 2.7 | Write log messages | 9. PyTorch & Lab Foundations | simulator-gpu | 2 |
| 79 | linux-and-shell-on-a-gpu-machine 2.8 | Run a script with options from Python | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 80 | linux-and-shell-on-a-gpu-machine 2.9 | Find text with Python regular expressions | 9. PyTorch & Lab Foundations | simulator-multi | 1 |
| 81 | linux-and-shell-on-a-gpu-machine 2.10 | Pass functions as values | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 82 | linux-and-shell-on-a-gpu-machine 2.11 | Write a generator | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |

### Course 3: PyTorch: First Tensors (`pytorch-first-tensors`)

#### Chapter 1: First Tensors and the GPU

Chapter goal: By the end you can create a tensor from a Python list or a fill value directly on the CPU or on the simulated GPU and check both hold the same numbers, predict the bytes a tensor takes and see the GPU memory counter grow by them for the GPU tensor only, check from PyTorch that a GPU is available and print its name, count, architecture and memory size in GiB and whether a number of bytes fits in its free memory, move a tensor to the GPU and back while checking which device holds it and the memory its GPU copy takes and gives back, and hand a GPU tensor's numbers to NumPy through the CPU and back to the GPU.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 83 | pytorch-first-tensors 1.1 | Create tensors | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 84 | pytorch-first-tensors 1.2 | Find the GPU | 9. PyTorch & Lab Foundations | simulator-multi | 1 |
| 85 | pytorch-first-tensors 1.3 | Move tensors to devices | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 86 | pytorch-first-tensors 1.4 | Hand tensors to NumPy and back | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |

### Course 4: Maths: Bits and Matrices (`maths-bits-and-matrices`)

#### Chapter 1: Binary, Vectors and Matrices

Chapter goal: By the end you can write whole numbers in binary, convert them back and show from their binary digits that the simulated GPU's reported counts of 64 and 256 are powers of two, store numbers as a vector or a matrix and as a GPU tensor, read its length or its shape, rows and columns and where each entry sits in GPU memory, and predict its bytes against the GPU memory counter, flattened view included, compute the dot product of two vectors by hand and on the simulated GPU, use it to pick the stored vector that scores highest against a query and show from the launch records that each GPU dot product is a multiply and an adding-up launch, and multiply a matrix by a vector with one dot product per row and on the GPU, predicting and reading from the launch records that @ is one launch whatever the number of rows while row by row is two launches per row.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 87 | maths-bits-and-matrices 1.1 | Count in binary | 10. Maths for Training | simulator-gpu | 1 |
| 88 | maths-bits-and-matrices 1.2 | Store a vector | 10. Maths for Training | simulator-gpu | 1 |
| 89 | maths-bits-and-matrices 1.3 | Store a matrix | 10. Maths for Training | simulator-gpu | 1 |
| 90 | maths-bits-and-matrices 1.4 | Score two vectors | 10. Maths for Training | simulator-gpu | 2 |
| 91 | maths-bits-and-matrices 1.5 | Multiply matrix and vector | 10. Maths for Training | simulator-gpu | 1 |

#### Chapter 2: Fractions in Bits and Matrix Times Matrix

Chapter goal: By the end you can show how a number with a fractional part is stored in bits as a sign, an exponent and digits, that the simulated GPU stores the same 32 bits and that adding 1 to those bits viewed as a whole number runs a whole-number add, find a decimal that is stored slightly wrong and show that 32-bit GPU tensors store it with a larger error than Python's floats, so the GPU's float32 add makes 0.1 + 0.2 equal 0.3, and multiply two matrices after predicting the shape and bytes of the result, checking the shape on the GPU and the bytes against the memory counter after a warm-up product, and show from the launch records that @ is one matrix-library launch at any size while entry by entry takes an adding-up launch per entry.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 92 | maths-bits-and-matrices 2.1 | Store a decimal number | 10. Maths for Training | simulator-gpu | 2 |
| 93 | maths-bits-and-matrices 2.2 | Multiply two matrices | 10. Maths for Training | simulator-gpu | 2 |

#### Chapter 3: A Vector's Size

Chapter goal: By the end you can compute a vector's norm by hand and on the simulated GPU, predict that multiplying every entry by a number multiplies the norm by the size of that number, predict from a vector's size the work-items, workgroups and waves of the GPU's squaring launch and check them against its launch record, and show for a million entries that doubling changes the norm but not the launches, whose adding-up launch keeps 64 workgroups of 8 waves and could occupy at most 64 of the 256 compute units.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 94 | maths-bits-and-matrices 3.1 | Measure a vector's size | 10. Maths for Training | simulator-gpu | 1 |
| 95 | maths-bits-and-matrices 3.2 | Read a launch's work-items, waves and workgroups | 10. Maths for Training | simulator-gpu | 1 |

### Course 5: PyTorch: Shapes (`pytorch-shapes`)

#### Chapter 1: Shapes, Dtypes and Sums Along Dimensions

Chapter goal: By the end you can read a GPU tensor's shape, dtype and device, predict the shape and dtype of a new tensor and check the prediction against one made on the simulated GPU and against the type in the name of its addition kernel, sum and average a GPU tensor along one dimension, and work out from a sum's launch record how many numbers each of its work-items adds up.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 96 | pytorch-shapes 1.1 | Read shapes and dtypes | 9. PyTorch & Lab Foundations | simulator-gpu | 2 |
| 97 | pytorch-shapes 1.2 | Reduce along dimensions | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |

#### Chapter 2: Indexing and Slicing Tensors

Chapter goal: By the end you can select single values, rows, columns and ranges from a tensor on the simulated GPU, counting from the end where needed, and show with the GPU memory counter that a row or a range is a view taking no new memory while a copied row range or column takes the bytes you predict.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 98 | pytorch-shapes 2.1 | Index and slice | 9. PyTorch & Lab Foundations | simulator-gpu | 2 |

#### Chapter 3: Broadcasting and Tensor Bytes

Chapter goal: By the end you can add GPU tensors of different shapes, predict how many elements a broadcast result has and read from its launch records that its work follows the result's size and from the peak memory counter that it holds the result, predict the shape of a broadcast result or the dimension at which two shapes clash and the GPU memory the result takes, checking each on the GPU, and compute how many bytes a tensor uses from its shape and dtype and compare that with the GPU memory it really takes.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 99 | pytorch-shapes 3.1 | Broadcast operations | 9. PyTorch & Lab Foundations | simulator-gpu | 2 |
| 100 | pytorch-shapes 3.2 | Count tensor bytes | 6. Training Memory & Precision | simulator-gpu | 1 |

### Course 6: LLM Basics (`llm-basics`)

#### Chapter 1: Tokens, Model Files and the Generation Loop

Chapter goal: By the end you can make a prompt grow one piece at a time with a stand-in and with a tiny model whose weights sit on the simulated GPU, split text into tokens and turn tokens into IDs and back, put token IDs on the GPU as a tensor or a padded batch and predict the GPU memory they take in 512-byte blocks, read a model's layer count, hidden size and vocabulary size from its config and check them against its token embedding on the GPU, list the weight tensors in its file and check the GPU memory they take, read the scores the model on the GPU gives every possible next token, match them with the CPU's and count the kernel launches of a forward pass, pick the top-scoring token from a list and on the GPU, and generate a reply in a loop on the GPU while predicting the forward passes and the tokens they process.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 101 | llm-basics 1.1 | Meet an LLM | 8. Language Model Basics | simulator-gpu | 1 |
| 102 | llm-basics 1.2 | Split text into tokens | 8. Language Model Basics | simulator-gpu | 2 |
| 103 | llm-basics 1.3 | Encode and decode IDs | 8. Language Model Basics | simulator-gpu | 2 |
| 104 | llm-basics 1.4 | Read a model config | 8. Language Model Basics | simulator-gpu | 1 |
| 105 | llm-basics 1.5 | List weight tensors | 8. Language Model Basics | simulator-gpu | 2 |
| 106 | llm-basics 1.6 | Read next-token logits | 8. Language Model Basics | simulator-gpu | 2 |
| 107 | llm-basics 1.7 | Pick the top token | 8. Language Model Basics | simulator-gpu | 2 |
| 108 | llm-basics 1.8 | Loop for n tokens | 8. Language Model Basics | simulator-gpu | 2 |

#### Chapter 2: Chat Templates, Weight Memory and Stop Conditions

Chapter goal: By the end you can turn a list of chat messages into one prompt string with a chat template, put its IDs on the simulated GPU and count a special token there, compute the bytes and gigabytes a model's weights need, check the total against the model file, see small tensors take whole blocks of GPU memory and check a 16-bit prediction on a bfloat16 copy on the GPU, load the tokenizer stored with a model and look up the token embedding rows of a prompt's IDs on the GPU, and end generation on an end-of-sequence token, a stop string or a token limit with every token picked on the GPU, reporting which condition ended it and counting the picks in the launch records.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 109 | llm-basics 2.1 | Apply a chat template | 8. Language Model Basics | simulator-gpu | 2 |
| 110 | llm-basics 2.2 | Estimate weight memory | 8. Language Model Basics | simulator-gpu | 2 |
| 111 | llm-basics 2.3 | Load a tokenizer | 8. Language Model Basics | simulator-gpu | 1 |
| 112 | llm-basics 2.4 | Set stop conditions | 8. Language Model Basics | simulator-gpu | 3 |

#### Chapter 4: How an LLM Runs and Trains

Chapter goal: By the end you can compute one token's attention over the tokens up to it and read a config's attention heads, count a chat's tokens against a model's context window and size and allocate its KV cache, split a request into its prefill and decode phases and read its time to first token and time per output token, batch several requests and count the passes batching saves, count a matrix product's FLOPs and bytes and say whether it is compute-bound or memory-bound on a roofline, split a matrix product across two devices and check it against one, and write one training step that makes the loss fall.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 140 | llm-basics 4.1 | Meet attention: queries, keys, values and heads | 8. Language Model Basics | simulator-gpu | 1 |
| 141 | llm-basics 4.2 | Fit a chat in the context window and size its KV cache | 8. Language Model Basics | simulator-gpu | 1 |
| 142 | llm-basics 4.3 | Split a request into prefill and decode | 8. Language Model Basics | simulator-gpu | 1 |
| 143 | llm-basics 4.4 | Batch several requests | 8. Language Model Basics | simulator-gpu | 1 |
| 144 | llm-basics 4.5 | Count work and bytes: compute-bound or memory-bound | 8. Language Model Basics | simulator-gpu | 1 |
| 145 | llm-basics 4.6 | Split work across devices | 8. Language Model Basics | simulator-multi | 1 |
| 146 | llm-basics 4.7 | Write one training step | 8. Language Model Basics | simulator-gpu | 1 |

### Course 7: Maths: Change and Chance (`maths-change-and-chance`)

#### Chapter 1: Slopes, Growth and Probability Lists

Chapter goal: By the end you can measure a straight line's slope as rise divided by run and compute a million slopes at once on the simulated GPU, counting from the launch records that one line of arithmetic became three launches; compute values that grow by the same factor each step and use exp, on the CPU and as float32 GPU tensors, predicting the GPU memory a series holds and seeing where float32 rounding stops (1 + 1/n) to the power n approaching e; check that a list of probabilities is valid, also for up to a million entries on the GPU, reading from each sum's launch record how a reduction gives a few workgroups whose work-items each add up many entries; and draw random outcomes that appear about as often as their probabilities say, measuring how the gap shrinks as the number of draws grows, drawing a million outcomes on the GPU that equal the CPU draws one for one, predicting the bytes of the comparison table the draws rest on and reading how the comparison's workgroups grow with the draws and how many of the 256 compute units it could occupy.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 113 | maths-change-and-chance 1.1 | Measure a slope | 10. Maths for Training | simulator-gpu | 1 |
| 114 | maths-change-and-chance 1.2 | Grow by repeated multiplying | 10. Maths for Training | simulator-gpu | 2 |
| 115 | maths-change-and-chance 1.3 | Read a probability list | 10. Maths for Training | simulator-gpu | 1 |
| 116 | maths-change-and-chance 1.4 | Sample from a list | 10. Maths for Training | simulator-gpu | 2 |

#### Chapter 2: The Natural Logarithm

Chapter goal: By the end you can take the natural logarithm of numbers above one, of one itself and of numbers between zero and one, say which give negative results, and undo each with exp, then take the logarithms of a million numbers on the simulated GPU, say what it gives for zero and negative numbers, and compare from the launch records of your run how many instructions each wave ran for a logarithm and for an add.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 117 | maths-change-and-chance 2.1 | Meet the logarithm | 10. Maths for Training | simulator-gpu | 1 |

#### Chapter 3: Slopes of Curves

Chapter goal: By the end you can estimate a curve's slope at a point from two nearby points that move closer, and at a million points at once in float32 on the simulated GPU, finding the step size below which rounding makes the estimate worse and showing from the launch records that the step size changes the accuracy, not the launches; and report one slope per input for a function of two inputs, also at a million points on the GPU, predicting and checking the memory the nudged copies of the inputs take; and find the slope of a function made of two steps with the chain rule, checked against nudged estimates at a million points on the GPU.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 118 | maths-change-and-chance 3.1 | Measure a curve's slope | 10. Maths for Training | simulator-gpu | 1 |
| 119 | maths-change-and-chance 3.2 | Take one slope per input | 10. Maths for Training | simulator-gpu | 1 |
| 120 | maths-change-and-chance 3.3 | Chain slopes through two steps | 10. Maths for Training | simulator-gpu | 1 |

#### Chapter 4: Log Rules

Chapter goal: By the end you can show that the logarithm of a product equals the sum of the logarithms, also where the product itself can no longer be stored, for 4,096 rows on the GPU, finding after how many factors a float32 product reaches zero and reading that the product is one product reduction while the sum of logarithms is a logarithm launch and a sum reduction.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 121 | maths-change-and-chance 4.1 | Turn products into sums | 10. Maths for Training | simulator-gpu | 1 |

### Course 8: PyTorch: Computing With Tensors (`pytorch-computing-with-tensors`)

#### Chapter 1: Matrix Products and Softmax

Chapter goal: By the end you can multiply two matrices on the simulated GPU, predict the shape of the result, transpose a matrix to make a product fit, read from a launch record that a product is one matrix kernel, how many workgroups it became and at most how many of the GPU's 256 compute units they could occupy, predict from the matrix kernel's tile size how many workgroups a product needs, and turn a row or a batch of rows into probabilities that sum to one on the GPU, counting the kernels a hand-written softmax launches against PyTorch's own, seeing that PyTorch picks another softmax kernel for long rows and predicting the waves its short-row kernel runs.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 122 | pytorch-computing-with-tensors 1.1 | Multiply matrices | 9. PyTorch & Lab Foundations | simulator-gpu | 2 |
| 123 | pytorch-computing-with-tensors 1.2 | Compute softmax | 9. PyTorch & Lab Foundations | simulator-gpu | 2 |

#### Chapter 2: Activation Functions

Chapter goal: By the end you can apply an activation function to every element of a GPU tensor, count from the launch records the kernels a hand-written SiLU launches against PyTorch's one, and predict the workgroups an elementwise kernel needs for n numbers.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 124 | pytorch-computing-with-tensors 2.1 | Apply activations | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |

#### Chapter 3: Batched Products and Gradients

Chapter goal: By the end you can multiply a batch of matrices on the GPU in one call and predict and count that it is one matrix kernel launch, have PyTorch record the operations applied to a GPU tensor and show that recording adds no GPU kernel, compute a gradient on the GPU and show that backward launches kernels of its own, show that a second backward call adds to the gradient and that clearing it gives back the GPU memory you predict, run a computation without recording to show that no gradient can then be asked for and that the GPU then keeps none of the bytes you predict backward would need, and work out by hand the two gradients of a matrix product, dX = dY·Wᵀ and dW = Xᵀ·dY, matching autograd on the GPU and counting the two matrix products backward runs.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 125 | pytorch-computing-with-tensors 3.1 | Batch matrix products | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 126 | pytorch-computing-with-tensors 3.2 | Record operations | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 127 | pytorch-computing-with-tensors 3.3 | Call backward | 9. PyTorch & Lab Foundations | simulator-gpu | 2 |
| 128 | pytorch-computing-with-tensors 3.4 | Stop gradient tracking | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 129 | pytorch-computing-with-tensors 3.5 | Work out a matrix product's gradients | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |

#### Chapter 4: Modules, Linear Layers and Saved Parameters

Chapter goal: By the end you can write a module with one parameter, move it to the GPU and check that its parameter, output and gradient live there and that the parameter took one 512-byte block, predict the output shape of a Linear layer on the GPU and see that its work is one matrix kernel of one workgroup per output tile, list and count a module's parameters and predict the GPU memory its parameters and buffers take, and save a GPU module's parameters to a file that remembers the device, as the memory counter shows on loading, and load them into a fresh GPU copy.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 130 | pytorch-computing-with-tensors 4.1 | Define a module | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 131 | pytorch-computing-with-tensors 4.2 | Use Linear layers | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 132 | pytorch-computing-with-tensors 4.3 | List parameters | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 133 | pytorch-computing-with-tensors 4.4 | Save state dicts | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |

#### Chapter 5: Loss, Optimizer and Training Loop

Chapter goal: By the end you can compute a loss on the GPU and predict and count the kernels a mean squared error becomes, compute the log-probability of one class and read from the softmax kernel's name that it computed log-probabilities, compute the cross-entropy of a batch and see it run as a log-softmax kernel then a picking kernel, update a GPU module's parameters with an optimizer, see the loss fall, check that gradients and weights stay on the GPU and match the CPU and see the update as GPU work of its own, show what a learning rate of zero or one far too large does on both devices, write a GPU training loop that stops early and whose memory stays level from the second step, repair one that never clears its gradients by watching their size grow, and run one fine-tuning step on the GPU from a checkpoint loaded straight onto it, compare the parameters before and after and count its forward, backward and update launches apart.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 134 | pytorch-computing-with-tensors 5.1 | Compute a loss | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 135 | pytorch-computing-with-tensors 5.2 | Compute log-probabilities | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 136 | pytorch-computing-with-tensors 5.3 | Use cross-entropy | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 137 | pytorch-computing-with-tensors 5.4 | Step an optimizer | 9. PyTorch & Lab Foundations | simulator-gpu | 2 |
| 138 | pytorch-computing-with-tensors 5.5 | Write a training loop | 9. PyTorch & Lab Foundations | simulator-gpu | 2 |
| 139 | pytorch-computing-with-tensors 5.6 | Fine-tune one step | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 1 |

### Course 9: Your First Fine-Tune (`first-fine-tune`)

#### Chapter 1: Training Data

Chapter goal: By the end you can turn prompt and response pairs into training data: write them one JSON object per line, check one through the chat template, find where a serving template that differs from the training one changes the token IDs, and place a padded batch of their token IDs on the simulated GPU, predicting the GPU memory it takes, drop empty, broken and repeated examples, split off held-out examples the model never trains on, tokenize with a loss mask that covers only the response tokens, reading from the memory counter that a bool mask takes a quarter of a float one and from the launch records that masking skips no GPU work, and batch by length so the GPU stores less padding, with a padded batch giving the same loss as its examples alone in one forward pass of launches instead of one per example.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 147 | first-fine-tune 1.1 | Format chat examples | 4. Training Data Preparation | simulator-gpu | 1 |
| 148 | first-fine-tune 1.2 | Clean and deduplicate | 4. Training Data Preparation | pod-only | 1 |
| 149 | first-fine-tune 1.3 | Split train and held-out | 4. Training Data Preparation | pod-only | 1 |
| 150 | first-fine-tune 1.4 | Tokenize and mask the loss | 4. Training Data Preparation | simulator-gpu | 2 |
| 151 | first-fine-tune 1.5 | Batch by length | 4. Training Data Preparation | simulator-gpu | 1 |
| 152 | first-fine-tune 1.6 | Check a padded batch's loss | 4. Training Data Preparation | simulator-gpu | 1 |

#### Chapter 2: Fine-Tune and Check on Held-Out Data

Chapter goal: By the end you can load a small pretrained model onto the simulated GPU and generate a reply, reading from the launch records that each new token is one more forward pass of 9 matrix-product launches, measure its average held-out loss before any training with forward launches only, and write the fine-tuning step yourself and fine-tune it for one epoch with it, reading from the memory counter that only the first step grows GPU memory, save a checkpoint and show the held-out loss is now below the starting loss.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 153 | first-fine-tune 2.1 | Load a pretrained model | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 1 |
| 154 | first-fine-tune 2.2 | Measure the starting loss | 5. Held-Out Evaluation & Regression Checks | simulator-gpu | 1 |
| 155 | first-fine-tune 2.3 | Fine-tune for one epoch | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 1 |

### Course 10: Maths: Averages and Plots (`maths-averages-and-plots`)

#### Chapter 1: Sequence Probability, Averages, Spread and Plots

Chapter goal: By the end you can find the probability of a sequence of steps by multiplying step probabilities, also for a million sequences on the simulated GPU, predicting the bytes the step table and the scores take, and say which of two sentences a table of next-word probabilities makes more likely, scoring 65,536 sentences on the GPU in two kernels, a look-up and a product; compute an expected value and check it against the average of many samples, averaging a million samples on the GPU in one mean reduction; compute the variance and standard deviation of several runs, also for a million groups on the GPU, comparing the launches of the step-by-step way with PyTorch's one-launch variance; and draw one or two curves as a labelled line plot saved to a file, plotting the workgroups of your GPU adds against their size and reporting where two curves, among them a float32 GPU running total made by a scan kernel and the exact one, first differ by more than a set amount; and put a 95% confidence interval around the mean of a few runs with the sample standard deviation, the standard error and a t value, and count on a million simulated experiments on the GPU how often it holds the true mean.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 156 | maths-averages-and-plots 1.1 | Multiply step probabilities | 10. Maths for Training | simulator-gpu | 2 |
| 157 | maths-averages-and-plots 1.2 | Average over many trials | 10. Maths for Training | simulator-gpu | 1 |
| 158 | maths-averages-and-plots 1.3 | Measure run-to-run spread | 10. Maths for Training | simulator-gpu | 1 |
| 159 | maths-averages-and-plots 1.4 | Plot a curve | 10. Maths for Training | simulator-gpu | 1 |
| 160 | maths-averages-and-plots 1.5 | Compare two curves | 10. Maths for Training | simulator-gpu | 1 |
| 161 | maths-averages-and-plots 1.6 | Put an interval around a mean | 10. Maths for Training | simulator-gpu | 1 |

### Course 11: LLM Inference Mechanics (`llm-inference-mechanics`)

#### Chapter 1: Temperature and Sampling

Chapter goal: By the end you can divide logits by a temperature and apply softmax on the simulated GPU to flatten or sharpen the probabilities, show from the launch records of your softmax that the temperature changes the numbers and not the GPU work, and build a sampled reply token by token from probabilities computed on the GPU and drawn on the CPU from a seeded generator, one CPU wait per token, that repeats with the same seed and changes with another.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 162 | llm-inference-mechanics 1.1 | Sharpen with temperature | 8. Language Model Basics | simulator-gpu | 1 |
| 163 | llm-inference-mechanics 1.2 | Sample a token | 8. Language Model Basics | simulator-gpu | 1 |

#### Chapter 2: Top-k Filtering

Chapter goal: By the end you can keep only the k most likely tokens of a probability row on the simulated GPU before sampling one, predict and measure that the filtered row takes the full row's GPU memory, and show with seeded draws and launch records what k = 1 and k equal to the vocabulary size change and what they do not.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 164 | llm-inference-mechanics 2.1 | Filter with top-k | 8. Language Model Basics | simulator-gpu | 2 |

#### Chapter 4: Logprobs and Perplexity

Chapter goal: By the end you can report the log probability of each generated token with log-softmax on the simulated GPU, see that the log-softmax over a reply's rows is one launch, and compute a short text's perplexity from the logprobs of one forward pass on the GPU, which launches the model's matrix products once, bringing two texts' perplexities back with one wait.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 165 | llm-inference-mechanics 4.1 | Read token logprobs | 8. Language Model Basics | simulator-gpu | 1 |
| 166 | llm-inference-mechanics 4.2 | Compute perplexity | 5. Held-Out Evaluation & Regression Checks | simulator-gpu | 2 |

#### Chapter 5: Embeddings and Attention

Chapter goal: By the end you can read token IDs' rows from a model file's embedding table on the simulated GPU and check with the GPU memory counter the bytes the table and a prompt's embeddings take, show that one forward pass on the GPU returns logits for every prompt position and holds the whole grid in GPU memory, and compute attention on GPU tensors: score earlier tokens with dot products of query and key vectors, predicting the compute units the scores product could occupy and checking them in its launch record, turn the scores into weights with a softmax that is one workgroup however long the row, average the value vectors, predict and measure how the memory of the attention weights grows with the context, and rotate queries and keys by their positions so that a score depends only on how far apart two tokens are, counting the launches the rotation adds.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 167 | llm-inference-mechanics 5.1 | Look up token embeddings | 8. Language Model Basics | simulator-gpu | 2 |
| 168 | llm-inference-mechanics 5.2 | Read logits per position | 8. Language Model Basics | simulator-gpu | 1 |
| 169 | llm-inference-mechanics 5.3 | Compute attention scores | 8. Language Model Basics | simulator-gpu | 2 |
| 170 | llm-inference-mechanics 5.4 | Mix values by attention | 8. Language Model Basics | simulator-gpu | 3 |
| 171 | llm-inference-mechanics 5.5 | Rotate queries and keys (RoPE) | 8. Language Model Basics | simulator-gpu | 2 |

#### Chapter 6: Inside a Layer and the KV Cache

Chapter goal: By the end you can compute the parts of one layer on the simulated GPU, which are attention with a causal mask and several heads, a SwiGLU feed-forward block, and a router that sends each token to two of eight such blocks with outputs weighted by the gate scores beside a shared block, and count from launch records what masking, batching the heads, routing and batching the tokens change in the work the GPU launches and how many workgroups each feed-forward step became; keep keys and values in a KV cache of GPU tensors set aside in advance so that each new step computes one token, checking its memory with the GPU memory counter and the saved work in the launch records; store the cache in fixed-size blocks of one GPU pool tracked by a block table, measuring the memory the unused slots waste; follow one token through a whole layer, norms and residual adds included, against the model's own layer; and run a whole mixture-of-experts layer with its router scores, expert load, capacity and load-balancing loss, and the expert kernels an engine launches for it.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 172 | llm-inference-mechanics 6.1 | Mask future tokens | 8. Language Model Basics | simulator-gpu | 2 |
| 173 | llm-inference-mechanics 6.2 | Split attention into heads | 8. Language Model Basics | simulator-gpu | 2 |
| 174 | llm-inference-mechanics 6.3 | Open a feed-forward block | 8. Language Model Basics | simulator-gpu | 1 |
| 175 | llm-inference-mechanics 6.4 | Route tokens to experts | 8. Language Model Basics | simulator-gpu | 2 |
| 176 | llm-inference-mechanics 6.5 | Cache keys and values | 8. Language Model Basics | simulator-gpu | 2 |
| 177 | llm-inference-mechanics 6.6 | Store the cache in blocks | 8. Language Model Basics | simulator-gpu | 2 |
| 178 | llm-inference-mechanics 6.7 | Follow one token through a layer | 8. Language Model Basics | simulator-gpu | 2 |
| 179 | llm-inference-mechanics 6.8 | Run a whole MoE layer | 8. Language Model Basics | simulator-gpu | 2 |

### Course 12: From Framework to GPU (`from-framework-to-gpu`)

#### Chapter 1: Families, the Main Chain and What a Framework Loads

Chapter goal: By the end you can say in plain words what ROCm, HIP and ROCr are, find how ROCm is installed on the lab image and which ROCm packages PyTorch requires, follow the main chain of libraries from PyTorch's GPU library through hipBLASLt, HIP and ROCr to the driver interface, show that importing PyTorch loads every math library while kernel files arrive only when a matrix product of each dtype first runs on the simulated GPU, and sort ROCm's components into eight families and find each one's file or show that it is absent.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 180 | from-framework-to-gpu 1.1 | Find how ROCm is installed | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 181 | from-framework-to-gpu 1.2 | Follow the main chain to the GPU | 9. PyTorch & Lab Foundations | pod-only | 1 |
| 182 | from-framework-to-gpu 1.3 | See what a running framework loads | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 183 | from-framework-to-gpu 1.4 | Map the ROCm families | 9. PyTorch & Lab Foundations | pod-only | 1 |

### Course 13: PyTorch: Dtypes and Devices (`pytorch-dtypes-and-devices`)

#### Chapter 1: Reshaping, Dtype Choice and Device Results

Chapter goal: By the end you can change a GPU tensor's shape without changing its values and show it takes no new GPU memory, predict whether a reshape is possible and when it must copy, checking both on the GPU, compare the bytes of float32, bfloat16 and an 8-bit float for one tensor with the GPU memory the copies take, measure their rounding error on the GPU against the CPU, check that one operation gives matching results on CPU and GPU within a tolerance and that the GPU ran its own kernel for it, and find the tolerance a bfloat16 result needs.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 184 | pytorch-dtypes-and-devices 1.1 | Reshape tensors | 9. PyTorch & Lab Foundations | simulator-gpu | 2 |
| 185 | pytorch-dtypes-and-devices 1.2 | Choose a dtype | 6. Training Memory & Precision | simulator-gpu | 2 |
| 186 | pytorch-dtypes-and-devices 1.3 | Compare CPU and GPU results | 6. Training Memory & Precision | simulator-gpu | 2 |

#### Chapter 3: Hidden Syncs and GPU Memory Counters

Chapter goal: By the end you can mark the lines of a program that force PyTorch to wait for the GPU, confirm each with a wait counter that records the line of every read-back to the CPU and write a version that keeps such counts on the GPU, read how much GPU memory PyTorch has allocated, how much it holds in reserve and how much one new tensor adds, and copy tensors to the GPU from pageable and pinned memory, telling the two apart and showing that the copy engines, not kernels, move them.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 187 | pytorch-dtypes-and-devices 3.1 | Spot hidden syncs | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 188 | pytorch-dtypes-and-devices 3.2 | Read allocator counters | 6. Training Memory & Precision | simulator-gpu | 1 |
| 189 | pytorch-dtypes-and-devices 3.3 | Copy to the GPU from pinned memory | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |
| 190 | pytorch-dtypes-and-devices 3.4 | Find the copy engines | 9. PyTorch & Lab Foundations | simulator-gpu | 1 |

### Course 14: Model Sizing (`model-sizing`)

#### Chapter 1: Size a Model from Its Config

Chapter goal: By the end you can count a model's parameters component by component from its config, total and active for a mixture of experts, and check the count against its file header and the parameters placed on the simulated GPU; and turn parameters into bytes, GB and GiB at each number format, check a 16-bit load with the GPU memory counter, and work out how many GPUs a model's weights need by bytes.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 191 | model-sizing 1.1 | Count a dense model's parameters | 8. Language Model Basics | simulator-gpu | 1 |
| 192 | model-sizing 1.2 | Count an MoE model's total and active parameters | 8. Language Model Basics | simulator-gpu | 1 |
| 193 | model-sizing 1.3 | Turn parameters into memory and GPUs | 6. Training Memory & Precision | simulator-gpu | 2 |

#### Chapter 2: Size the Cache and Quantized Weights

Chapter goal: By the end you can compute the KV cache bytes per token for full and grouped-query attention, the tokens that fit beside the weights, the bytes of a pass's logits and the matrix work per token, checking a KV cache, a logits grid and the output head's matrix product on the GPU, and say why tensor parallelism makes the GPU count a power of two and the context a per-GPU budget; and predict a model's memory before and after quantization from its bits per weight, scales and 512-byte blocks included, checked on the GPU memory counter.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 194 | model-sizing 2.1 | Size the KV cache, logits and work per token | 6. Training Memory & Precision | simulator-gpu | 2 |
| 195 | model-sizing 2.2 | Predict memory before and after quantization | 6. Training Memory & Precision | simulator-gpu | 2 |

### Course 15: Fine-Tuning in Practice (`fine-tuning-in-practice`)

#### Chapter 1: Training Control and LoRA Adapters

Chapter goal: By the end you can raise and then lower the learning rate with a schedule, see the first step on the simulated GPU move each weight by the rate set while the GPU runs the same launches at every rate, and count one CPU wait per recorded loss, stop training when held-out loss rises above the evaluation before and keep the best weights as one second copy in GPU memory, list a language model's layers by kind and predict the GPU memory of its parameters and buffers, freeze the base model so only trainable parameters hold gradient memory, add a low-rank adapter beside a Linear layer and read its two extra matrix-product launches, attach it on the GPU and train only it with optimizer state for the adapter alone, predict each rank and target set's adapter bytes against the memory counter and see that a higher rank adds no launches, and save an adapter as a file that loads without a GPU and loads back in place, or merge it into the base weights so the forward pass runs 9 matrix-product launches instead of 13, and attach rank-4 adapters to a larger model with the PEFT library, matching its count of trainable values to your own and showing that training moves the adapter and not the base weights.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 196 | fine-tuning-in-practice 1.1 | Schedule the learning rate | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 2 |
| 197 | fine-tuning-in-practice 1.2 | Watch for overfitting | 1. Supervised Fine-Tuning & LoRA | simulator-multi | 2 |
| 198 | fine-tuning-in-practice 1.3 | Name the layers of a language model | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 1 |
| 199 | fine-tuning-in-practice 1.4 | Freeze the base model | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 1 |
| 200 | fine-tuning-in-practice 1.5 | Add a low-rank adapter | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 2 |
| 201 | fine-tuning-in-practice 1.6 | Train only the adapter | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 1 |
| 202 | fine-tuning-in-practice 1.7 | Choose rank and targets | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 2 |
| 203 | fine-tuning-in-practice 1.8 | Merge and save adapters | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 2 |
| 204 | fine-tuning-in-practice 1.9 | Attach adapters with PEFT | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 1 |

#### Chapter 2: Held-Out Evaluation

Chapter goal: By the end you can measure a fine-tuned model against its base on held-out perplexity, with both models resident on the simulated GPU and the memory counter showing the second takes exactly the first one's bytes, and on task accuracy scored by exact match as text, reading from the launch records that each token of a batched reply is one more forward pass, report both in one table, check a second test set of general prompts for regressions while seeing that a batch of 8 prompts launches the same matrix products as one, call a change an improvement only when the 95% confidence interval of its per-seed differences, the paired t-test, leaves out zero, across three seeds whose training steps launch identical kernels, and check a held-out set for examples that leaked from the training data, exactly or as near-copies, reporting the score with and without them.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 205 | fine-tuning-in-practice 2.1 | Compute held-out perplexity | 5. Held-Out Evaluation & Regression Checks | simulator-gpu | 1 |
| 206 | fine-tuning-in-practice 2.2 | Score task accuracy | 5. Held-Out Evaluation & Regression Checks | simulator-gpu | 2 |
| 207 | fine-tuning-in-practice 2.3 | Compare with the base | 5. Held-Out Evaluation & Regression Checks | pod-only | 1 |
| 208 | fine-tuning-in-practice 2.4 | Check for regressions | 5. Held-Out Evaluation & Regression Checks | simulator-gpu | 1 |
| 209 | fine-tuning-in-practice 2.5 | Repeat across seeds | 5. Held-Out Evaluation & Regression Checks | simulator-gpu | 2 |
| 210 | fine-tuning-in-practice 2.6 | Check a held-out set for contamination | 5. Held-Out Evaluation & Regression Checks | pod-only | 1 |

#### Chapter 3: Memory, Precision, Saving and Quantizing

Chapter goal: By the end you can estimate a fine-tuning step's memory, check its optimizer-state part against the GPU memory counter across the first AdamW step, show from the counter that the outputs kept for backward double with the batch while the estimate does not, read how far one step's peak sits above the estimate and set the estimate against the 288 GiB the GPU reports; train in bfloat16 with autocast on the simulated GPU and see the kept Linear outputs take about half their bytes; work out the forward, data-gradient and weight-gradient products of every Linear layer and read from the runtime log the three matrix-library kernels a layer's training step launches; predict the bytes of float32 and BF16 optimizer moments against the counter and show that BF16 weights without a float32 master copy drop small updates; reach a large batch by accumulating gradients and read that it launches the matrix products once per small batch; pack sequences of different lengths into one row without one reading another, with each sequence's logits, the same per-token loss and a lower peak than padding; show what LoRA shrinks (the trainable values, the file to save, the gradient and optimizer-state bytes and the counter's growth) and what recomputing activations shrinks and the matrix products it launches again; move optimizer state and saved activations to CPU memory and read what the GPU then holds; fuse the output layer with the loss so the full logits are never stored and read the lower peak; compile a training step into generated kernels with the same loss; record a memory snapshot of a training step and see expandable segments remove the split, unused memory of a fragmented allocator; save the tuned model as a folder a new program can load and generate from with or without a GPU, loading back exactly its bytes; quantize its weights to 8 bits per tensor and per row, report the error and the size against float32 and BF16, quantize a model's Linear layers with torchao, rotate a weight before 4-bit rounding and quantize while loading one layer at a time; restore a model from its quantized weights and see a float32 copy take all its bytes while an int8 model keeps about a quarter of the weight bytes, and report the accuracy drops; train with fake quantization and convert the result; and train an adapter over a frozen 8-bit base.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 211 | fine-tuning-in-practice 3.1 | Estimate fine-tuning memory | 6. Training Memory & Precision | simulator-gpu | 3 |
| 212 | fine-tuning-in-practice 3.2 | Run under autocast | 6. Training Memory & Precision | simulator-gpu | 1 |
| 213 | fine-tuning-in-practice 3.3 | Train in BF16 | 6. Training Memory & Precision | simulator-gpu | 1 |
| 214 | fine-tuning-in-practice 3.4 | Name the matrix products of a training step | 6. Training Memory & Precision | simulator-gpu | 1 |
| 215 | fine-tuning-in-practice 3.5 | Keep a float32 master copy | 6. Training Memory & Precision | simulator-gpu | 2 |
| 216 | fine-tuning-in-practice 3.6 | Accumulate gradients | 6. Training Memory & Precision | simulator-gpu | 1 |
| 217 | fine-tuning-in-practice 3.7 | Pack sequences without mixing them | 4. Training Data Preparation | simulator-gpu | 1 |
| 218 | fine-tuning-in-practice 3.8 | Compare LoRA memory | 6. Training Memory & Precision | simulator-gpu | 1 |
| 219 | fine-tuning-in-practice 3.9 | Recompute activations to save memory | 6. Training Memory & Precision | simulator-gpu | 1 |
| 220 | fine-tuning-in-practice 3.10 | Keep optimizer state on the CPU | 6. Training Memory & Precision | simulator-gpu | 2 |
| 221 | fine-tuning-in-practice 3.11 | Fuse the output layer and the loss | 6. Training Memory & Precision | simulator-gpu | 1 |
| 222 | fine-tuning-in-practice 3.12 | Compile a training step | 6. Training Memory & Precision | simulator-gpu | 1 |
| 223 | fine-tuning-in-practice 3.13 | Take a memory snapshot | 6. Training Memory & Precision | simulator-gpu | 2 |
| 224 | fine-tuning-in-practice 3.14 | Save a loadable folder | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 1 |
| 225 | fine-tuning-in-practice 3.15 | Quantize weights to int8 and plan formats | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 2 |
| 226 | fine-tuning-in-practice 3.16 | Rotate before 4-bit rounding | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 1 |
| 227 | fine-tuning-in-practice 3.17 | Check accuracy after quantizing | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 1 |
| 228 | fine-tuning-in-practice 3.18 | Train with fake quantization | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 2 |
| 229 | fine-tuning-in-practice 3.19 | Train an adapter on an 8-bit base | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 1 |
| 230 | fine-tuning-in-practice 3.20 | Quantize while loading | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 1 |

#### Chapter 4: Run Tracking and Diagnosis

Chapter goal: By the end you can log each run to its own folder and compare logged runs on one chart, resume a stopped run so its loss curve matches a run that never stopped and see the optimizer's state return to GPU memory, test whether a run repeats exactly and read that both runs launched identical kernels, prove two runs bit-identical by hashing each step's loss and gradient norm, find the first module where a planted difference enters and see that a row-by-row hash catches two swapped tokens of a routing map that a whole-tensor sum misses, find from the gradient norm the step where a loss blows up on the simulated GPU though every step launched the same kernels, stop it with gradient clipping and its extra launches, find with the maths library's numerics scanner the first matrix product that produced a NaN, and report a training bug as a short script that fails the same way every time and still launches the failing step's kernels, with the software versions and the GPU it ran on.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 231 | fine-tuning-in-practice 4.1 | Log a run | 7. Run Tracking, Diagnosis & Handover | pod-only | 2 |
| 232 | fine-tuning-in-practice 4.2 | Resume a training run | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 1 |
| 233 | fine-tuning-in-practice 4.3 | Compare tracked runs | 7. Run Tracking, Diagnosis & Handover | pod-only | 1 |
| 234 | fine-tuning-in-practice 4.4 | Check run determinism | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 1 |
| 235 | fine-tuning-in-practice 4.5 | Prove two runs identical by hashing | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 2 |
| 236 | fine-tuning-in-practice 4.6 | Debug unstable training | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 3 |
| 237 | fine-tuning-in-practice 4.7 | Write a reproduction report | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 2 |

#### Chapter 5: Training on Two GPUs

Chapter goal: By the end you can split each batch between two ranks on the two simulated GPUs and average their gradients with one put per step so that they equal the full-batch gradient, shard the parameters and their optimizer state across the two ranks with an all-gather and a reduce-scatter built from puts and read from the GPU memory counter that each rank holds under half the one-GPU state, run a model split into two pipeline stages through a one-forward-one-backward schedule whose idle slots you count, its gradients equal to one GPU's, map the settings of a framework's post-training recipe onto the run this course has built, and name the standard collectives these puts carry out as MPI and torch.distributed call them.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 238 | fine-tuning-in-practice 5.1 | Average gradients across two GPUs | 6. Training Memory & Precision | simulator-multi | 1 |
| 239 | fine-tuning-in-practice 5.2 | Gather and scatter halves with puts | 6. Training Memory & Precision | simulator-multi | 1 |
| 240 | fine-tuning-in-practice 5.3 | Shard the optimizer state | 6. Training Memory & Precision | simulator-multi | 1 |
| 241 | fine-tuning-in-practice 5.4 | Schedule a pipeline | 6. Training Memory & Precision | simulator-multi | 1 |
| 242 | fine-tuning-in-practice 5.5 | Map a framework recipe onto your run | 7. Run Tracking, Diagnosis & Handover | pod-only | 1 |
| 243 | fine-tuning-in-practice 5.6 | Name the standard collectives | 6. Training Memory & Precision | pod-only | 1 |

### Course 16: Reinforcement Learning for LLMs (`reinforcement-learning-for-llms`)

#### Chapter 1: Agents and Rewards

Chapter goal: By the end you can pull all four arms of a bandit thousands of times in one batch on the simulated GPU, find the arm that pays out most often and show from the launch records that one sum counts all four arms' payouts in a single launch, describe a grid game as states and actions, wrap it as an environment with reset, step and close and play an episode through it, play 65,536 episodes at once through a batched environment whose states and rewards are GPU tensors and show that their rewards are summed with one GPU addition per step whatever the number of episodes, and save an episode as a trajectory file and hold a batch of trajectories as one GPU tensor whose bytes you predict from its shape and dtype and check against the GPU memory counter.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 244 | reinforcement-learning-for-llms 1.1 | Play a bandit | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 245 | reinforcement-learning-for-llms 1.2 | Define states and actions | 2. Policy-Gradient RL for LLMs | pod-only | 1 |
| 246 | reinforcement-learning-for-llms 1.3 | Build a reset-step interface | 3. Rewards, Environments & Rollouts | simulator-gpu | 2 |
| 247 | reinforcement-learning-for-llms 1.4 | Record a trajectory | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |

#### Chapter 2: Policies and Probabilities

Chapter goal: By the end you can write a policy that turns scores into probabilities on the simulated GPU, sample a batch of actions from it on the host with one CPU wait for the GPU and count a million sampled actions on the GPU, get a trajectory's logprob by adding up its actions' logprobs and show on the GPU that multiplying 200 float32 probabilities gives 0.0 while adding logprobs does not and that a batch's scores keep one number per trajectory in GPU memory, compute a policy's expected reward exactly and estimate it from samples made on the GPU that fill GPU memory only while the estimate is made, and compute the entropy of one policy and of 65,536 policies at once on the GPU, showing when it is large and when it is zero and reading from the peak memory counter the p x log p terms the batch held.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 248 | reinforcement-learning-for-llms 2.1 | Sample from a policy | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 249 | reinforcement-learning-for-llms 2.2 | Compute trajectory logprobs | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 250 | reinforcement-learning-for-llms 2.3 | Estimate expected reward | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 251 | reinforcement-learning-for-llms 2.4 | Measure policy entropy | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |

#### Chapter 3: Train a Policy With REINFORCE

Chapter goal: By the end you can store a policy as trainable logits on the simulated GPU and step 65,536 policies at once as rows of one tensor with the same launches at every step, write the REINFORCE loss on GPU tensors, check it and its gradient against the CPU and see its backward launches on the GPU, show that one optimizer step on it raises the expected reward with one CPU wait per reading, train a bandit policy on the GPU through a supplied training step and train five seeds' policies at once as the rows of one tensor, smooth and plot the five training curves as one GPU tensor, and subtract a baseline so the gradient varies less from batch to batch, getting the gradients of 50 batches in one backward pass on the GPU with about the launches of one, check an answer with a verifier that gives reward 1 for the known answer, and preview GRPO's group-relative advantages and the DPO loss of a preference pair.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 252 | reinforcement-learning-for-llms 3.1 | Make the policy trainable | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 253 | reinforcement-learning-for-llms 3.2 | Write the REINFORCE loss | 2. Policy-Gradient RL for LLMs | simulator-gpu | 2 |
| 254 | reinforcement-learning-for-llms 3.3 | Train a bandit policy | 2. Policy-Gradient RL for LLMs | simulator-gpu | 2 |
| 255 | reinforcement-learning-for-llms 3.4 | Subtract a baseline | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 256 | reinforcement-learning-for-llms 3.5 | Check an answer with a verifier | 3. Rewards, Environments & Rollouts | pod-only | 1 |
| 257 | reinforcement-learning-for-llms 3.6 | Preview GRPO and DPO | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |

#### Chapter 4: Reusing Rollouts

Chapter goal: By the end you can keep a batch of rollouts on the simulated GPU, read from the memory counter that it takes its bytes once and that reusing it for several optimizer steps adds none, and measure how the reward estimate drifts, compute importance ratios on the GPU for a million actions from logprob differences, a subtraction and an exp launch, rather than divided float32 probabilities, re-weight old samples on the GPU so their average matches the new policy with one extra multiply launch, write the surrogate loss, check its gradient against the REINFORCE loss and the CPU and compare their backward launches, clip a million ratios on the GPU in one clamp launch and count the clipped ones, and build the clipped surrogate loss, finding from a sweep computed in one backward pass on the GPU where its gradient becomes zero.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 258 | reinforcement-learning-for-llms 4.1 | Reuse old rollouts | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 259 | reinforcement-learning-for-llms 4.2 | Compute importance ratios | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 260 | reinforcement-learning-for-llms 4.3 | Re-weight old samples | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 261 | reinforcement-learning-for-llms 4.4 | Write the surrogate loss | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 262 | reinforcement-learning-for-llms 4.5 | Clip the importance ratio | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 263 | reinforcement-learning-for-llms 4.6 | Keep the smaller term | 2. Policy-Gradient RL for LLMs | simulator-gpu | 2 |

#### Chapter 5: LLM Rollouts and Group Advantages

Chapter goal: By the end you can treat a language model running on the simulated GPU as a policy whose actions are tokens, get the policies of 128 prompt rows from one batched pass and predict the bytes the GPU memory counter shows for them, sample a group of answers per prompt as one batch at a chosen temperature and reward the exact matches, seeing in the launch records that a group of 8 costs the matrix-product launches of a group of 1 and that temperature changes tokens, not launches, and predict how many prompt tokens a prefix cache serves when a whole group goes to one rollout worker, turn each group's rewards into advantages, for one group and for 16,384 and 262,144 groups at once on the GPU, predicting how the final launch's workgroups grow while the compute units it could occupy stop at 256, give zero-variance groups advantage zero and predict the one-byte-per-group mask the counter confirms, apply an answer's advantage to every token the model wrote and compare the bytes of the model's parameters and buffers with the counter's growth when it moves, and record each answer's token IDs, logprobs and reward, which adds no launch, then check saved records against the model at one forward pass per record, and replay saved token IDs through one forward pass at temperature 1 to get the policy's own logprobs, which sampled logprobs after temperature and top-k or top-p filters are not, with a vocabulary split in two halves normalized from exchanged (max, sum) pairs.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 264 | reinforcement-learning-for-llms 5.1 | Treat tokens as actions | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 265 | reinforcement-learning-for-llms 5.2 | Sample groups per prompt | 2. Policy-Gradient RL for LLMs | simulator-gpu | 2 |
| 266 | reinforcement-learning-for-llms 5.3 | Normalize group advantages | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 267 | reinforcement-learning-for-llms 5.4 | Handle zero-variance groups | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 268 | reinforcement-learning-for-llms 5.5 | Credit every answer token | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 269 | reinforcement-learning-for-llms 5.6 | Record tokens and logprobs | 3. Rewards, Environments & Rollouts | simulator-gpu | 2 |
| 270 | reinforcement-learning-for-llms 5.7 | Replay top-k and top-p filtered logprobs | 3. Rewards, Environments & Rollouts | simulator-gpu | 1 |
| 271 | reinforcement-learning-for-llms 5.8 | Merge vocabulary shards with log-sum-exp | 3. Rewards, Environments & Rollouts | simulator-multi | 1 |

#### Chapter 6: GRPO Training

Chapter goal: By the end you can compare two policies by logprob difference over a million actions at once on the simulated GPU, seeing the same three launches as for 65,536 with wider workgroups, measure how far an FP8 rollout copy's logprobs sit from the trainer's, see the gap close when both use the same quantized layers and truncate the importance weights of what remains, count the tokens whose experts flip between a rollout and a trainer of a mixture-of-experts policy and remove the flips by replaying the rollout's expert choices, compute the KL divergence and show from the launch records that its two directions run the same launches although their values differ, hold a trained policy near a frozen reference with a KL penalty, showing with the GPU memory counter that the reference is a second copy and from the launch records that every penalized step is the same launches, a count that belongs to the batch size, train on preference pairs with DPO against the same kind of frozen reference and see the chosen-minus-rejected margin rise, assemble the GRPO loss on fixed numbers for 2 and 8,192 groups, each part keeping its launches as they widen, and on recorded rollouts with the model and its reference on the GPU, the reference holding the model's bytes a second time, and train a tiny language model with it so that its training reward rises and its reward on prompts kept out of training does not fall, reading that collecting is forward passes only while an update adds backward and optimizer launches, send a trainer's weights to a rollout worker on the second GPU in one put and see the stale-weight logprob gap vanish, and distill a fine-tuned teacher into a base student, first on the teacher's data and then on the student's own samples, the held-out KL falling.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 272 | reinforcement-learning-for-llms 6.1 | Compare two logprobs | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 273 | reinforcement-learning-for-llms 6.2 | Match the rollout's quantized layers | 3. Rewards, Environments & Rollouts | simulator-gpu | 1 |
| 274 | reinforcement-learning-for-llms 6.3 | Replay the rollout's expert choices | 3. Rewards, Environments & Rollouts | simulator-gpu | 1 |
| 275 | reinforcement-learning-for-llms 6.4 | Measure KL divergence | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 276 | reinforcement-learning-for-llms 6.5 | Penalize drift from reference | 2. Policy-Gradient RL for LLMs | simulator-gpu | 2 |
| 277 | reinforcement-learning-for-llms 6.6 | Train on preference pairs | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 1 |
| 278 | reinforcement-learning-for-llms 6.7 | Assemble the GRPO loss | 2. Policy-Gradient RL for LLMs | simulator-gpu | 2 |
| 279 | reinforcement-learning-for-llms 6.8 | Train a tiny model | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |
| 280 | reinforcement-learning-for-llms 6.9 | Sync weights to the rollout worker | 3. Rewards, Environments & Rollouts | simulator-multi | 1 |
| 281 | reinforcement-learning-for-llms 6.10 | Distill a teacher | 1. Supervised Fine-Tuning & LoRA | simulator-gpu | 2 |

#### Chapter 7: Verifiers and Reward Design

Chapter goal: By the end you can write the two verifiers that RLVR training rests on, one that reads an answer as text, never running it, and rewards an exact match even in awkward responses, and one that accepts answers equal in value by parsing them as exact numbers, find and fix the faults of a faulty verifier and wrap a question set and its verifier as an environment, all as text work on the CPU; and you can build a reward that also scores output format, gives truncated responses zero and penalizes extra length and repetition, and find and close a reward-hacking loophole, taking each reward to the simulated GPU to count the groups that give no signal and the answers and hacks whose reward sits above their group's average, reading from the GPU memory counter that a composite reward of 262,144 answers keeps only its float32 result and from the launch records that a reward rule changes the numbers, not the launches, and that a million penalties are the same launches as 65,536 with 16 times the workgroups.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 282 | reinforcement-learning-for-llms 7.1 | Check answers exactly | 3. Rewards, Environments & Rollouts | pod-only | 2 |
| 283 | reinforcement-learning-for-llms 7.2 | Check math equivalence | 3. Rewards, Environments & Rollouts | pod-only | 2 |
| 284 | reinforcement-learning-for-llms 7.3 | Wrap a verified task | 3. Rewards, Environments & Rollouts | pod-only | 1 |
| 285 | reinforcement-learning-for-llms 7.4 | Combine reward components | 3. Rewards, Environments & Rollouts | simulator-gpu | 1 |
| 286 | reinforcement-learning-for-llms 7.5 | Score truncated responses | 3. Rewards, Environments & Rollouts | simulator-gpu | 1 |
| 287 | reinforcement-learning-for-llms 7.6 | Penalize length and repetition | 3. Rewards, Environments & Rollouts | simulator-gpu | 1 |
| 288 | reinforcement-learning-for-llms 7.7 | Spot reward hacking | 3. Rewards, Environments & Rollouts | simulator-gpu | 2 |

#### Chapter 8: Multi-Turn Rollouts

Chapter goal: By the end you can collect rollouts in which an environment replies with an observation after each turn of a model running on the simulated GPU and read from the launch records that every forward pass is the same 23 named launches, keep the exact token IDs of every turn and show that re-encoding the saved texts loses tokens, build the loss mask that counts only the tokens the model wrote and apply it to the logprobs of tens of thousands of padded rollouts as one multiply launch whose workgroups grow with the tokens, and run GRPO updates on two-turn rollouts whose logprobs come from one forward pass over the stored tokens, reporting the reward on prompts kept out of training before and after.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 289 | reinforcement-learning-for-llms 8.1 | Add observations per turn | 3. Rewards, Environments & Rollouts | simulator-gpu | 1 |
| 290 | reinforcement-learning-for-llms 8.2 | Keep exact tokens | 3. Rewards, Environments & Rollouts | pod-only | 1 |
| 291 | reinforcement-learning-for-llms 8.3 | Build the loss mask | 3. Rewards, Environments & Rollouts | simulator-gpu | 1 |
| 292 | reinforcement-learning-for-llms 8.4 | Train on collected rollouts | 2. Policy-Gradient RL for LLMs | simulator-gpu | 1 |

#### Chapter 9: Safety, Fairness and Responsible Release

Chapter goal: By the end you can say what a reward encodes and what it leaves out, counting the responses a reward pays in full that a written specification rejects; measure the accuracy gap between two slices of held-out prompts answered by a model on the simulated GPU, with a 95% confidence interval, reading from the launch records that both slices run the same launches; red-team a keyword guard and report its attack success and over-refusal rates from a recorded log; check a release manifest for missing data sources and for licences and terms that forbid the planned use; and write a model card whose size comes from the GPU memory counter and whose staged release plan names the checks each stage must pass.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 293 | reinforcement-learning-for-llms 9.1 | Name what a reward leaves out | 3. Rewards, Environments & Rollouts | pod-only | 1 |
| 294 | reinforcement-learning-for-llms 9.2 | Measure an accuracy gap between slices | 5. Held-Out Evaluation & Regression Checks | simulator-gpu | 1 |
| 295 | reinforcement-learning-for-llms 9.3 | Red-team a guard | 5. Held-Out Evaluation & Regression Checks | pod-only | 1 |
| 296 | reinforcement-learning-for-llms 9.4 | Check data and model licences | 4. Training Data Preparation | pod-only | 1 |
| 297 | reinforcement-learning-for-llms 9.5 | Write a model card for a staged release | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 1 |

#### Chapter 10: RL Run Diagnosis and Capstone

Chapter goal: By the end you can track held-out accuracy beside training reward during an RL run on the simulated GPU, reading from the launch records that evaluation is forward passes only, and find on the GPU, for one run or five at once through the same launches, where reward pulls away from accuracy; provoke a collapse and catch it from falling entropy read with one wait per update, and spot collapsed runs in logs; roll back to the last healthy checkpoint and show by measuring that the restored model is the healthy one and takes exactly its parameters' and buffers' bytes; and apply GRPO with a verifier and a composite reward to the supplied fine-tuned model, reading what the run holds in GPU memory, and judge the result with a 95% confidence interval across three seeds.

| # | Lesson | Title | Skill group | Lab tag | Labs |
|---|---|---|---|---|---|
| 298 | reinforcement-learning-for-llms 10.1 | Evaluate during training | 5. Held-Out Evaluation & Regression Checks | simulator-gpu | 2 |
| 299 | reinforcement-learning-for-llms 10.2 | Provoke and spot collapse | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 2 |
| 300 | reinforcement-learning-for-llms 10.3 | Roll back a run | 7. Run Tracking, Diagnosis & Handover | simulator-gpu | 2 |
| 301 | reinforcement-learning-for-llms 10.4 | Apply GRPO to a pretrained model | 2. Policy-Gradient RL for LLMs | simulator-gpu | 2 |

## 6. Totals

- Lessons: 301
- Labs: 426 (198 lessons with one, 81 lessons with two and 22 lessons with three)
- Labs by kind: python 403, cpp 0, terminal 23
- Labs that run on the simulated GPU: 295
- Lessons by lab tag: simulator-gpu 200, simulator-multi 19, pod-only 82
- Courses: 16; chapters: 62
- The existing course Python Essentials for Agent Builders starts the path and is counted: 62 lessons.

| Order | Course | Lessons | Labs | simulator-gpu | simulator-multi | pod-only | First lesson | Last lesson |
|---|---|---|---|---|---|---|---|---|
| 1 | Python Essentials for Agent Builders | 62 | 98 | 0 | 0 | 62 | 1 | 62 |
| 2 | Linux and Shell on a GPU Machine | 20 | 29 | 9 | 10 | 1 | 63 | 82 |
| 3 | PyTorch: First Tensors | 4 | 4 | 3 | 1 | 0 | 83 | 86 |
| 4 | Maths: Bits and Matrices | 9 | 12 | 9 | 0 | 0 | 87 | 95 |
| 5 | PyTorch: Shapes | 5 | 8 | 5 | 0 | 0 | 96 | 100 |
| 6 | LLM Basics | 19 | 29 | 18 | 1 | 0 | 101 | 146 |
| 7 | Maths: Change and Chance | 9 | 11 | 9 | 0 | 0 | 113 | 121 |
| 8 | PyTorch: Computing With Tensors | 18 | 23 | 18 | 0 | 0 | 122 | 139 |
| 9 | Your First Fine-Tune | 9 | 10 | 7 | 0 | 2 | 147 | 155 |
| 10 | Maths: Averages and Plots | 6 | 7 | 6 | 0 | 0 | 156 | 161 |
| 11 | LLM Inference Mechanics | 18 | 32 | 18 | 0 | 0 | 162 | 179 |
| 12 | From Framework to GPU | 4 | 4 | 2 | 0 | 2 | 180 | 183 |
| 13 | PyTorch: Dtypes and Devices | 7 | 10 | 7 | 0 | 0 | 184 | 190 |
| 14 | Model Sizing | 5 | 8 | 5 | 0 | 0 | 191 | 195 |
| 15 | Fine-Tuning in Practice | 48 | 67 | 37 | 5 | 6 | 196 | 243 |
| 16 | Reinforcement Learning for LLMs | 58 | 74 | 47 | 2 | 9 | 244 | 301 |
| | **Total** | **301** | **426** | **200** | **19** | **82** | | |

## 7. Still to verify on the lab image

18 lab lines on this path are marked `UNTESTED:` (18 of 426). Each is listed with its lesson and the check it owes.

1. Lesson 70, linux-and-shell-on-a-gpu-machine 1.8 (Repeat commands with loops), lab 1 `loops-and-waits`, runs on the simulated GPU: files/launch_size.sh and files/gpu_name.py on the lab image, and the timing of the wait step against the test's background writer
2. Lesson 71, linux-and-shell-on-a-gpu-machine 1.9 (Read JSON launch records with jq), lab 1 `read-launch-records`, runs on the simulated GPU: jq in the bodha-amd-gpu-lab image, and that every instruction-mix record line on standard error is one JSON object starting with `{` that holds kernel_name and grid
3. Lesson 79, linux-and-shell-on-a-gpu-machine 2.8 (Run a script with options from Python), lab 1 `options-and-subprocess`, runs on the simulated GPU: child Python processes started by the tests attaching to the simulated GPU beside the test's own process (developer-tools 3.1 lab 1 starts them the same way)
4. Lesson 80, linux-and-shell-on-a-gpu-machine 2.9 (Find text with Python regular expressions), lab 1 `regex-kernel-log`, runs on the simulated GPU: files/kernel_log_b.txt (a second recording whose addresses differ) and logs.kernel_log on a Python GPU program under `rj-plugin logging
5. Lesson 81, linux-and-shell-on-a-gpu-machine 2.10 (Pass functions as values), lab 1 `functions-as-values`, runs on the simulated GPU: gpu.sum_on with an empty list on the CPU (the total 0.0 case)
6. Lesson 82, linux-and-shell-on-a-gpu-machine 2.11 (Write a generator), lab 1 `lazy-gpu-chunks`, runs on the simulated GPU: gpu.py's counter of sums (new for this lab)
7. Lesson 155, first-fine-tune 2.3 (Fine-tune for one epoch), lab 1 `one-epoch`, runs on the simulated GPU: the one-step agreement of sft_step with the reference run after pre-filled gradients (1e-6) and this test layout not yet run on the lab image
8. Lesson 170, llm-inference-mechanics 5.4 (Mix values by attention), lab 3 `scale-by-root-d`, runs on the simulated GPU: the 15% bands for 4,096 draws on the simulator, to be confirmed on one run
9. Lesson 186, pytorch-dtypes-and-devices 1.3 (Compare CPU and GPU results), lab 2 `tolerance-by-dtype`, runs on the simulated GPU: the lab's own float32 then bfloat16 64 x 64 matrix product, its seconds and its lab and simulator peaks at gpu-large
10. Lesson 226, fine-tuning-in-practice 3.16 (Rotate before 4-bit rounding), lab 1 `hadamard-rotation`, runs on the simulated GPU: the lab split from the quantize-while-loading part is not yet run on the lab image
11. Lesson 230, fine-tuning-in-practice 3.20 (Quantize while loading), lab 1 `stream-to-fp8`, runs on the simulated GPU: the lab split from the rotation part is not yet run on the lab image
12. Lesson 237, fine-tuning-in-practice 4.7 (Write a reproduction report), lab 2 `repro-report`, runs on the simulated GPU: the six-key wording of TODO 1 and assert 1 has not been re-run on the lab image
13. Lesson 256, reinforcement-learning-for-llms 3.5 (Check an answer with a verifier), lab 1 `exact-answer-reward`, runs on the pod: the lab has not been run on the lab image
14. Lesson 257, reinforcement-learning-for-llms 3.6 (Preview GRPO and DPO), lab 1 `grpo-dpo-preview`, runs on the simulated GPU: the lab has not been run on the lab image
15. Lesson 280, reinforcement-learning-for-llms 6.9 (Sync weights to the rollout worker), lab 1 `weight-sync`, runs on the simulated GPU: the rollout return through a mori_pair put has not been run in this job on the lab image
16. Lesson 300, reinforcement-learning-for-llms 10.3 (Roll back a run), lab 2 `rollback-contract`, runs on the simulated GPU: the lab has not been run on the lab image; files/run_log.jsonl is not recorded yet
17. Lesson 301, reinforcement-learning-for-llms 10.4 (Apply GRPO to a pretrained model), lab 1 `grpo-capstone`, runs on the simulated GPU: the redesigned run (12 updates per seed, the held-out answer log-probability) has not been run on the lab image; whether the per-seed gains clear the three-seed interval is not checked, and the Budget is estimated
18. Lesson 301, reinforcement-learning-for-llms 10.4 (Apply GRPO to a pretrained model), lab 2 `seed-verdict`, runs on the simulated GPU: start_score and the build-written seed table have not been run on the lab image

Supplied models and files these labs assume (all in the lab image):

- `sum-tiny-base`: the small pretrained language model (one layer, width 32, 17,822 parameters), pretrained so that it writes numbers but gets most held-out sums wrong. Named by 43 labs in 37 lessons, first at lesson 146.
- `sum-tiny-ft`: the same model after a fine-tune on the sums training split; it must get between 0.4 and 0.6 of the held-out sums right and at least 2 of the 24 general prompts fewer right than the base model. Named by 30 labs in 25 lessons, first at lesson 205.
- `sum-deep-base`: the same design with four layers, 55,934 parameters; fine-tuning-in-practice 5.4 runs it split over the two simulated GPUs. Named by 6 labs in 6 lessons, first at lesson 198.
- `sums/` data: the tokenized training, held-out, general and overfit example sets with their loss masks. Named by 38 labs in 33 lessons, first at lesson 146.
- the tiny random model `tiny-llama`: the two-layer random-weight model the language-model basics labs read and run, with `tiny_lm.py`, which loads it in plain PyTorch. Named by 53 labs in 40 lessons, first at lesson 101.
- the demonstration tokenizer: a small byte-pair tokenizer with a chat template, trained by the lab author. Named by 6 labs in 3 lessons, first at lesson 102.
