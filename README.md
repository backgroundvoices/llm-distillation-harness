# LLM Distillation Harness

Teach a **small model** to do one job by copying a **big one**, then measure honestly
whether the trade was worth it.

A large general model can do most narrow tasks well, but it has to be handed the rules on
every single call, forever, and it is slow. Distillation moves those rules out of the
prompt and into a small model's **weights**. This repo runs that end to end — generate
data, label it with the teacher, LoRA fine-tune a student, serve it, and score both models
on held-out data — and prints the accuracy, latency and cost delta.

Runs **100% locally and for free** on [Ollama](https://ollama.com) plus a CPU LoRA
fine-tune. **No GPU required.**

The worked example is fraud triage (approve / review / block), but the harness does not
care: swap in any task where an input maps to a checkable output.

## The result

Teacher `qwen2.5:3b` (1.9 GB) distilled into `Qwen2.5-0.5B-Instruct` + LoRA (531 MB),
scored on 120 held-out examples neither model was trained on:

| | teacher 3B | student 0.5B |
|---|---|---|
| accuracy | 88% | **100%** |
| — approve / review / block | 40/40 · 39/40 · **27/40** | 40/40 · 40/40 · **40/40** |
| p95 latency | 2718 ms | **653 ms** (4.2× faster) |
| cost / 1k decisions | $0.0552 | **$0.0147** (73% cheaper) |

Cost assumes $0.10/compute-hour, a small on-demand CPU instance. The absolute number is
only as good as that rate; the *ratio* is the result and holds whatever the rate is.

**Read the `block` row first.** The teacher's 88% hides a specific, dangerous weakness: it
is perfect on `approve`, near-perfect on `review`, and gets only **27 of 40 blocks right**
— every miss downgraded to `review`. It is timid on exactly the class where a mistake is
expensive. Aggregate accuracy cannot see this, which is why per-class scoring is on the
scorecard and not an optional extra.

## How it works

```mermaid
flowchart TB
  G["TransactionGenerator<br/>label fixed by template"]:::code --> TR["train split (450)"]:::store
  G --> EV["held-out split (120)"]:::store
  TR --> T["teacher · 3B<br/>full rules in prompt"]:::llm
  T --> F{"matches<br/>ground truth?"}:::gate
  F -->|no, 59 rows| X["discarded"]:::danger
  F -->|yes, 391 rows| J["train.jsonl<br/>teacher's answer +<br/>student's short prompt"]:::store
  J --> L["LoRA fine-tune<br/>0.44% of weights · CPU"]:::code
  L --> S["student · GGUF q8_0<br/>served by Ollama"]:::llm
  EV --> SC["Evaluator<br/>accuracy · per-class · p50/p95 · cost"]:::io
  T --> SC
  S --> SC

  classDef io fill:#16202b,stroke:#16202b,color:#ffffff;
  classDef llm fill:#0f766e,stroke:#0b5c56,color:#ffffff;
  classDef code fill:#334155,stroke:#1e293b,color:#ffffff;
  classDef store fill:#b45309,stroke:#8a3f07,color:#ffffff;
  classDef gate fill:#ffffff,stroke:#94a3b8,color:#334155;
  classDef danger fill:#b91c1c,stroke:#7f1d1d,color:#ffffff;
```

Three decisions shape the result, and they transfer to any distillation task.

**Ground truth comes from the generator, never from a model.** Each template emits only
the signals that justify its label, so "correct" is a property of the data. Had the teacher
labeled the eval set it would score 100% by definition and the comparison would measure
nothing.

**Rejection sampling.** A teacher label is kept only when it matches ground truth — 391 of
450 here. Distilling raw teacher output teaches the student the teacher's mistakes as
diligently as its successes. The keep rate is also a free read on teacher accuracy (87%,
which the independent evaluation later reproduced as 88%).

**The teacher's answer, the student's prompt.** Each training row pairs the teacher's
output with the *student's* two-line prompt, not the paragraph of rules that produced it.
That pairing is the distillation: rules stop being tokens resent on every call and become
weights. It is also where the cost saving comes from — not just the smaller model.

## Did the student really beat its teacher?

Partly. The honest answer has two halves, and both matter if you are going to trust a
number like this.

**The `block` improvement is real and explainable.** The student saw only the 91 block
examples the teacher got *right*; it never saw the teacher hedge. Rejection sampling
filtered the teacher's timidity out of the curriculum, so the student learned a cleaner
rule than its teacher actually follows. A student exceeding its teacher sounds impossible
until you notice it learned from a corrected transcript.

**But 100% is inflated, because of how the eval set is built.** The held-out split uses a
different seed — different amounts, merchants, times — but draws on the *same eleven
sentence templates* as training. The student very likely learned `template → label`, a far
easier task than the real one. The score proves the pipeline works end to end and that the
weights absorbed the mapping. It does **not** prove the student would survive inputs
phrased in ways it has never seen.

The fix is a held-out set generated from *different* templates than training. That is the
first thing to change for a serious evaluation, and it would certainly pull the student
below 100%.

## What broke, and what it teaches

Three bugs, all worth more than a pipeline that worked first time.

**A convenience helper silently rewrote the prompt.** Spring AI's `.entity(Class)` appends
a JSON-schema block to the prompt. General models ignore the extra text. The distilled
student — specialised onto one exact input shape — did not: it fenced its JSON in Markdown
(unparseable), and worse, returned decisions contradicting their own rationale (`block`
justified by *"routine purchase at familiar merchant"*). Left alone this produces a
real-looking scorecard blaming distillation for damage the harness caused. The rule:
**whatever prompt you train on is the prompt you must serve.** Output structure belongs in
the decoder (`format=json`), not in prompt text a model may decline.

**Retries cannot fix a deterministic failure.** Three retries were dutifully re-issuing a
`temperature=0` request and receiving byte-identical malformed output each time. Retries
are for transient faults; response shape is the decoder's job.

**A silent null produced a complete, plausible, fictitious scorecard.** After the prompt
fix the teacher answered `{"classification": "approve"}`; Jackson bound the unknown field
to nothing, left `action` null, and null lost every comparison. The result was a clean
report reading **0% on all 120 examples and all three classes** — a number with no visible
defect in it, describing nothing. It was caught only because 0% was implausible against a
known 87%. Two lessons: unparseable output must raise, never default; and a generalist
needs the field contract in its prompt while a specialist already knows it — the same
asymmetry as the rules, billed the same way, in input tokens.

## Prerequisites

- **JDK 17+** (built for 17, verified on JDK 25). No Gradle install needed — the repo ships
  the wrapper.
- **[uv](https://docs.astral.sh/uv/)** for the Python training step. It pins Python 3.12
  and installs CPU-only PyTorch.
- **[Ollama](https://ollama.com)** with the teacher model pulled:

```bash
ollama serve
ollama pull qwen2.5:3b
```

## Run it

```bash
./gradlew bootRun --args='distill'    # teacher labels 450 examples      (~25 min)
cd training && ./distill.sh           # LoRA fine-tune + GGUF + register (~25 min)
cd .. && ./gradlew bootRun --args='evaluate'   # both scorecards + the trade
./gradlew test                        # build gate
```

Timings are for a 16-core CPU with no GPU. `distill.sh` clones llama.cpp on first run for
its GGUF converter.

`DistillationTest` asserts both halves of the claim separately, because only together do
they justify shipping a smaller model: the student must clear an accuracy floor on
held-out data **and** actually be faster than the teacher it replaces. Fast and wrong, or
accurate and no cheaper, fails the build.

## Adapt it to your task

| To change | Edit |
|---|---|
| The task and its labels | `TriageDecision`, `TransactionGenerator` |
| Teacher / student models | `ModelUnderTest` — two strings |
| Dataset sizes and seeds | `DatasetSpec` |
| LoRA rank, epochs, learning rate | `SETTINGS` in `training/train_lora.py` |
| Cost assumption | `COMPUTE_USD_PER_HOUR` in `Scorecard` |

If you have real labeled data, drop `TransactionGenerator` entirely and load it — the
generator exists only so the repo is runnable with no data of your own.

A stronger teacher costs only time: `qwen2.5:7b` makes it a 14× rather than 6×
distillation, at roughly 90 minutes of CPU labeling.

## Why Java, and where it stops

Everything is Java except one step. LoRA training needs PyTorch autograd and the `peft`
adapter implementations, and no equivalent exists on the JVM — so `training/` is Python,
and only for the fine-tune and the GGUF export. Data generation, teacher labeling, serving
and scoring stay in Java, and the student is registered with Ollama so it is served exactly
like the teacher, through one client, with identical decoding settings. That split is also
how this looks in industry: train in Python, serve and measure everywhere else.

## Honest limits

- **Template overlap between train and eval** inflates the student's 100% (above).
- **The student is served at q8_0, the teacher at q4.** The student carries the heavier
  numeric format, so the 4.2× speed gap is a floor, not a ceiling.
- **One merged model, not adapters.** The LoRA is merged into the base for GGUF export.
  Production multi-tenant serving keeps adapters separate — one base in memory, many small
  adapters swapped per request — which is the scalable shape this repo does not use.
- **Fine-tuning is narrowing.** The student is better at this task and worse at everything
  else than the base model was.
- **No judge on rationale quality.** Only the action is scored; a decision could be right
  for a stated reason that is nonsense.

## Stack

Java 17+ · Spring Boot 4.1 · Spring AI 2.0 · Ollama · Python 3.12 · PyTorch CPU ·
`transformers` · `peft` · `trl` · llama.cpp (GGUF export).

## License

MIT — see [LICENSE](LICENSE). Use it, fork it, teach with it.
