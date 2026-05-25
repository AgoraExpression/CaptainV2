# Captain (Cap)

A from-scratch **hyperdimensional computing (HDC)** kernel in pure Java — no GPU, no
external dependencies, runs anywhere a JVM does. Concepts are points in a very
high-dimensional binary space; reasoning is geometry.

This is the seed. It is small enough to read in one sitting and understand completely.

**Run it (pure CLI — clone and go):** type **`allaboardcaptain`** in a terminal. cap wakes up,
you chat in the terminal, and you say **`byecap`** to leave (it saves on the way out). No browser,
no server, no network — just a JDK 17+. Commands inside the chat: `:why <words>` `:field` `:dream`
`:gen <seed>` `:stats`.

*(Prefer a browser? `cap` or the desktop **Captain** shortcut still serve the web chat, phone-reachable on your WiFi.)*

## Measured results (single CPU, no GPU)

| Property | Result |
|----------|--------|
| Quasi-orthogonality of 10,240-bit atoms | mean **0.5000**, sd **0.0049** (theory 1/(2√D)) |
| Cleanup recall, 20,000 stored symbols, 45% bit-noise | **100%** |
| Superposition: distinct concepts in one vector | **128** at 100% (256 → 94%) |
| Sequence depth (permutation-encoded, one vector) | **16** at 100% per-slot |
| Analogy "dollar:USA :: ?:Mexico" (geometry only) | **peso** (0.628 vs 0.500 noise) |
| Tsetlin Machine on XOR (perceptron-impossible) | **100%**, rules printed in English |
| Resonator factorization | **100%** ≤4 factors; degrades past (spin-glass wall) |
| Reactor proof: held-out generalization to **novel words** | n-gram **44%** → Resonator→Tsetlin **100%** |
| Sequence-grammar (XOR-parity), learned-basis, novel words | **100%** (counter pinned at ~50%) |
| Distributional learning | discovers grammar **unsupervised** (modals/pronouns cluster) |
| FCA on 330k-word corpus | 3,809 words → **33** coalesced regions, multi-membership |
| Throughput | ~**1.1M** binds/sec, ~**3.1M** similarities/sec |

Honest limits: the voice is locally-fluent n-gram-grade prose (cosmetically sentence-shaped),
not an LLM; `permute` is the one slow primitive (~7K/sec, O(D)); the field's non-local concept
bridge is partly masked by glue words; persistence currently covers conversation-learned concepts
(corpus knowledge is re-derived from the seed text at boot).

## The idea

Every concept, role, value, and record is a **hypervector**: a string of 10,240 bits.
Two independently random hypervectors are almost exactly half their bits apart — they are
*quasi-orthogonal*. **Distinction is the substrate.** From there, three operations:

| Operation | Implementation | Meaning |
|-----------|----------------|---------|
| **bind**    | bitwise XOR              | attach a value to a role; reversible (`a⊕b⊕b = a`) |
| **bundle**  | bitwise majority vote    | superpose a set into one vector similar to each member |
| **permute** | cyclic bit rotation      | encode order/position so `A,B,C ≠ C,B,A` |

Similarity is normalized Hamming distance: `1.0` identical, `~0.5` unrelated.

Meaning is **holographic** — never in any single bit, always distributed across all of
them. A noisy result is resolved to the nearest known symbol by an associative
**cleanup memory**, which is also where long-term memory lives: meaning is *where* a
symbol sits in the space.

## Why it matters

- **CPU-native.** Pure integer/bit operations. No tensors, no GPU, no Python.
- **Tiny + portable.** Four classes, standard library only. Runs on a netbook, a server,
  a phone — anything with a JVM.
- **Graceful.** Degrades smoothly under noise instead of failing hard.
- **Transparent.** Every step is inspectable; nothing is a black box.

It is *not* a large language model and will not hold a conversation. It is a different,
older, GPU-free lineage of machine intelligence (Kanerva's hyperdimensional computing and
sparse distributed memory) that the transformer era largely walked past.

## Layout

```
src/com/geomind/hdc/
  Hypervector.java   core immutable vector: bind / bundle / permute / similarity
  Hyperspace.java    a seeded space; mints quasi-orthogonal atomic vectors
  ItemMemory.java    associative cleanup memory (nearest-symbol recall, ranking)
  Demo.java          self-tests + "dollar of Mexico" analogy + sequence demo
jdk/                 bundled portable JDK 21 (so the project is fully self-contained)
bin/                 compiled classes
```

## Build & run

A bundled JDK is included so nothing else is required.

```cmd
build.cmd     :: compiles src/ -> bin/
run.cmd       :: runs the dollar-of-Mexico demo
allaboardcaptain.cmd :: pure-CLI chat with cap  <-- talk to it (say "byecap" to leave)
talk.cmd      :: the older interactive shell (n-gram brain)
web.cmd       :: serves the browser chat UI on http://localhost:8088/  (phone too)
allow-web.cmd :: opens firewall port 8088 for phone access (run once, as admin)
sdm.cmd       :: sparse distributed memory: denoising + capacity demo
tsetlin.cmd   :: Tsetlin Machine: learns AND + XOR concepts, prints the rules
resonator.cmd :: Resonator Network: factor a bound product back into its atoms
proof.cmd     :: Resonator->Tsetlin: held-out generalization jumps 66.7% -> 100%
seq.cmd       :: Sequence window: order via permutation (rho), recover from any vocab
grammar.cmd   :: Sequence grammar: Tsetlin learns an XOR rule + generalizes to NOVEL words
reactor.cmd   :: Semantic reactor: learned regions + constraint-clamped, explainable generation
captain.cmd   :: Full reactor session: perceive -> project -> reason -> speak -> explain -> dream
fca.cmd       :: Multi-membership + Boolean concept lattice (FCA) over learned regions
probe.cmd     :: Substrate/capacity/throughput diagnostics
```

### Talking to it from a browser (web.cmd)

`web.cmd` starts a dependency-free local web server (JDK built-in `com.sun.net.httpserver`)
on port 8088 and prints both a `localhost` URL and a LAN URL you can open from your phone on
the same WiFi. The page is a self-contained CRT-styled chat; the same surface as the shell
(plain text learns + replies; `:`commands work). The brain persists to `brain.bin` and saves
on Ctrl-C.

### Talking to it (the living shell)

`talk.cmd` opens an interactive brain that learns from every line, replies in its own
voice, remembers what you say, and **persists to `brain.bin`** so it develops across
sessions. Plain text is conversation; lines starting with `:` are commands:

```
:learn <path>          ingest a whole text file (bulk / live data)
:gen [seed words]      generate a passage
:recall <text>         most similar memory
:teach <label> <text>  add a classification example
:classify <text>       classify by nearest learned prototype
:stats                 what it knows
:save [path]           snapshot the brain
:quit                  save and exit
```

**Honest expectations:** generation is n-gram/Markov quality &mdash; locally fluent,
globally wandering. It is not a chatbot that understands. Recall works by *word overlap*,
so "what is my son's name" finds the sentence about your son, but a heavy paraphrase may
miss. The memory, vocabulary growth, classification, and cross-session development are the
genuinely strong parts.

Or directly with any JDK 17+:

```sh
javac -d bin $(find src -name "*.java")
java -cp bin com.geomind.hdc.Demo [dimension] [seed]
```

## What the demo proves

1. **Properties** — random vectors are quasi-orthogonal (~0.500), binding is reversible,
   a bundle stays similar (~0.75) to each of its members.
2. **Analogy** — encodes a USA record and a Mexico record, then answers
   *"what is the dollar of Mexico?"* with **peso** (and *"capital?"* with **mexico city**)
   by vector geometry alone — never looking the fact up.
3. **Sequence** — `[A,B,C]` and `[C,B,A]` produce distinct vectors via permutation.

## Where it grows

- **Vocabulary at scale** — tens of thousands of symbols stay near-orthogonal at 10k bits.
- **Records & graphs** — bundle bound role/value pairs into structured memories.
- **Classification** — average training examples per class into a prototype hypervector;
  classify by nearest prototype. (Fast, online, CPU-only.)
- **Sequences & language** — n-gram / trigram text models via permutation.
- **Cellular-automata growth** — a small seed rule that builds structure over time.

## Modules built so far

- `Hypervector`, `Hyperspace`, `ItemMemory` — the HDC core.
- `Tokenizer`, `Lexicon`, `NgramModel`, `EpisodicMemory`, `Classifier`, `Brain`, `GeomindShell`
  — the living, persistent, talk-to-it system (`talk.cmd`).
- `SparseDistributedMemory`, `SdmDemo` — Kanerva content-addressable memory: denoising recall
  and graceful capacity in a fixed-size store (`sdm.cmd`). Not yet wired into the Brain;
  the natural next step is to use it as the Brain's recall layer at scale.
- `GeomindServer` — browser interface over the Brain (`web.cmd`), pure JDK HTTP server.
- `TsetlinMachine`, `TsetlinDemo` — Boolean-logic learning (Granmo): clauses of literals, voted by
  Tsetlin automata, trained with Type I/II feedback. Pure integer/bitwise, interpretable, learns
  non-linear concepts (proves XOR, which a single-layer perceptron cannot). The learning organ
  (`tsetlin.cmd`).
- `GeomindTsetlinDemo` — the bridge: the Tsetlin Machine learning on raw 10,240-bit HDC records,
  with a held-out split. Honest finding: it *fits* anything (Cover's theorem makes a few points in
  10k-D separable) but *generalises* poorly from a smeared holographic bundle — which is the
  evidence that the next organ should be a recoverable encoding / resonator that hands the learner
  features it can factor, not a bundle that smears them across every bit.
- `ResonatorNetwork`, `ResonatorDemo` — the decomposition organ (Frady/Sommer): factor a bound
  product `a⊕b⊕c…` back into its atoms by mutual cleanup, no enumeration (`resonator.cmd`).
  Asynchronous bipolar update, random restarts, self-verifying (re-binds to check). Pure
  integer/bitwise. Solid through ~4 factors (an object's attributes recover at 100%); degrades
  gracefully as the hidden search space explodes. Higher capacity would need OLS weights (matrix
  inversion = floating point), deliberately skipped to stay integer-only.
- `SequenceWindow`, `SequenceDemo` — the arrow of time (`seq.cmd`): a 3-word window encoded with the
  permutation operator ρ so order becomes part of the geometry (`window(A,B,C)` is quasi-orthogonal
  to its reorderings). Any slot reads back by de-permute + Lexicon cleanup — 100% recovery at 500 /
  5,000 / 20,000 words (flat), because each slot is recovered independently, not by joint search.
  The 3-word span sits under the resonator's ~4-factor frustration ceiling. Foundation for the
  sequence learner; not yet wired into the Brain.
- `PropertyBasis` — the learned projection layer: single-pass online clustering in the hypervector
  space that *discovers* shared properties (which words are the same kind of thing) with no labels,
  then projects any vector to a clean one-hot property code. The "perception" step the crystal needs.
- `SequenceGrammarDemo` — the kill-shot (`grammar.cmd`): a hidden XOR-parity grammar where words
  carry a shared Hot/Cold geometry. Four learners on train / unseen-combo / novel-word:
  COUNTER (n-gram) 100/48/44 (chance — XOR is flat); Tsetlin on RAW atoms 92/61/52 (can't
  generalise, drowns in identities); Tsetlin on a GIVEN property basis 100/100/100; Tsetlin on a
  LEARNED basis (`PropertyBasis` discovers 2 pure clusters from 16 unlabelled words) **100/100/100**.
  The full three-stage reactor — perception → learned property basis → logic — generalises to
  entirely novel words with nothing given. Proof of necessity: logic needs clean features first.
- `ResonatorTsetlinDemo` — the loop closed (`proof.cmd`): encode objects as bound products, let the
  resonator factor each back into clean atoms (36/36 exact), then feed those to the Tsetlin Machine.
  Held-out generalisation jumps from 66.7% (Tsetlin on raw smeared bits) to 100% (Tsetlin on
  recovered atoms) for both a linear and a non-linear concept — empirical proof that the bottleneck
  was the encoding, and that decomposition is what makes the rule learnable.

## Corpora

`:read <path>` bulk-trains the voice (vocabulary + n-gram) without storing each line.
Bootstrapped on the Book of Enoch (Charles 1917, public domain) — try
`:gen and it came to pass`.
```
