# Captain

A from-scratch cognitive architecture built on **Vector Symbolic Architectures (VSA)**, also called
**Hyperdimensional Computing (HDC)**. Pure Java, CPU-only, zero third-party dependencies, no GPU, no
backpropagation, and no floating-point linear algebra in the representational core. It was developed
and runs on commodity hardware (a low-end Celeron laptop).

Captain is **not** a neural language model. It is a stateful symbolic–connectionist inference system:
every concept, role, and record is a 10,240-bit vector; all core computation is bitwise/integer; and
memory is carried in the **geometry of the representation itself** rather than in a separate parameter
store. The program you run is `cap`.

> A note on terminology. This document uses several words in a specific operational sense. **"Live"**
> means a *persistent, always-on inference loop with working memory that carries state across turns* —
> a stateful agent, not a stateless function call. It is **not** a claim of sentience. **"Organ"** means
> a *module/subsystem*. **"Thought"** means an *attractor state of the associative memory*. These are
> engineering terms here, defined precisely below.

---

## 1. Design philosophy and the principles it rests on

The architecture is a deliberate bet on a handful of well-established mathematical facts, used as load-
bearing structure rather than metaphor.

- **Concentration of measure / quasi-orthogonality.** Two independent random 10,240-bit vectors agree
  on ~50% of their bits with overwhelming probability; the standard deviation of that agreement is
  `≈ 1/(2√D) ≈ 0.005`. Consequence: the space holds an enormous number of near-orthogonal symbols, and
  similarity is a smooth, noise-tolerant signal. Distinctness is the substrate.
- **A closed algebra of three operations.** *Binding* (`XOR`) associates a role with a filler and is
  its own inverse, so structures are losslessly recoverable. *Bundling* (bitwise majority vote)
  superposes a set into one vector similar to each member. *Permutation* (cyclic bit-rotation) encodes
  order/position. These three close the system: arbitrary records, sequences, and trees compose and
  decompose with integer ops alone.
- **Energy-based associative memory.** Recall is descent to the nearest attractor (Hopfield / Dense
  Associative Memory). We never materialize the weight matrix; the recall field is computed on the fly
  from stored patterns, so the dynamics are `O(K·D)` integer arithmetic.
- **Distributed, holographic representation.** Meaning is not localized in any bit; it is spread across
  all of them. This yields graceful degradation and content-addressable recall.

**Hard constraints (chosen, not incidental):** no GPU, no floating-point in the representation, no
SVD/matrix inversion, no gradient backpropagation, no external libraries, and it must run on a potato.
These constraints force algorithmic solutions over brute force, keep every step interpretable, and —
via the JVM — make the system genuinely write-once-run-anywhere.

---

## 2. Representational core (the V1 substrate)

| Component | Role (technical) |
|---|---|
| `Hypervector` | 10,240-bit packed vector; `bind`/`bundle`/`permute`/`similarity` |
| `Hyperspace` | seeded factory of quasi-orthogonal atoms |
| `ItemMemory` | cleanup (nearest-neighbour) associative recall |
| `SemanticMemory` | distributional context fingerprints (co-occurrence embeddings), mean-centered/contrastive |
| `PropertyBasis` | online clustering of fingerprints into category "regions" with ART-style vigilance (stability–plasticity) |
| `Tokenizer`, `NgramModel`, `EpisodicMemory`, `Brain` | tokenisation, local fluency model, episodic store, runtime |

---

## 3. Captain V1 — the working thesis

V1 established that real associative cognition runs on a CPU with no dependencies. Its pipeline:
**perceive** (distributional fingerprints) → **categorise** (cluster into property regions) →
**generate** (constraint satisfaction over an n-gram fluency model nudged by a learned region-transition
prior) → **persist** (the learned structure is serialised and rebuilt). Additional modules: Sparse
Distributed Memory (Kanerva), a Tsetlin Machine (interpretable Boolean-clause learning), and a Resonator
Network (factorisation). V1 was packaged and published.

---

## 4. Captain V2 — what was added, and how it was validated

Every module below was built, measured against a baseline, and **kept only if it earned its place**;
several were measured and rejected. Numbers are held-out or capacity measurements, not training scores.

**Kept and integrated into live generation:**
- **Deliberation via attractor settling** (`HopfieldMemory`). The working-memory state is settled into
  the nearest coherent attractor before output; settling depth is modulated by a surprise signal.
- **Surprise / order signals** (`Homeostat`). Surprise = `1 − max similarity to known prototypes`
  (a prediction-error signal in the predictive-coding sense); a Kauffman order index labels the
  cluster regime. Drives deliberation depth and the attention loop.
- **Central-tendency correction.** The working-memory state is built with **inverse-frequency
  (surprisal) weighting** so rare, content-bearing words dominate the intent vector instead of function
  words; topic identity is committed *before* the settling step (which was shown to over-collapse).
- **Dialogue-act handling** (`DialogueAct`). Detects utterance type (question/greeting/statement) and,
  for questions, seeds the reply on the asked-about topic instead of echoing the interrogative — the
  question→answer adjacency pair, realised geometrically.
- **Chunk module** (`Chunks`, Re-Pair grammar induction). Recurring multi-word units ("of the round
  table", "the son of") are induced by compression and emitted intact during generation. Measured:
  **+6.4 points attested-trigram rate** vs word-by-word. Persisted to disk so startup stays cheap.
- **Unsupervised parser** (`Parser`). Mutual-information agglomerative constituency bracketing
  (Magerman–Marcus lineage) with surprisal-based head assignment → head→dependent arcs. Deterministic,
  integer, no neural net. Recovers 8/10 known constituents; its head-weighting of the intent field is
  measured non-destructive and mildly beneficial (+1 distinct topic region in the A/B).
- **Global Workspace** (Baars/Dehaene), **functional**. Each module places a salience bid for control
  of the turn; the winning coalition is broadcast and **actually re-weights generation** (a dialogue-act
  win commits harder to the answer topic; a semantic-field/attention win holds generation nearer the
  topical/grounded intent). Measured A/B: reply on-topic rate **26.8% with vs 21.7% without (+5.1
  points)**. The `:workspace` command reports the live bids for transparency.
- **Local Hebbian learning.** A novel word accumulates the bundled fingerprints of its neighbours —
  local, no-gradient, persistent few-shot grounding.

**Representational capabilities (validated as capacity proofs; substrate for the above):**
- **Residue VSA** (`ResidueVSA`): integers encoded via CRT over coprime moduli; exact recovery past the
  resonator's factorisation wall.
- **Letter-geometry** (`LetterGeometry`): words encoded from 26 letter atoms by position-permuted
  bundling and decoded back — spelling reconstructed from geometry with no character strings stored.
- **VSA dependency-arc binding** and **heteroassociative sequence chains**: a single vector holds a
  sentence's role→filler structure (14+ arcs at 100%) and its word order (≈20-item replay > 92%).

**Diagnostic / inspection commands (callable for transparency):**
- **Attention loop** (`:think`): a surprise-directed reasoning trace (also a functional module, here
  exposed for inspection).
- `:why` (next-word rationale), `:mind` (last deliberation), `:workspace` (live module bids),
  `:spell` (letter-geometry round-trip), `:parse` (constituency parse), `:field`, `:dream`, `:stats`.

**Measured and rejected (kept as honest negative results):**
reservoir computing and a predictive-coding hierarchy (no gain over the order-1 baseline — the
category sequence is order-1 saturated); the POS-legality gate (redundant with n-gram fluency);
FlyHash and mean-centering read-outs (inert in a quasi-orthogonal space).

---

## 5. Quantified results

Acceptance & regression suite (`test.cmd`, 20 assertions, each vs a numeric threshold):

| Capability | Metric | Result |
|---|---|---|
| Algebra invariants | bind / permute / quasi-orthogonality / bundle | all hold |
| Associative memory | recall of 400 patterns @20% bit-noise | **100%** |
| Relational analogy | currency-of-country recovery (chance ~1/9) | **4/4** |
| Structure capacity | 12-arc role→filler recovery | **100%** |
| Sequence capacity | 16-step chain replay | **94%** |
| Symbol grounding | letter round-trip (no strings stored) | **10/10** |
| Compositional integers | Residue VSA exact recovery | **200/200** |
| Generalisation | held-out next-region vs majority baseline | **59.5% > 56.9%** |
| Few-shot learning | taught word grounds near concept vs control | related .57 > control .43 |
| Abstention | gibberish → abstain; known → answer | holds |
| Dialogue-act | question → non-echoing answer | holds |
| Parser / chunks | constituency parse; chunk induction | holds |
| Head-weighting A/B | parser-on vs off (distinct topic regions) | **6 > 5** |
| Global Workspace A/B | reply on-topic rate, functional on vs off | **26.8% > 21.7%** |
| Robustness | empty / gibberish / 500-word / numeric / punctuation | no crash |
| **Total** | | **20 / 20 pass** |

---

## 6. Honest limitations

- **Open-ended next-word fluency is intrinsically capped** (~10% top-1) on a small, archaic corpus for
  *any* n-gram-family, no-backprop model. This is data sparsity and language entropy, not a fixable
  defect. Captain is strong where high-dimensional geometry is strong — content-addressable memory,
  analogy, compositional structure, symbol grounding, calibrated abstention — and weak at fluent,
  long-range text generation. It is a different lineage from large language models, not a small one.
- Generated prose reads as locally coherent fragments, not paragraphs. The chunk and parser modules
  improve local phrase structure measurably but do not close that gap.

---

## 7. Build and run

```
allaboardcaptain          # start an interactive session with cap; say "byecap" to leave
test.cmd                  # run the 19-assertion acceptance suite (exits nonzero on any failure)
build.cmd                 # compile (uses the bundled JDK if present, else any system JDK 17+)
```

In-session commands: `:why :mind :think :parse :spell :field :dream :workspace :gen :stats`.

No installation, no network, no dependencies. A fresh clone compiles and runs with any JDK 17+.

---

## 8. Repository layout

- `src/com/geomind/hdc/` — core (`Hypervector`, `Hyperspace`, `ItemMemory`, `SemanticMemory`,
  `PropertyBasis`), modules (`HopfieldMemory`, `Homeostat`, `ResidueVSA`, `LetterGeometry`,
  `DialogueAct`, `Chunks`, `Parser`, `SparseDistributedMemory`, `TsetlinMachine`, `ResonatorNetwork`),
  the runtime (`Captain`, `Brain`, `SemanticReactor`), and per-module demos.
- `corpus/` — training text (public-domain works). Large/derived corpora are git-ignored and rebuilt.
- `*.cmd` — one launcher per module/demo, plus `allaboardcaptain`, `build`, `test`.
