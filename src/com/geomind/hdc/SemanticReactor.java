package com.geomind.hdc;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Constraint-satisfaction generation: the geometry sets the boundary, fluency picks inside it.
 *
 * <p>Three stages, honestly assigned to the tool that fits each:</p>
 * <ol>
 *   <li><b>Perception/Projection</b> &mdash; words carry learned context fingerprints
 *       ({@link SemanticMemory}); fingerprints are clustered into property <b>regions</b>
 *       ({@link PropertyBasis}). Each word lives in a region.</li>
 *   <li><b>Soft logic</b> &mdash; a region-transition model (which property follows which) acts as a
 *       calibrated prior. Language transitions are statistical, not crisp, so this is counts, not a
 *       crystal &mdash; the Tsetlin crystal is reserved for the hard, non-linear rules it actually
 *       wins on (proven in the grammar demo).</li>
 *   <li><b>Fluency</b> &mdash; a word trigram proposes candidates and provides local polish.</li>
 * </ol>
 *
 * <p>Each step blends: candidate score = trigram fluency + region-prior (logic) &minus; a
 * repetition penalty. The result is locally fluent, logically nudged, non-looping, and
 * <b>explainable</b> &mdash; every choice can name the region it satisfied.</p>
 */
public final class SemanticReactor {

    private final SemanticMemory sm;
    private PropertyBasis regions;
    private int K;
    private final Map<String, Integer> wordRegion = new HashMap<>();
    private final Map<Integer, List<String>> regionWords = new HashMap<>();

    private final Map<String, Map<String, Integer>> bigram = new HashMap<>();   // w1 -> next
    private final Map<String, Map<String, Integer>> trigram = new HashMap<>();  // "w2|w1" -> next
    private final Map<Integer, int[]> regionBi = new HashMap<>();               // r1 -> counts[K]
    private final Map<String, Hypervector> field = new HashMap<>();             // word -> fingerprint
    private final Map<String, int[]> learned = new HashMap<>();                 // OOV words learned live
    private int[] wake;                                                          // the field / "thick of now"
    private final Deque<String> recentEmitted = new ArrayDeque<>();              // cross-turn refractory: bigrams spoken lately
    private int[] regionFreq;
    private HopfieldMemory thoughtSpace;                                         // V2: attractors = region prototypes
    private double lastSurprise; private int lastIters = -1; private int lastSettledRegion = -1;
    private int lastPreSettleRegion = -1;                                        // field's region before settling (the discriminative one)
    private SyntaxMemory syntax;                                                 // grammar organ (POS-class legality), optional
    private boolean syntaxGate = true;                                           // toggle the POS-legality penalty (for A/B)
    private Chunks chunks;                                                        // chunk organ: emit recurring phrases intact (+6.4 attested-trigram)
    private Parser parser;                                                        // unsupervised parser: head/dep structure for the intent field
    private boolean useParserField = true;                                        // toggle structural head-weighting (for A/B)
    private boolean useWorkspace = true;                                          // GWT functional: winner re-weights generation
    private double wsAnchorScale = 1.0, wsFocusBoost = 0.3;                        // per-turn modulation set by the workspace winner
    private String lastBroadcast = "none";
    private DialogueAct.Act lastAct = DialogueAct.Act.STATEMENT;                 // dialogue-act organ: last input's act
    private int lastContentCount = 0;                                            // semantic-field organ: grounded content words last turn

    public SemanticReactor(SemanticMemory sm) { this.sm = sm; }

    public void build(List<String> tokens, double joinThreshold) {
        regions = new PropertyBasis(sm.dimension(), joinThreshold);
        for (String w : sm.vocabulary()) regions.observe(sm.fingerprint(w));
        regions.coalesce(0.60, 6); // sharpen: merge near-duplicate regions, fold singletons
        K = regions.size();
        for (String w : sm.vocabulary()) {
            int r = argmaxRegion(sm.fingerprint(w));
            wordRegion.put(w, r);
            regionWords.computeIfAbsent(r, k -> new ArrayList<>()).add(w);
            field.put(w, sm.fingerprint(w));
        }
        regionFreq = new int[K];

        for (int i = 0; i < tokens.size(); i++) {
            String w = tokens.get(i);
            Integer r = wordRegion.get(w);
            if (r != null) regionFreq[r]++;
            if (i >= 1) {
                bigram.computeIfAbsent(tokens.get(i - 1), k -> new HashMap<>()).merge(w, 1, Integer::sum);
                Integer r1 = wordRegion.get(tokens.get(i - 1));
                if (r != null && r1 != null) regionBi.computeIfAbsent(r1, k -> new int[K])[r]++;
            }
            if (i >= 2) {
                trigram.computeIfAbsent(tokens.get(i - 2) + "|" + tokens.get(i - 1),
                        k -> new HashMap<>()).merge(w, 1, Integer::sum);
            }
        }

        // V2 deliberation: region prototypes are the coherent "thoughts" the mind can settle into.
        // Size-inhibition: oversized hub regions get SHALLOW basins, so a surprisal-weighted field
        // can settle into specific topical valleys instead of the structural centre. (Pairs with the
        // surprisal field weighting in respond(): one makes the field topical, this clears the sink.)
        thoughtSpace = new HopfieldMemory(sm.dimension());
        for (int p = 0; p < K; p++) {
            int size = regionWords.getOrDefault(p, List.of()).size();
            thoughtSpace.store(regions.prototype(p), 1.0 / Math.sqrt(Math.max(1, size)));
        }

    }

    /** Human-readable trace of the last deliberation (what it settled on, how hard it thought). */
    public String deliberation() {
        if (lastSettledRegion < 0) return "(nothing settled yet -- say something first)";
        List<String> w = wordsIn(lastSettledRegion);
        String members = w.isEmpty() ? "(empty)" : String.join(", ", w.subList(0, Math.min(5, w.size())));
        return String.format("settled on region %d {%s} in %d iterations (surprise %.2f -- %s)",
                lastSettledRegion, members, lastIters, lastSurprise,
                lastSurprise > 0.45 ? "novel: deep deliberation" : "familiar: quick");
    }

    public int regionCount() { return K; }
    public List<String> wordsIn(int r) { return regionWords.getOrDefault(r, List.of()); }
    public int regionOf(String w) { return wordRegion.getOrDefault(w, -1); }

    /** Clear the leaky-integrator field ("thick of now"). Use between independent probes so one
     *  turn's residue doesn't contaminate the next (e.g. a topic battery on a shared reactor). */
    public void resetField() { wake = null; recentEmitted.clear(); }

    /** Diagnostics for the last deliberation (for test harnesses / the attention loop). */
    public double lastSurprise() { return lastSurprise; }
    public int lastIters() { return lastIters; }
    public int lastSettledRegion() { return lastSettledRegion; }
    public int lastPreSettleRegion() { return lastPreSettleRegion; }

    /** Attach the grammar organ (POS-class legality). Optional + costly to build, so the live Captain
     *  opts in via this call; demos skip it. Once attached, generation respects syntactic legality. */
    public void enableSyntax(List<String> tokens) { syntax = new SyntaxMemory(tokens, 20260526L); }
    public int syntaxClassCount() { return syntax == null ? 0 : syntax.classCount(); }
    public void setSyntaxGate(boolean on) { syntaxGate = on; }
    public void enableChunks(Chunks c) { chunks = c; }
    public int chunkCount() { return chunks == null ? 0 : chunks.size(); }
    public void enableParser(List<String> tokens) { parser = new Parser(tokens); }
    public boolean hasParser() { return parser != null; }
    public Parser.Tree parse(List<String> words) { return parser == null ? null : parser.parse(words); }
    public void setParserField(boolean on) { useParserField = on; }
    public String lastAct() { return lastAct.name(); }

    /** Geometric similarity of two concepts' (corpus or locally-learned) fingerprints, or -1 if either
     *  is unknown. Used to measure that the local Hebbian active-learner grounds a taught word. */
    public double conceptSimilarity(String a, String b) {
        Hypervector fa = fingerprintFor(a), fb = fingerprintFor(b);
        return (fa == null || fb == null) ? -1 : fa.similarity(fb);
    }

    /**
     * Organ 5/6 -- GLOBAL WORKSPACE (Baars/Dehaene). Each organ places a salience "bid" for control of
     * the turn; the highest bid is the coalition that "ignites" and is broadcast (the others are
     * suppressed). This doesn't predict better -- it makes the organs' competition explicit and lets
     * the dominant one steer, which is the integration/interpretability win. Returns the trace.
     */
    private static final String[] WS_NAMES = {"dialogue-act", "attention", "deliberation", "semantic-field", "grammar"};

    /** Compute the organ salience bids into {@code bids} and return the winning index (the coalition
     *  that ignites). Shared by the {@code :workspace} read-out and the functional modulation. */
    private int wsBids(double[] bids) {
        bids[0] = lastAct == DialogueAct.Act.QUESTION ? 0.90 : lastAct == DialogueAct.Act.GREETING ? 0.70 : 0.20;
        bids[1] = Math.min(1.0, lastSurprise * 2.0);              // surprise -> grounding/attention drive
        bids[2] = lastSettledRegion >= 0 ? 0.50 : 0.0;            // deliberation engaged
        bids[3] = Math.min(1.0, lastContentCount / 5.0);          // semantic field strength
        bids[4] = (parser != null || syntax != null) ? 0.40 : 0.0;
        int win = 0; for (int i = 1; i < bids.length; i++) if (bids[i] > bids[win]) win = i;
        return win;
    }

    /**
     * GLOBAL WORKSPACE (Baars/Dehaene), FUNCTIONAL. Each organ bids for control of the turn; the winning
     * coalition "ignites" and is broadcast, and that broadcast actually re-weights generation
     * ({@link #applyWorkspace}): a dialogue-act win commits harder to the answer topic, a semantic-field
     * win holds generation nearer the topical intent, an attention win holds near the grounded state.
     * The {@code :workspace} read-out reports the same bids for transparency.
     */
    public String workspace() {
        double[] bids = new double[5]; int win = wsBids(bids);
        StringBuilder sb = new StringBuilder("workspace bids:");
        for (int i = 0; i < WS_NAMES.length; i++) sb.append(String.format("  [%s %.2f]", WS_NAMES[i], bids[i]));
        return sb.append(String.format("%n   BROADCAST: %s wins -> steers this turn (functional)", WS_NAMES[win])).toString();
    }

    /** Apply the winning organ's broadcast as per-turn generation modulation. */
    private void applyWorkspace() {
        wsAnchorScale = 1.0; wsFocusBoost = 0.3;                   // defaults (= workspace off)
        if (!useWorkspace) { lastBroadcast = "off"; return; }
        double[] bids = new double[5]; int win = wsBids(bids);
        switch (win) {
            case 0 -> wsFocusBoost = 0.6;   // dialogue-act: commit harder to the answer's topic region
            case 1 -> wsAnchorScale = 1.4;  // attention/surprise: hold near the grounded intent
            case 3 -> wsAnchorScale = 1.6;  // semantic-field: stay near the topical intent
            default -> { /* deliberation / grammar: defaults */ }
        }
        lastBroadcast = WS_NAMES[win];
    }

    public void setUseWorkspace(boolean on) { useWorkspace = on; if (!on) { wsAnchorScale = 1.0; wsFocusBoost = 0.3; } }
    public String lastBroadcast() { return lastBroadcast; }

    /**
     * Dreaming / consolidation: fold fragmented regions (fewer than {@code minMembers} words) into
     * their nearest coherent neighbour, then rebuild the transition statistics. This is the offline
     * pass that sharpens the map &mdash; replay-style cleanup, no new data. Returns regions before
     * and the count of substantive regions after.
     */
    public int[] consolidate(int minMembers) {
        int before = K;
        List<Integer> big = new ArrayList<>();
        for (int r = 0; r < K; r++) if (regionWords.getOrDefault(r, List.of()).size() >= minMembers) big.add(r);
        if (big.isEmpty()) return new int[]{before, before};

        int[] remap = new int[K];
        for (int r = 0; r < K; r++) {
            if (regionWords.getOrDefault(r, List.of()).size() >= minMembers) { remap[r] = r; continue; }
            int nearest = big.get(0); double bestSim = Double.NEGATIVE_INFINITY;
            for (int b : big) {
                double s = regions.prototype(r).similarity(regions.prototype(b));
                if (s > bestSim) { bestSim = s; nearest = b; }
            }
            remap[r] = nearest;
        }

        Map<String, Integer> newWordRegion = new HashMap<>();
        for (Map.Entry<String, Integer> e : wordRegion.entrySet()) newWordRegion.put(e.getKey(), remap[e.getValue()]);
        wordRegion.clear(); wordRegion.putAll(newWordRegion);
        regionWords.clear();
        for (Map.Entry<String, Integer> e : wordRegion.entrySet())
            regionWords.computeIfAbsent(e.getValue(), k -> new ArrayList<>()).add(e.getKey());

        int[] newFreq = new int[K];
        for (int r = 0; r < K; r++) newFreq[remap[r]] += regionFreq[r];
        regionFreq = newFreq;
        Map<Integer, int[]> newBi = new HashMap<>();
        for (Map.Entry<Integer, int[]> e : regionBi.entrySet()) {
            int[] dst = newBi.computeIfAbsent(remap[e.getKey()], k -> new int[K]);
            int[] src = e.getValue();
            for (int r = 0; r < K; r++) dst[remap[r]] += src[r];
        }
        regionBi.clear(); regionBi.putAll(newBi);
        return new int[]{before, big.size()};
    }

    /** Generate a continuation of the seed (no input grounding). */
    public String generate(List<String> seed, int n) {
        return roll(new ArrayList<>(seed), n, java.util.Set.of(), java.util.Set.of(), null);
    }

    /**
     * Respond to an input, grounded in it. First Captain LEARNS any unknown words from their
     * neighbours (Active Learner / transient clusters), so even a word it had never seen can steer
     * the reply once you've used it in context. Known + freshly-learned content words define a focus
     * (expanded by Attention) and a topic <b>anchor</b> vector; generation is seeded from the topic
     * and, at <i>every</i> step, biased toward the anchor (Recursive Conductor) so it does not drift.
     */
    public String respond(List<String> input, int n) {
        learn(input); // active learning: unknown words pick up geometry from their neighbours

        List<String> content = new ArrayList<>();
        for (String w : input) if (regionFor(w) >= 0) content.add(w);
        if (content.isEmpty()) return null;          // nothing known/learned to ground on -> abstain
        lastContentCount = content.size();
        // THE FIELD ("thick of now"): a leaky integrator. Decay the wake (w -= w>>1, one shift), then
        // drop this turn's concepts in. sign(wake) is the live field vector -- recent turns linger and
        // interfere, so the reply carries the CURRENT of the conversation, not just the last line.
        if (wake == null) wake = new int[sm.dimension()];
        for (int b = 0; b < wake.length; b++) wake[b] -= wake[b] >> 1;          // decay toward zero
        // STRUCTURAL head-weighting: parse the input and boost the syntactic HEAD words (the ones that
        // govern the most dependents), so the intent points at the head of the utterance, not a flat bag.
        java.util.Map<String, Integer> headBoost = new HashMap<>();
        if (useParserField && parser != null && content.size() >= 2) {
            for (Parser.Arc a : parser.parse(content).arcs()) headBoost.merge(a.head(), 1, Integer::sum);
        }
        for (String w : content) {
            Hypervector f = fingerprintFor(w);
            if (f == null) continue;
            // SURPRISAL weighting: rare/topical words (knights, soul) get mass; common glue (the, and)
            // loses gravitational pull -- so the field points at the TOPIC, not the structural centre.
            int wt = (int) Math.max(1, Math.round(30.0 / Math.sqrt(sm.frequency(w) + 1.0)));
            wt *= (1 + headBoost.getOrDefault(w, 0));                            // structural head emphasis
            for (int b = 0; b < wake.length; b++) wake[b] += f.getBit(b) ? wt : -wt;
        }
        Hypervector fieldVec = signOf(wake);
        Hypervector preSettleVec = fieldVec;          // the DISCRIMINATIVE intent (anchor generation here)
        lastPreSettleRegion = argmaxRegion(fieldVec); // where the field points BEFORE the Hopfield settle

        // V2 DELIBERATION: settle the turbulent field into a coherent attractor BEFORE speaking.
        // Surprise (novelty vs known regions) modulates how long it thinks -- more surprise, deeper
        // settling. This is the step that turns reaction into a decided intent and kills token drift.
        if (thoughtSpace != null && thoughtSpace.size() > 0) {
            List<Hypervector> protos = new ArrayList<>();
            for (int p = 0; p < K; p++) protos.add(regions.prototype(p));
            lastSurprise = Homeostat.surprise(fieldVec, protos);
            int iters = 4 + (int) Math.round(lastSurprise * 40); // ~4 (familiar) .. ~24 (very novel)
            HopfieldMemory.Settled s = thoughtSpace.settle(fieldVec, iters);
            fieldVec = s.state();                 // generate against the SETTLED intent
            lastIters = s.iterations();
            lastSettledRegion = argmaxRegion(fieldVec);
        }

        java.util.Set<Integer> focus = new java.util.HashSet<>();
        for (String w : content) focus.add(regionFor(w));
        // Commit to the PRE-settle region: the diagnostic showed the Hopfield settle OVER-collapses
        // distinct topical fields into the central grab-bag (pre-settle 5/8 distinct -> post 3/8), so
        // the discriminative topic identity lives in the field BEFORE deliberation homogenizes it.
        // (The settled vector still seeds generation for denoising; it just no longer picks the topic.)
        if (lastPreSettleRegion >= 0) focus.add(lastPreSettleRegion);
        // non-local bridging: concepts that resonate with the whole FIELD (not just this line) light up
        for (Attention.Hit h : Attention.topK(fieldVec, field, 8)) {
            Integer r = wordRegion.get(h.name());
            if (r != null) focus.add(r);
        }
        // DIALOGUE-ACT ORGAN: a question should be ANSWERED, not echoed. Seed an answer around the
        // asked-about TOPIC (drop the interrogative scaffolding), so "what is the soul" replies on
        // "soul" as a declarative instead of parroting "what is the...". The reply thus realizes the
        // complementary act (the question->answer adjacency pair) rather than continuing the question.
        DialogueAct.Act act = DialogueAct.classify(input);
        List<String> seedPool = content;
        if (act == DialogueAct.Act.QUESTION) {
            List<String> topical = new ArrayList<>();
            for (String w : content) if (!DialogueAct.isScaffold(w)) topical.add(w);
            if (!topical.isEmpty()) {
                // prefer the rarest (most topical) word as the subject of the answer
                topical.sort((x, y) -> Integer.compare(sm.frequency(x), sm.frequency(y)));
                seedPool = topical;
            }
        }
        lastAct = act;
        // GLOBAL WORKSPACE (functional): the winning organ's broadcast re-weights this turn's generation.
        applyWorkspace();
        String w1 = seedPool.get(seedPool.size() - 1);
        String w2 = seedPool.size() >= 2 ? seedPool.get(seedPool.size() - 2) : "the";
        // only words taught this turn (present in input and learned, not from the corpus) may surface
        java.util.Set<String> active = new java.util.HashSet<>();
        for (String w : input) if (!wordRegion.containsKey(w) && learned.containsKey(w)) active.add(w);
        // Anchor generation on the PRE-settle (discriminative) intent, not the hub-collapsed settled
        // vector -- the anchor is the strongest term in choose(), so anchoring on the sink WAS the sink.
        return roll(new ArrayList<>(List.of(w2, w1)), n, active, focus, preSettleVec);
    }

    /** One step in a train of thought: where it settled, how surprised it was, and what it did next. */
    public record Thought(int region, double surprise, int iters, List<String> words, String move) {}

    /**
     * The attention control loop: surprise doesn't just deepen deliberation, it <b>directs what to
     * think about next</b>. Starting from a seed, the mind settles into a region, then chooses its next
     * probe by its own surprise:
     * <ul>
     *   <li><b>high surprise</b> (confused, far from any known thought) &rarr; <i>GROUND</i>: jump to the
     *       prototype of the region nearest the current field, pulling toward sense.</li>
     *   <li><b>middling surprise</b> (engaged) &rarr; <i>ASSOCIATE</i>: follow the strongest learned
     *       region&rarr;region transition, drifting to the next related idea.</li>
     *   <li><b>low surprise</b> (settled/familiar) &rarr; <i>STOP</i>: the thought has crystallized.</li>
     * </ul>
     * The result is a self-directed chain of regions &mdash; a train of thought, not a single reaction.
     */
    public List<Thought> think(List<String> seed, int maxSteps) {
        List<Thought> trace = new ArrayList<>();
        if (regions == null || thoughtSpace == null || K == 0) return trace;

        int[] w = new int[sm.dimension()];
        for (String word : seed) {
            Hypervector f = fingerprintFor(word);
            if (f == null) continue;
            int wt = (int) Math.max(1, Math.round(30.0 / Math.sqrt(sm.frequency(word) + 1.0)));
            for (int b = 0; b < w.length; b++) w[b] += f.getBit(b) ? wt : -wt;
        }
        Hypervector field = signOf(w);

        List<Hypervector> protos = new ArrayList<>();
        for (int p = 0; p < K; p++) protos.add(regions.prototype(p));
        java.util.Set<Integer> visited = new java.util.HashSet<>();

        for (int step = 0; step < maxSteps; step++) {
            double surprise = Homeostat.surprise(field, protos);
            int iters = 4 + (int) Math.round(surprise * 40);
            HopfieldMemory.Settled s = thoughtSpace.settle(field, iters);
            int reg = argmaxRegion(s.state());
            List<String> ws = wordsIn(reg);
            List<String> top = ws.isEmpty() ? List.of() : new ArrayList<>(ws.subList(0, Math.min(5, ws.size())));
            visited.add(reg);

            String move;
            Hypervector next;
            if (surprise < 0.30) {
                trace.add(new Thought(reg, surprise, s.iterations(), top, "STOP (settled)"));
                break;
            } else if (surprise > 0.45) {
                // GROUND: pull toward the nearest *known* region to make sense of the confusion.
                int near = argmaxRegion(field);
                move = "GROUND -> r" + near;
                next = regions.prototype(near);
            } else {
                // ASSOCIATE: follow the strongest learned transition to an unvisited region.
                int assoc = strongestTransition(reg, visited);
                if (assoc < 0) { trace.add(new Thought(reg, surprise, s.iterations(), top, "STOP (no new link)")); break; }
                move = "ASSOCIATE -> r" + assoc;
                next = regions.prototype(assoc);
            }
            trace.add(new Thought(reg, surprise, s.iterations(), top, move));
            field = next;
        }
        return trace;
    }

    /** Strongest learned region-&gt;region successor that hasn't been visited yet, or -1. */
    private int strongestTransition(int from, java.util.Set<Integer> visited) {
        int[] trans = regionBi.get(from);
        if (trans == null) return -1;
        int best = -1, bestCount = 0;
        for (int r = 0; r < trans.length; r++) {
            if (r == from || visited.contains(r)) continue;
            if (trans[r] > bestCount) { bestCount = trans[r]; best = r; }
        }
        return best;
    }

    /**
     * What CONCEPTS the conversational field is resonating with (the non-local bridge). Common glue
     * words are skipped from the readout only -- they're geometrically central so they'd always win,
     * but they aren't concepts. The geometry itself is untouched.
     */
    public java.util.List<String> fieldResonance(int k) {
        if (wake == null) return java.util.List.of();
        Hypervector fieldVec = signOf(wake);
        java.util.List<String> out = new ArrayList<>();
        for (Attention.Hit h : Attention.topK(fieldVec, field, 80)) {
            if (sm.frequency(h.name()) > 120) continue; // skip function/common words in the readout
            out.add(h.name());
            if (out.size() >= k) break;
        }
        return out;
    }

    private String roll(List<String> out, int n, java.util.Set<String> activeLearned,
                        java.util.Set<Integer> focus, Hypervector anchor) {
        int start = out.size();
        Deque<String> recent = new ArrayDeque<>();
        java.util.Set<String> usedBigrams = new java.util.HashSet<>();
        java.util.Set<String> spentLearned = new java.util.HashSet<>(); // emit a learned word at most once
        java.util.Set<String> usedChunks = new java.util.HashSet<>();   // emit each learned phrase at most once/turn
        for (int step = 0; step < n; step++) {
            String w1 = out.get(out.size() - 1);
            String w2 = out.size() >= 2 ? out.get(out.size() - 2) : w1;
            String next = choose(w2, w1, recent, usedBigrams, spentLearned, activeLearned, focus, anchor);
            if (next == null) break;
            out.add(next);
            usedBigrams.add(w1 + "|" + next);
            recentEmitted.addLast(w1 + "|" + next);                 // cross-turn refractory memory
            if (recentEmitted.size() > 40) recentEmitted.removeFirst();
            if (learned.containsKey(next)) spentLearned.add(next);
            recent.addLast(next);
            if (recent.size() > 8) recent.removeFirst();   // wider window than before

            // CHUNK ORGAN: if the word the generator just chose STARTS a learned phrase, finish the
            // phrase intact (once). This rides on the normal choice (so it stays on-topic) and emits
            // real multi-word units -- measured +6.4 attested-trigram vs word-by-word.
            if (chunks != null && step < n - 1) {
                String[] ch = chunks.chunkAt(next);
                if (ch != null && !usedChunks.contains(next)) {
                    usedChunks.add(next);
                    for (int k = 1; k < ch.length && out.size() < start + n; k++) {
                        out.add(ch[k]);
                        recent.addLast(ch[k]); if (recent.size() > 8) recent.removeFirst();
                    }
                }
            }
        }
        return String.join(" ", out.subList(focus.isEmpty() && anchor == null ? start : 0, out.size()));
    }

    /** Active Learner: an unknown word inherits a fingerprint from its (known/learned) neighbours. */
    private void learn(List<String> input) {
        for (int i = 0; i < input.size(); i++) {
            String t = input.get(i);
            if (wordRegion.containsKey(t)) continue;            // already known from the corpus
            List<Hypervector> nb = new ArrayList<>();
            for (int o = -2; o <= 2; o++) {
                if (o == 0) continue;
                int j = i + o;
                if (j < 0 || j >= input.size()) continue;
                Hypervector f = fingerprintFor(input.get(j));
                if (f != null) nb.add(f);
            }
            if (nb.isEmpty()) continue;
            Hypervector ctx = nb.size() == 1 ? nb.get(0) : Hypervector.bundle(nb.toArray(new Hypervector[0]));
            int[] tal = learned.computeIfAbsent(t, k -> new int[sm.dimension()]);
            for (int b = 0; b < sm.dimension(); b++) tal[b] += ctx.getBit(b) ? 1 : -1;
        }
    }

    public int learnedCount() { return learned.size(); }

    /**
     * Persist the learned (conversation-taught) structure so it survives a restart. We don't store
     * "memory" elsewhere -- we serialize the geometric structure that IS the memory and rebuild it.
     */
    public void saveLearned(java.nio.file.Path file) {
        try (java.io.DataOutputStream o = new java.io.DataOutputStream(
                new java.io.BufferedOutputStream(java.nio.file.Files.newOutputStream(file)))) {
            o.writeInt(sm.dimension());
            o.writeInt(learned.size());
            for (Map.Entry<String, int[]> e : learned.entrySet()) {
                o.writeUTF(e.getKey());
                for (int v : e.getValue()) o.writeInt(v);
            }
        } catch (java.io.IOException ignored) { }
    }

    public void loadLearned(java.nio.file.Path file) {
        if (!java.nio.file.Files.exists(file)) return;
        try (java.io.DataInputStream in = new java.io.DataInputStream(
                new java.io.BufferedInputStream(java.nio.file.Files.newInputStream(file)))) {
            int d = in.readInt();
            if (d != sm.dimension()) return;
            int n = in.readInt();
            for (int i = 0; i < n; i++) {
                String w = in.readUTF();
                int[] t = new int[d];
                for (int b = 0; b < d; b++) t[b] = in.readInt();
                learned.put(w, t);
            }
        } catch (java.io.IOException ignored) { }
    }

    private Hypervector fingerprintFor(String w) {
        Hypervector f = field.get(w);
        if (f != null) return f;
        int[] t = learned.get(w);
        return t == null ? null : signOf(t);
    }

    private int regionFor(String w) {
        Integer r = wordRegion.get(w);
        if (r != null) return r;
        Hypervector f = fingerprintFor(w);
        return f == null ? -1 : argmaxRegion(f);
    }

    private Hypervector signOf(int[] t) {
        long[] w = new long[sm.dimension() / 64];
        for (int i = 0; i < t.length; i++) if (t[i] >= 0) w[i >>> 6] |= (1L << (i & 63));
        return Hypervector.of(sm.dimension(), w);
    }

    private Hypervector bundleFingerprints(List<String> words) {
        List<Hypervector> fps = new ArrayList<>();
        for (String w : words) { Hypervector f = fingerprintFor(w); if (f != null) fps.add(f); }
        if (fps.isEmpty()) return null;
        return fps.size() == 1 ? fps.get(0) : Hypervector.bundle(fps.toArray(new Hypervector[0]));
    }

    /** Why the next word: the fluency candidates, the expected region, and the winner. */
    public String explain(String w2, String w1) {
        Map<String, Integer> cand = candidates(w2, w1);
        int[] prior = regionPrior(w2, w1);
        int expect = argmax(prior);
        List<String> region = wordsIn(expect);
        String members = region.isEmpty() ? "(none)" :
                String.join(", ", region.subList(0, Math.min(6, region.size())));
        String pick = choose(w2, w1, new ArrayDeque<>(), new java.util.HashSet<>(), new java.util.HashSet<>(), new java.util.HashSet<>(), java.util.Set.of(), null);
        return String.format("after '%s %s': %d fluent options; logic expects region %d {%s}; chose '%s' (region %d)",
                w2, w1, cand.size(), expect, members, pick, regionOf(pick));
    }

    /** Held-out: predict the next region from the previous one. top-1, top-3, and majority baseline. */
    public double[] evaluate(List<String> tokens) {
        int top1 = 0, top3 = 0, base = 0, total = 0;
        int majority = argmax(regionFreq);
        for (int i = 1; i < tokens.size(); i++) {
            Integer r = wordRegion.get(tokens.get(i));
            Integer r1 = wordRegion.get(tokens.get(i - 1));
            if (r == null || r1 == null) continue;
            int[] dist = regionBi.getOrDefault(r1, new int[K]);
            int pred = argmax(dist);
            int[] top = top3(dist);
            if (pred == r) top1++;
            if (top[0] == r || top[1] == r || top[2] == r) top3++;
            if (majority == r) base++;
            total++;
        }
        return new double[]{ frac(top1, total), frac(top3, total), frac(base, total) };
    }

    // ----- internals -------------------------------------------------------------------------

    private String choose(String w2, String w1, Deque<String> recent, java.util.Set<String> usedBigrams,
                          java.util.Set<String> spentLearned, java.util.Set<String> activeLearned,
                          java.util.Set<Integer> focus, Hypervector anchor) {
        Map<String, Integer> cand = new HashMap<>(candidates(w2, w1));
        // only learned words actually mentioned THIS turn may be spoken (each at most once)
        for (String lw : activeLearned)
            if (!cand.containsKey(lw) && !spentLearned.contains(lw)) cand.put(lw, 2);
        if (cand.isEmpty()) return null;

        int[] prior = regionPrior(w2, w1);
        int maxPrior = 1; for (int v : prior) maxPrior = Math.max(maxPrior, v);
        int rPrev = regionFor(w1);
        int[] legalFrom = (rPrev >= 0) ? regionBi.get(rPrev) : null; // CCG-lite: attested successors

        // INVERSE-PROBABILITY FLUENCY (Zhang et al. 2021): a continuation's weight is its context count
        // divided by sqrt(global frequency) -- so a word that is merely globally common (the worn
        // "warriors/warden" corpus groove) is docked, while a word SPECIFICALLY predicted by this
        // context survives. This is what stops the medieval groove from winning every roll.
        Map<String, Double> wflu = new HashMap<>();
        double maxFlu = 1e-9;
        for (Map.Entry<String, Integer> e : cand.entrySet()) {
            double v = e.getValue() / Math.sqrt(sm.frequency(e.getKey()) + 1.0);
            wflu.put(e.getKey(), v);
            if (v > maxFlu) maxFlu = v;
        }

        // recent fingerprints, for the geometric degeneration penalty (contrastive search, Su 2022)
        List<Hypervector> recentFps = new ArrayList<>();
        for (String rw : recent) { Hypervector rf = fingerprintFor(rw); if (rf != null) recentFps.add(rf); }

        String best = null; double bestScore = Double.NEGATIVE_INFINITY;
        for (Map.Entry<String, Integer> e : cand.entrySet()) {
            String c = e.getKey();
            double fluency = wflu.get(c) / maxFlu;                       // normalized [0,1], inverse-prob
            int r = regionFor(c);
            double logic = (r >= 0) ? (double) prior[r] / maxPrior : 0;  // normalized [0,1]
            Hypervector f = fingerprintFor(c);
            double anchorTerm = 0;
            if (anchor != null && f != null) anchorTerm = clamp01((f.similarity(anchor) - 0.5) / 0.25);
            double score = 1.0 * fluency + (1.3 * wsAnchorScale) * anchorTerm + 0.4 * logic;
            if (!focus.isEmpty() && r >= 0 && focus.contains(r)) score += wsFocusBoost;
            // CCG-lite: gently penalize a category transition the corpus never attested (soft, no funnel)
            if (legalFrom != null && r >= 0 && legalFrom[r] == 0) score -= 0.8;
            // GRAMMAR ORGAN: penalize a part-of-speech transition the corpus never attested. Syntax is a
            // constraint, not a predictor (held-out: true next-class in top-3 ~60%), so this is a soft
            // legality gate that prunes ungrammatical continuations without dictating the choice.
            if (syntaxGate && syntax != null && !syntax.legalNext(w1, c)) score -= 0.7;
            // GEOMETRIC DEGENERATION PENALTY (SimCTG): dock a candidate by how close it sits, in HDC
            // space, to anything said recently -- catches near-synonym grooves, not just exact repeats.
            if (f != null && !recentFps.isEmpty()) {
                double maxSim = 0;
                for (Hypervector rf : recentFps) maxSim = Math.max(maxSim, f.similarity(rf));
                score -= 1.5 * clamp01((maxSim - 0.5) / 0.25);
            }
            if (recent.contains(c)) score -= 3.0;                        // word-level anti-repeat (exact)
            if (usedBigrams.contains(w1 + "|" + c)) score -= 4.0;        // multi-word anti-repeat (this turn)
            if (recentEmitted.contains(w1 + "|" + c)) score -= 2.5;      // cross-turn refractory
            if (score > bestScore) { bestScore = score; best = c; }
        }
        return best;
    }

    private boolean relevant(String lw, java.util.Set<Integer> focus, Hypervector anchor) {
        Hypervector f = fingerprintFor(lw);
        if (f == null) return false;
        if (anchor != null && f.similarity(anchor) > 0.55) return true;
        return focus.contains(argmaxRegion(f));
    }

    private static double clamp01(double x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }

    /** Fluency proposal: trigram, backing off to bigram, then to the commonest words. */
    private Map<String, Integer> candidates(String w2, String w1) {
        Map<String, Integer> tri = trigram.get(w2 + "|" + w1);
        if (tri != null && !tri.isEmpty()) return tri;
        Map<String, Integer> bi = bigram.get(w1);
        if (bi != null && !bi.isEmpty()) return bi;
        Map<String, Integer> any = new HashMap<>();
        int seen = 0;
        for (String w : sm.vocabulary()) { any.put(w, sm.frequency(w)); if (++seen >= 50) break; }
        return any;
    }

    private int[] regionPrior(String w2, String w1) {
        Integer r1 = wordRegion.get(w1);
        if (r1 != null && regionBi.containsKey(r1)) return regionBi.get(r1);
        return regionFreq != null ? regionFreq : new int[K];
    }

    private int argmaxRegion(Hypervector v) {
        int best = 0; double bestSim = Double.NEGATIVE_INFINITY;
        for (int p = 0; p < regions.size(); p++) {
            double s = v.similarity(regions.prototype(p));
            if (s > bestSim) { bestSim = s; best = p; }
        }
        return best;
    }


    private static int argmax(int[] a) {
        int best = 0; for (int i = 1; i < a.length; i++) if (a[i] > a[best]) best = i; return best;
    }

    private static int[] top3(int[] a) {
        int a0 = -1, a1 = -1, a2 = -1;
        for (int i = 0; i < a.length; i++) {
            if (a0 < 0 || a[i] > a[a0]) { a2 = a1; a1 = a0; a0 = i; }
            else if (a1 < 0 || a[i] > a[a1]) { a2 = a1; a1 = i; }
            else if (a2 < 0 || a[i] > a[a2]) { a2 = i; }
        }
        return new int[]{ a0, a1 < 0 ? a0 : a1, a2 < 0 ? a0 : a2 };
    }

    private static double frac(int n, int d) { return d == 0 ? 0 : (double) n / d; }
}
