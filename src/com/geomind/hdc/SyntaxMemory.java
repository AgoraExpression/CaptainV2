package com.geomind.hdc;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * The grammar organ (the HOW axis, distinct from {@link SemanticMemory}'s WHAT). A word's syntactic
 * identity is its <b>immediate-neighbour frame</b>: what tends to sit one slot left and one slot right.
 * Encoded in VSA as a bundle of {@code ρ⁻¹(id[left])} and {@code ρ¹(id[right])} over every occurrence,
 * then made <b>contrastive</b> (the shared common frame subtracted) so that noun-frames separate from
 * verb-frames instead of collapsing. Clustering those frames yields interpretable part-of-speech
 * classes (past participles, infinitives, proper names, archaic verbs all emerge cleanly).
 *
 * <p><b>Measured role (held-out):</b> class n-grams do NOT predict the next class (top-1 ≈ majority),
 * but the true next class sits in the top-3 ~60% of the time (vs ~1.6% random). So syntax is a
 * <i>constraint</i>, not a predictor: it narrows the legal next parts-of-speech. {@link #legalNext}
 * exposes exactly that, for the generator to respect.</p>
 */
public final class SyntaxMemory {

    private final Map<String, Integer> wordClass = new HashMap<>();
    private final Map<Long, Integer> classBigram = new HashMap<>(); // (prevClass*C + nextClass) -> count
    private final int K;         // number of syntactic classes
    private final int OOV;       // index for unmodelled (rare) words
    private final int C;         // K + 1

    public SyntaxMemory(List<String> tokens, long seed) {
        int dim = Hyperspace.DEFAULT_DIMENSION;
        Hyperspace space = new Hyperspace(dim, seed);

        Map<String, Integer> freq = new HashMap<>();
        for (String w : tokens) freq.merge(w, 1, Integer::sum);

        Map<String, Hypervector> id = new HashMap<>();
        Map<String, Hypervector> idLeft = new HashMap<>();
        Map<String, Hypervector> idRight = new HashMap<>();
        java.util.function.Function<String, Hypervector> atom = w -> id.computeIfAbsent(w, k -> space.atom());

        int minFreq = 3;
        Map<String, int[]> syn = new HashMap<>();
        Map<String, Integer> occ = new HashMap<>();
        int n = tokens.size();
        for (int i = 0; i < n; i++) {
            String w = tokens.get(i);
            if (freq.get(w) < minFreq) continue;
            int[] tal = syn.computeIfAbsent(w, k -> new int[dim]);
            int added = 0;
            if (i > 0) {
                String l = tokens.get(i - 1);
                Hypervector lp = idLeft.computeIfAbsent(l, k -> atom.apply(l).permute(-1));
                for (int b = 0; b < dim; b++) tal[b] += lp.getBit(b) ? 1 : -1;
                added++;
            }
            if (i < n - 1) {
                String r = tokens.get(i + 1);
                Hypervector rp = idRight.computeIfAbsent(r, k -> atom.apply(r).permute(1));
                for (int b = 0; b < dim; b++) tal[b] += rp.getBit(b) ? 1 : -1;
                added++;
            }
            occ.merge(w, added, Integer::sum);
        }

        // contrastive: subtract the global mean frame so distinctive (POS-defining) frames survive
        double[] mean = new double[dim];
        int numWords = Math.max(1, syn.size());
        for (Map.Entry<String, int[]> e : syn.entrySet()) {
            int o = Math.max(1, occ.get(e.getKey())); int[] t = e.getValue();
            for (int b = 0; b < dim; b++) mean[b] += (double) t[b] / o;
        }
        for (int b = 0; b < dim; b++) mean[b] /= numWords;

        PropertyBasis classes = new PropertyBasis(dim, 0.58);
        Map<String, Hypervector> fp = new HashMap<>();
        for (Map.Entry<String, int[]> e : syn.entrySet()) {
            int o = Math.max(1, occ.get(e.getKey())); int[] t = e.getValue();
            long[] wbits = new long[dim / 64];
            for (int b = 0; b < dim; b++) if ((double) t[b] / o - mean[b] >= 0) wbits[b >>> 6] |= (1L << (b & 63));
            Hypervector v = Hypervector.of(dim, wbits);
            fp.put(e.getKey(), v);
            classes.observe(v);
        }
        classes.coalesce(0.92, 2);
        this.K = classes.size();
        this.OOV = K;
        this.C = K + 1;
        for (Map.Entry<String, Hypervector> e : fp.entrySet()) {
            int best = 0; double bs = Double.NEGATIVE_INFINITY;
            for (int p = 0; p < K; p++) { double s = e.getValue().similarity(classes.prototype(p)); if (s > bs) { bs = s; best = p; } }
            wordClass.put(e.getKey(), best);
        }

        // class-transition counts (the legality model)
        for (int i = 1; i < n; i++) {
            int a = classOf(tokens.get(i - 1)), b = classOf(tokens.get(i));
            classBigram.merge((long) a * C + b, 1, Integer::sum);
        }
    }

    public int classCount() { return K; }
    public int classOf(String w) { return wordClass.getOrDefault(w, OOV); }

    /** How attested is the class transition prev-&gt;next (0 = never seen in the corpus). */
    public int transitionCount(String prev, String next) {
        return classBigram.getOrDefault((long) classOf(prev) * C + classOf(next), 0);
    }

    /** Was the part-of-speech transition prev-&gt;next ever attested? (the soft legality gate) */
    public boolean legalNext(String prev, String next) {
        return classOf(prev) == OOV || classOf(next) == OOV || transitionCount(prev, next) > 0;
    }
}
