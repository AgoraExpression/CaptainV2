package com.geomind.hdc;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Distributional property learning &mdash; the foundation that makes the property basis <i>real</i>
 * rather than planted. A word's meaning is not in its (random) identity atom; it is in the company
 * it keeps. As text streams, each word accumulates a <b>context fingerprint</b>: the
 * permutation-stamped bundle of its neighbours. Words used in similar contexts end up with similar
 * fingerprints, so geometry emerges from usage (Firth's distributional hypothesis, done in discrete
 * binary HDC with no gradients).
 *
 * <p>Position is stamped with the permutation operator &rho;, so "the X" and "X the" contribute
 * differently &mdash; the fingerprint encodes not just <i>who</i> a word appears with but <i>where</i>.
 */
public final class SemanticMemory {

    private final int dimension;
    private final int window;
    private final Lexicon lex;
    private final Map<String, Integer> freq = new HashMap<>();
    private final Map<String, Integer> votes = new HashMap<>();      // context events per kept word
    private final Map<String, int[]> tally = new HashMap<>();       // kept words -> context votes
    private final Map<String, Hypervector> fingerprint = new HashMap<>();

    public SemanticMemory(int dimension, long seed, int window) {
        this.dimension = dimension;
        this.window = window;
        this.lex = new Lexicon(new Hyperspace(dimension, seed));
    }

    /** Learn fingerprints for every word seen at least {@code minFreq} times. */
    public void train(List<String> tokens, int minFreq) {
        for (String t : tokens) freq.merge(t, 1, Integer::sum);
        for (Map.Entry<String, Integer> e : freq.entrySet())
            if (e.getValue() >= minFreq) tally.put(e.getKey(), new int[dimension]);

        int n = tokens.size();
        for (int i = 0; i < n; i++) {
            int[] acc = tally.get(tokens.get(i));
            if (acc == null) continue;                       // centre word not kept
            for (int o = -window; o <= window; o++) {
                if (o == 0) continue;
                int j = i + o;
                if (j < 0 || j >= n) continue;
                Hypervector nb = lex.encode(tokens.get(j)).permute(o); // rho^offset stamps position
                for (int b = 0; b < dimension; b++) acc[b] += nb.getBit(b) ? 1 : -1;
                votes.merge(tokens.get(i), 1, Integer::sum);  // count context events for normalization
            }
        }
        computeContrastiveFingerprints();
    }

    /**
     * CONTRASTIVE fingerprints: define each word by where it DEVIATES from the average word, not by
     * the context-noise everything shares (every word co-occurs with "the/and/of"). Each tally is
     * first normalized by its vote count (removing raw frequency), the global mean is subtracted,
     * and the residual is signed. Pure integer fixed-point. This is what stops clusters being
     * grab-bags of common-occurrence noise and forces them to organize by meaning.
     */
    private void computeContrastiveFingerprints() {
        final long SCALE = 1024;
        int W = tally.size();
        if (W == 0) return;
        long[] mean = new long[dimension];
        for (Map.Entry<String, int[]> e : tally.entrySet()) {
            int cv = Math.max(1, votes.getOrDefault(e.getKey(), 1));
            int[] t = e.getValue();
            for (int b = 0; b < dimension; b++) mean[b] += (long) t[b] * SCALE / cv;
        }
        for (int b = 0; b < dimension; b++) mean[b] /= W;
        for (Map.Entry<String, int[]> e : tally.entrySet()) {
            int cv = Math.max(1, votes.getOrDefault(e.getKey(), 1));
            int[] t = e.getValue();
            long[] w = new long[dimension / 64];
            for (int b = 0; b < dimension; b++) {
                long norm = (long) t[b] * SCALE / cv;
                if (norm - mean[b] >= 0) w[b >>> 6] |= (1L << (b & 63));
            }
            fingerprint.put(e.getKey(), Hypervector.of(dimension, w));
        }
    }

    public Hypervector fingerprint(String word) { return fingerprint.get(word); }

    public int[] tally(String word) { return tally.get(word); }

    public Set<String> vocabulary() { return fingerprint.keySet(); }

    public int frequency(String word) { return freq.getOrDefault(word, 0); }

    public int dimension() { return dimension; }

    /** The {@code k} words whose context fingerprints are most similar to {@code word}'s. */
    public List<String> neighbours(String word, int k) {
        Hypervector q = fingerprint.get(word);
        if (q == null) return List.of();
        List<String> words = new ArrayList<>(fingerprint.keySet());
        words.sort((a, b) -> Double.compare(
                fingerprint.get(b).similarity(q), fingerprint.get(a).similarity(q)));
        List<String> out = new ArrayList<>();
        for (String w : words) {
            if (w.equals(word)) continue;
            out.add(w);
            if (out.size() >= k) break;
        }
        return out;
    }

    private Hypervector fromTally(int[] t) {
        long[] w = new long[dimension / 64];
        for (int i = 0; i < dimension; i++) if (t[i] >= 0) w[i >>> 6] |= (1L << (i & 63));
        return Hypervector.of(dimension, w);
    }
}
