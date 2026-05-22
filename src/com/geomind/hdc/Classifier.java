package com.geomind.hdc;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * A one-shot, online HDC classifier. Each class is a <em>prototype</em>: the running
 * bipolar sum of every example hypervector taught for that class. To classify, take the
 * sign of the sum (the majority vector) and return the nearest prototype.
 *
 * <p>This is HDC at its most practical: learning is just adding vectors, it is incremental,
 * it needs no gradient descent, and it runs in microseconds on a CPU.</p>
 */
public final class Classifier {

    private final int dimension;
    /** label -> per-bit bipolar accumulator (sum of +1/-1 across examples) */
    private final Map<String, short[]> sums = new LinkedHashMap<>();
    private final Map<String, Integer> counts = new LinkedHashMap<>();

    public Classifier(int dimension) {
        this.dimension = dimension;
    }

    /** Adds one example hypervector to a class, updating its prototype. */
    public void teach(String label, Hypervector example) {
        short[] acc = sums.computeIfAbsent(label, l -> new short[dimension]);
        for (int i = 0; i < dimension; i++) {
            acc[i] += example.getBit(i) ? 1 : -1;
        }
        counts.merge(label, 1, Integer::sum);
    }

    /** @return the majority-vote prototype hypervector for a class */
    public Hypervector prototype(String label) {
        short[] acc = sums.get(label);
        if (acc == null) {
            throw new IllegalArgumentException("unknown class: " + label);
        }
        long[] words = new long[dimension / 64];
        for (int i = 0; i < dimension; i++) {
            if (acc[i] > 0) {
                words[i >>> 6] |= (1L << (i & 63));
            }
            // ties (acc==0) default to 0; rare and harmless
        }
        return Hypervector.of(dimension, words);
    }

    /** Classifies a vector by nearest prototype. Returns null if nothing has been taught. */
    public Result classify(Hypervector query) {
        String best = null;
        double bestSim = Double.NEGATIVE_INFINITY;
        for (String label : sums.keySet()) {
            double s = query.similarity(prototype(label));
            if (s > bestSim) {
                bestSim = s;
                best = label;
            }
        }
        return best == null ? null : new Result(best, bestSim);
    }

    public record Result(String label, double similarity) {}

    public int classCount() {
        return sums.size();
    }

    // --- persistence access ---
    public Map<String, short[]> sums() {
        return sums;
    }

    public Map<String, Integer> counts() {
        return counts;
    }

    public void put(String label, short[] acc, int count) {
        sums.put(label, acc);
        counts.put(label, count);
    }
}
