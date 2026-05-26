package com.geomind.hdc;

import java.util.ArrayList;
import java.util.List;

/**
 * The settling organ &mdash; deliberation, not reaction.
 *
 * <p>A Hopfield / Dense Associative Memory over bit-vectors. The classic Hopfield weight matrix is
 * {@code W = sum_p p p^T}; at 10,240 dimensions that matrix is 100M+ entries and infeasible. We
 * never build it: the recall field {@code W x = sum_p (p . x) p} is computed <b>on the fly</b> from
 * the stored patterns each sweep &mdash; O(K&middot;D), no matrix. In bipolar form the energy is just
 * a sum of bit agreements, so the whole dynamic is integer.</p>
 *
 * <p>Given a noisy or <i>blended</i> probe, {@link #settle} runs the recurrent update until the state
 * stops changing &mdash; i.e. it slides downhill into the nearest basin of attraction and lands on a
 * coherent stored thought. That is the missing step between perceiving and speaking: the machine
 * holds a turbulent impulse, lets it settle, and only then acts.</p>
 */
public final class HopfieldMemory {

    private final int dimension;
    private final List<byte[]> patterns = new ArrayList<>(); // stored attractors, bipolar (+1/-1)
    private final List<Double> weights = new ArrayList<>();   // basin depth (lateral inhibition for big hubs)

    public HopfieldMemory(int dimension) { this.dimension = dimension; }

    public void store(Hypervector v) { store(v, 1.0); }

    /** Store an attractor with a basin-depth weight (&lt;1 = shallow, to inhibit oversized hub basins). */
    public void store(Hypervector v, double weight) { patterns.add(bipolar(v)); weights.add(weight); }

    public int size() { return patterns.size(); }

    /** Outcome of settling: the attractor reached, iterations spent, and whether it converged. */
    public record Settled(Hypervector state, int iterations, boolean converged) { }

    /**
     * Let a noisy/blended probe fall into the nearest attractor (asynchronous Hopfield descent).
     * Energy is monotonically non-increasing, so it always settles; the cap guards pathological cases.
     */
    public Settled settle(Hypervector probe, int maxIterations) {
        byte[] s = bipolar(probe);
        int iter = 0;
        boolean converged = false;
        while (iter < maxIterations) {
            iter++;
            // recall field h = sum_p (p . s) p  -- computed from stored patterns, no weight matrix
            long[] overlap = new long[patterns.size()];
            for (int p = 0; p < patterns.size(); p++) {
                byte[] pat = patterns.get(p);
                long dot = 0;
                for (int i = 0; i < dimension; i++) dot += s[i] * pat[i];
                overlap[p] = dot;
            }
            boolean changed = false;
            for (int i = 0; i < dimension; i++) {
                double h = 0;
                for (int p = 0; p < patterns.size(); p++) h += weights.get(p) * overlap[p] * patterns.get(p)[i];
                byte ns = (byte) (h >= 0 ? 1 : -1);
                if (ns != s[i]) { s[i] = ns; changed = true; }
            }
            if (!changed) { converged = true; break; }
        }
        return new Settled(fromBipolar(s), iter, converged);
    }

    /** The stored pattern the settled state landed on (nearest by similarity), or -1 if none. */
    public int nearestIndex(Hypervector state) {
        byte[] s = bipolar(state);
        int best = -1; long bestDot = Long.MIN_VALUE;
        for (int p = 0; p < patterns.size(); p++) {
            byte[] pat = patterns.get(p);
            long dot = 0;
            for (int i = 0; i < dimension; i++) dot += s[i] * pat[i];
            if (dot > bestDot) { bestDot = dot; best = p; }
        }
        return best;
    }

    private byte[] bipolar(Hypervector v) {
        byte[] b = new byte[dimension];
        for (int i = 0; i < dimension; i++) b[i] = (byte) (v.getBit(i) ? 1 : -1);
        return b;
    }

    private Hypervector fromBipolar(byte[] s) {
        long[] w = new long[dimension / 64];
        for (int i = 0; i < dimension; i++) if (s[i] > 0) w[i >>> 6] |= (1L << (i & 63));
        return Hypervector.of(dimension, w);
    }
}
