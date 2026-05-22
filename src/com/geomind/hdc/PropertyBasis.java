package com.geomind.hdc;

import java.util.ArrayList;
import java.util.List;

/**
 * The projection layer: a <b>learned</b> property basis. This is the organ that turns word
 * identities into shared properties &mdash; the step that lets the Tsetlin crystal see that "Cat"
 * and "Dog" are the same <i>kind</i> of thing, without anyone labelling them.
 *
 * <p>It learns by single-pass online clustering in the hypervector space: each observed atom either
 * joins the nearest existing prototype (if similar enough) or seeds a new one. Each prototype is the
 * running majority-bundle of its members, so it sharpens toward the shared geometry as more members
 * arrive and the per-member identity noise averages out. To <b>project</b> a (possibly recovered,
 * noisy) vector, it is assigned to its nearest prototype &mdash; a clean one-hot "property" code.</p>
 *
 * <p>Crucially the basis is discovered from the geometry alone: words that share hidden structure
 * (built near the same prototype, or &mdash; in real text &mdash; appearing in similar contexts)
 * land in the same cluster, so a <i>novel</i> word that shares the structure projects to the right
 * property and the downstream logic generalises to it.</p>
 */
public final class PropertyBasis {

    private final int dimension;
    private final double joinThreshold;
    private final List<int[]> tallies = new ArrayList<>();        // per-bit vote accumulators
    private final List<Hypervector> prototypes = new ArrayList<>();
    private final List<Integer> counts = new ArrayList<>();

    /**
     * @param dimension     hypervector dimension
     * @param joinThreshold minimum similarity to join an existing prototype rather than spawn a new
     *                      one (e.g. 0.55: above quasi-orthogonal 0.5, below identical)
     */
    public PropertyBasis(int dimension, double joinThreshold) {
        this.dimension = dimension;
        this.joinThreshold = joinThreshold;
    }

    /** Learn from one atom: join the nearest prototype if close enough, else start a new cluster. */
    public void observe(Hypervector atom) {
        int best = nearest(atom);
        if (best >= 0 && atom.similarity(prototypes.get(best)) >= joinThreshold) {
            int[] t = tallies.get(best);
            for (int i = 0; i < dimension; i++) t[i] += atom.getBit(i) ? 1 : -1;
            counts.set(best, counts.get(best) + 1);
            prototypes.set(best, fromTally(t));
        } else {
            int[] t = new int[dimension];
            for (int i = 0; i < dimension; i++) t[i] = atom.getBit(i) ? 1 : -1;
            tallies.add(t);
            counts.add(1);
            prototypes.add(fromTally(t));
        }
    }

    /** Project a vector to a clean one-hot property code: 1 at its nearest prototype, 0 elsewhere. */
    public boolean[] project(Hypervector v) {
        boolean[] code = new boolean[prototypes.size()];
        int best = nearest(v);
        if (best >= 0) code[best] = true;
        return code;
    }

    public int size() { return prototypes.size(); }
    public int memberCount(int prototype) { return counts.get(prototype); }
    public Hypervector prototype(int p) { return prototypes.get(p); }

    /**
     * Coalesce the over-fragmented map: union regions whose prototypes are near-duplicates
     * (similarity &ge; {@code mergeThreshold}) and fold tiny regions (fewer than {@code minMembers})
     * into their nearest neighbour. Pure prototype-similarity + tally addition, no floats. This is
     * the "sharpening" pass that turns hundreds of splinters into a few coherent regions.
     */
    public void coalesce(double mergeThreshold, int minMembers) {
        union(p -> {
            int n = prototypes.size();
            int[] parent = ufNew(n);
            for (int a = 0; a < n; a++) {
                int best = -1; double bestSim = Double.NEGATIVE_INFINITY;
                for (int b = 0; b < n; b++) {
                    if (b == a) continue;
                    double s = prototypes.get(a).similarity(prototypes.get(b));
                    if (s > bestSim) { bestSim = s; best = b; }
                }
                if (best >= 0 && bestSim >= mergeThreshold) ufUnion(parent, a, best);
            }
            return parent;
        });
        // fold tiny regions into their nearest survivor
        union(p -> {
            int n = prototypes.size();
            int[] parent = ufNew(n);
            for (int a = 0; a < n; a++) {
                if (counts.get(a) >= minMembers) continue;
                int best = -1; double bestSim = Double.NEGATIVE_INFINITY;
                for (int b = 0; b < n; b++) {
                    if (b == a || counts.get(b) < minMembers) continue;
                    double s = prototypes.get(a).similarity(prototypes.get(b));
                    if (s > bestSim) { bestSim = s; best = b; }
                }
                if (best >= 0) ufUnion(parent, a, best);
            }
            return parent;
        });
    }

    /** Rebuild regions by grouping under a union-find {@code parent[]} produced by {@code g}. */
    private void union(java.util.function.Function<Void, int[]> g) {
        int[] parent = g.apply(null);
        int n = prototypes.size();
        java.util.Map<Integer, int[]> mergedTally = new java.util.LinkedHashMap<>();
        java.util.Map<Integer, Integer> mergedCount = new java.util.LinkedHashMap<>();
        for (int i = 0; i < n; i++) {
            int root = ufFind(parent, i);
            int[] dst = mergedTally.computeIfAbsent(root, k -> new int[dimension]);
            int[] src = tallies.get(i);
            for (int b = 0; b < dimension; b++) dst[b] += src[b];
            mergedCount.merge(root, counts.get(i), Integer::sum);
        }
        tallies.clear(); prototypes.clear(); counts.clear();
        for (java.util.Map.Entry<Integer, int[]> e : mergedTally.entrySet()) {
            tallies.add(e.getValue());
            prototypes.add(fromTally(e.getValue()));
            counts.add(mergedCount.get(e.getKey()));
        }
    }

    private static int[] ufNew(int n) { int[] p = new int[n]; for (int i = 0; i < n; i++) p[i] = i; return p; }
    private static int ufFind(int[] p, int x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; }
    private static void ufUnion(int[] p, int a, int b) { p[ufFind(p, a)] = ufFind(p, b); }

    /**
     * The aperture of a cluster, derived from its own evidence: the bits where members agree most
     * strongly (largest |tally|) are the concept's <i>defining</i> dimensions; near-zero bits are
     * don't-cares. Returns a mask selecting the top {@code keep} most-defining bit positions. This
     * turns an isotropic ball into an anisotropic (conceptor-like) region &mdash; no floats.
     */
    public boolean[] salienceMask(int p, int keep) {
        int[] t = tallies.get(p);
        Integer[] idx = new Integer[dimension];
        for (int i = 0; i < dimension; i++) idx[i] = i;
        java.util.Arrays.sort(idx, (a, b) -> Math.abs(t[b]) - Math.abs(t[a]));
        boolean[] mask = new boolean[dimension];
        for (int i = 0; i < Math.min(keep, dimension); i++) mask[idx[i]] = true;
        return mask;
    }

    /** Similarity to a cluster measured only on its defining (masked) bits: the conceptor clamp. */
    public double maskedSimilarity(Hypervector v, int p, boolean[] mask) {
        Hypervector proto = prototypes.get(p);
        int agree = 0, total = 0;
        for (int i = 0; i < dimension; i++) {
            if (!mask[i]) continue;
            total++;
            if (v.getBit(i) == proto.getBit(i)) agree++;
        }
        return total == 0 ? 0 : (double) agree / total;
    }

    private int nearest(Hypervector v) {
        int best = -1;
        double bestSim = Double.NEGATIVE_INFINITY;
        for (int p = 0; p < prototypes.size(); p++) {
            double s = v.similarity(prototypes.get(p));
            if (s > bestSim) { bestSim = s; best = p; }
        }
        return best;
    }

    private Hypervector fromTally(int[] tally) {
        long[] w = new long[dimension / 64];
        for (int i = 0; i < dimension; i++) if (tally[i] >= 0) w[i >>> 6] |= (1L << (i & 63));
        return Hypervector.of(dimension, w);
    }
}
