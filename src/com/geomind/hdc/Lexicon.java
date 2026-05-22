package com.geomind.hdc;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * The growing vocabulary: a living map from word -> atomic hypervector.
 *
 * <p>New words mint a fresh quasi-orthogonal atom the first time they are seen, so the
 * vocabulary grows online as live data arrives. Doubles as a cleanup memory: a noisy
 * vector can be resolved to the nearest known word.</p>
 */
public final class Lexicon {

    private final Hyperspace space;
    private final Map<String, Hypervector> atoms = new LinkedHashMap<>();

    public Lexicon(Hyperspace space) {
        this.space = space;
    }

    /** Returns the atom for {@code word}, minting and storing a new one if unseen. */
    public Hypervector encode(String word) {
        return atoms.computeIfAbsent(word, w -> space.atom());
    }

    /** Directly install an atom (used when loading a saved brain). */
    public void put(String word, Hypervector v) {
        atoms.put(word, v);
    }

    public boolean contains(String word) {
        return atoms.containsKey(word);
    }

    public int size() {
        return atoms.size();
    }

    public Map<String, Hypervector> entries() {
        return atoms;
    }

    /** Resolves a (possibly noisy) vector to the nearest known word and its similarity. */
    public ItemMemory.Match nearest(Hypervector query) {
        String bestWord = null;
        Hypervector bestVec = null;
        double best = Double.NEGATIVE_INFINITY;
        for (Map.Entry<String, Hypervector> e : atoms.entrySet()) {
            double s = query.similarity(e.getValue());
            if (s > best) {
                best = s;
                bestWord = e.getKey();
                bestVec = e.getValue();
            }
        }
        return new ItemMemory.Match(bestWord, bestVec, best);
    }
}
