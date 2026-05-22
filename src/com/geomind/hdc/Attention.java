package com.geomind.hdc;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Goal-conditioned attention, the cheap way. The probe showed Captain can hold ~128 concepts in one
 * superposition (a wide perceptual field) but can only relate ~4 at a time (the resonator's
 * frustration ceiling). Attention is the bridge: given a goal vector, it selects the few field items
 * most relevant to that goal &mdash; the spotlight that decides which slice of the wide field gets
 * pulled into the narrow relational focus.
 *
 * <p>No softmax, no matrix multiply: relevance is one Hamming similarity per candidate. This is
 * transformer attention stripped to its integer skeleton.</p>
 */
public final class Attention {

    private Attention() { }

    public record Hit(String name, double relevance) { }

    /** The {@code k} candidates most similar to {@code goal}, highest first. */
    public static List<Hit> topK(Hypervector goal, Map<String, Hypervector> field, int k) {
        List<Hit> hits = new ArrayList<>(field.size());
        for (Map.Entry<String, Hypervector> e : field.entrySet())
            hits.add(new Hit(e.getKey(), goal.similarity(e.getValue())));
        hits.sort((a, b) -> Double.compare(b.relevance(), a.relevance()));
        return hits.subList(0, Math.min(k, hits.size()));
    }
}
