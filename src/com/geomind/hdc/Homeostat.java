package com.geomind.hdc;

import java.util.List;

/**
 * The self-regulation layer: cheap integer signals a binary mind can compute about its own state.
 *
 * <ul>
 *   <li><b>surprise</b> &mdash; how far an input is from everything already known (1 &minus; nearest
 *       similarity). High surprise = novelty = the curiosity/attention drive, and the trigger for
 *       plasticity. This is predictive-coding's "prediction error," done as a Hamming distance.</li>
 *   <li><b>coherence / order index</b> &mdash; Kauffman's order&harr;chaos axis as one number: the mean
 *       similarity of a cluster's members to their prototype. ~0.5 = melted (no structure, chaos);
 *       toward 1.0 = frozen (rigid, over-fit). The edge of chaos sits in between, and a homeostat
 *       nudges plasticity to stay there.</li>
 * </ul>
 */
public final class Homeostat {

    private Homeostat() { }

    /** Surprise = 1 - (similarity to the nearest known prototype). 0 = familiar, ~0.5 = wholly novel. */
    public static double surprise(Hypervector x, List<Hypervector> known) {
        double best = 0;
        for (Hypervector k : known) best = Math.max(best, x.similarity(k));
        return 1.0 - best;
    }

    /** Coherence of a cluster: mean similarity of members to their prototype (the order index). */
    public static double coherence(List<Hypervector> members, Hypervector prototype) {
        if (members.isEmpty()) return 0;
        double sum = 0;
        for (Hypervector m : members) sum += m.similarity(prototype);
        return sum / members.size();
    }

    /** Label the Kauffman regime from an order index. */
    public static String regime(double order) {
        if (order < 0.56) return "MELTED (chaotic / no structure)";
        if (order > 0.82) return "FROZEN (rigid / over-fit)";
        return "EDGE OF CHAOS (adaptive)";
    }
}
