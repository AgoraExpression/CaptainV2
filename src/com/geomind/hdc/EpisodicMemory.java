package com.geomind.hdc;

import java.util.ArrayList;
import java.util.List;

/**
 * Holographic episodic memory: every utterance is stored as one hypervector (a
 * position-tagged bundle of its word atoms) alongside its original text. Recall is by
 * similarity &mdash; ask a question and it returns the most similar thing it has heard.
 *
 * <p>This is the part that makes the system feel like it is <em>listening</em>: meaning
 * lives in where each memory sits in the space, and "what did I say about X" is just a
 * nearest-neighbour query.</p>
 */
public final class EpisodicMemory {

    /** One remembered utterance. */
    public record Episode(String text, Hypervector vector) {}

    private final List<Episode> episodes = new ArrayList<>();

    public void add(String text, Hypervector vector) {
        episodes.add(new Episode(text, vector));
    }

    public int size() {
        return episodes.size();
    }

    public List<Episode> all() {
        return episodes;
    }

    /** @return the most similar past episode to {@code query}, or {@code null} if empty */
    public Recall recall(Hypervector query) {
        Episode best = null;
        double bestSim = Double.NEGATIVE_INFINITY;
        for (Episode e : episodes) {
            double s = query.similarity(e.vector());
            if (s > bestSim) {
                bestSim = s;
                best = e;
            }
        }
        return best == null ? null : new Recall(best.text(), bestSim);
    }

    /** Result of a recall: the remembered text and how similar it was. */
    public record Recall(String text, double similarity) {}
}
