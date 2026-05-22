package com.geomind.hdc;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Associative "cleanup" memory: a dictionary of named atomic hypervectors plus
 * nearest-neighbour recall.
 *
 * <p>HDC operations accumulate noise &mdash; the vector you compute as an answer is rarely
 * bit-identical to the clean symbol it represents, only <em>close</em> to it. The cleanup
 * memory resolves a noisy result back to the nearest known symbol, which is what turns a
 * fuzzy geometric computation into a crisp answer. This is the model's long-term memory:
 * meaning lives in <em>where</em> each symbol sits in the space.</p>
 */
public final class ItemMemory {

    /** The result of a recall: the closest stored symbol and how close it was. */
    public record Match(String name, Hypervector vector, double similarity) {}

    private final Map<String, Hypervector> items = new LinkedHashMap<>();

    /**
     * Stores (or replaces) a named symbol.
     *
     * @param name   the symbol's label
     * @param vector its hypervector
     * @return the stored vector, for fluent use
     */
    public Hypervector put(String name, Hypervector vector) {
        items.put(name, vector);
        return vector;
    }

    /**
     * Mints a fresh atomic vector from {@code space}, stores it under {@code name}, and
     * returns it. The common way to introduce a new symbol.
     */
    public Hypervector define(Hyperspace space, String name) {
        return put(name, space.atom());
    }

    /** @return the vector stored under {@code name}, or {@code null} if absent */
    public Hypervector get(String name) {
        return items.get(name);
    }

    /** @return number of stored symbols */
    public int size() {
        return items.size();
    }

    /**
     * Finds the single stored symbol most similar to {@code query}.
     *
     * @param query a (possibly noisy) hypervector
     * @return the best {@link Match}
     * @throws IllegalStateException if the memory is empty
     */
    public Match cleanup(Hypervector query) {
        if (items.isEmpty()) {
            throw new IllegalStateException("cleanup memory is empty");
        }
        String bestName = null;
        Hypervector bestVec = null;
        double best = Double.NEGATIVE_INFINITY;
        for (Map.Entry<String, Hypervector> e : items.entrySet()) {
            double s = query.similarity(e.getValue());
            if (s > best) {
                best = s;
                bestName = e.getKey();
                bestVec = e.getValue();
            }
        }
        return new Match(bestName, bestVec, best);
    }

    /**
     * Returns the stored symbols ranked from most to least similar to {@code query}.
     * Useful for showing the "reasoning" &mdash; how decisively the winner beat the field.
     *
     * @param query a (possibly noisy) hypervector
     * @param limit maximum number of results to return
     */
    public java.util.List<Match> rank(Hypervector query, int limit) {
        return items.entrySet().stream()
                .map(e -> new Match(e.getKey(), e.getValue(), query.similarity(e.getValue())))
                .sorted((a, b) -> Double.compare(b.similarity(), a.similarity()))
                .limit(limit)
                .toList();
    }
}
