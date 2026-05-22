package com.geomind.hdc;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.random.RandomGenerator;

/**
 * An online trigram language model: from the previous two words it predicts the next.
 *
 * <p>Trained incrementally from any text and used to generate continuations. Generation
 * is honest about what it is &mdash; locally fluent, globally wandering, in the spirit of a
 * Markov chain. It is the system's "voice": it speaks back in the statistics of what it has
 * been fed.</p>
 *
 * <p>Stored as counts (tiny memory, scales fine on modest hardware). The hypervector side
 * of the system lives in the lexicon, episodic memory, and classifier; this component keeps
 * the generative voice cheap and clean.</p>
 */
public final class NgramModel {

    /** context "w1 w2" -> (nextWord -> count) */
    private final Map<String, Map<String, Integer>> table = new LinkedHashMap<>();
    /** words that have started a line, to seed generation when no seed is given */
    private final Map<String, Integer> starters = new LinkedHashMap<>();

    private static String key(String a, String b) {
        return a + "" + b;
    }

    /** Trains on one already-tokenized utterance. */
    public void train(List<String> tokens) {
        if (tokens.isEmpty()) {
            return;
        }
        starters.merge(tokens.get(0), 1, Integer::sum);
        for (int i = 2; i < tokens.size(); i++) {
            String k = key(tokens.get(i - 2), tokens.get(i - 1));
            table.computeIfAbsent(k, x -> new LinkedHashMap<>())
                 .merge(tokens.get(i), 1, Integer::sum);
        }
    }

    /**
     * Generates up to {@code maxWords} words. If {@code seed} has two or more words its last
     * two are used as the starting context; otherwise a learned starter is chosen.
     */
    public String generate(List<String> seed, int maxWords, RandomGenerator rng) {
        if (table.isEmpty() && starters.isEmpty()) {
            return "";
        }
        List<String> out = new ArrayList<>();
        String w1, w2;
        if (seed.size() >= 2) {
            w1 = seed.get(seed.size() - 2);
            w2 = seed.get(seed.size() - 1);
        } else if (seed.size() == 1) {
            w1 = seed.get(0);
            w2 = sampleNextOrStart(seed.get(0), rng);
        } else {
            w1 = weighted(starters, rng);
            w2 = sampleNextOrStart(w1, rng);
        }
        if (w1 != null) out.add(w1);
        if (w2 != null) out.add(w2);

        for (int i = 0; i < maxWords && w1 != null && w2 != null; i++) {
            Map<String, Integer> next = table.get(key(w1, w2));
            if (next == null || next.isEmpty()) {
                break;
            }
            String w3 = weighted(next, rng);
            if (w3 == null) {
                break;
            }
            out.add(w3);
            w1 = w2;
            w2 = w3;
        }
        return String.join(" ", out);
    }

    /** Finds a plausible second word given a first, falling back to a random starter. */
    private String sampleNextOrStart(String w1, RandomGenerator rng) {
        for (Map.Entry<String, Map<String, Integer>> e : table.entrySet()) {
            if (e.getKey().startsWith(w1 + "")) {
                return weighted(e.getValue(), rng);
            }
        }
        return starters.isEmpty() ? null : weighted(starters, rng);
    }

    /** Weighted-random pick proportional to counts. */
    private static String weighted(Map<String, Integer> dist, RandomGenerator rng) {
        if (dist.isEmpty()) {
            return null;
        }
        int total = 0;
        for (int c : dist.values()) {
            total += c;
        }
        int r = rng.nextInt(total);
        for (Map.Entry<String, Integer> e : dist.entrySet()) {
            r -= e.getValue();
            if (r < 0) {
                return e.getKey();
            }
        }
        return dist.keySet().iterator().next();
    }

    public int contextCount() {
        return table.size();
    }

    // --- persistence access ---
    public Map<String, Map<String, Integer>> table() {
        return table;
    }

    public Map<String, Integer> starters() {
        return starters;
    }

    public void putContext(String k, Map<String, Integer> dist) {
        table.put(k, dist);
    }

    public void putStarter(String w, int c) {
        starters.put(w, c);
    }
}
