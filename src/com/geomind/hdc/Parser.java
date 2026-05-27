package com.geomind.hdc;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Unsupervised constituency/dependency parser in the vision: deterministic, integer, no backprop, no
 * neural net. It brackets a sentence by <b>agglomerative mutual-information merging</b> (the
 * Magerman&ndash;Marcus lineage: constituent boundaries fall where adjacent-word association is
 * weakest, so the strongest associations merge first). Heads are assigned by <b>surprisal</b>: the
 * rarer (more contentful) word heads the merge; the commoner (function) word attaches as its
 * dependent. The output is a head&rarr;dependent arc set + a bracketing &mdash; exactly the structure
 * the proven VSA dependency-arc binding consumes.
 *
 * <p>This is the induction step the capacity demos were waiting for: it turns a flat token stream into
 * the head/filler arcs that {@code bundle(role ⊕ filler)} can hold.</p>
 */
public final class Parser {

    private final Map<String, Integer> uni = new HashMap<>();
    private final Map<String, Map<String, Integer>> big = new HashMap<>();
    private long total = 0;

    public Parser(List<String> tokens) {
        for (int i = 0; i < tokens.size(); i++) {
            uni.merge(tokens.get(i), 1, Integer::sum); total++;
            if (i + 1 < tokens.size())
                big.computeIfAbsent(tokens.get(i), k -> new HashMap<>()).merge(tokens.get(i + 1), 1, Integer::sum);
        }
    }

    public int freq(String w) { return uni.getOrDefault(w, 0); }

    /** Association score of adjacent words a,b ~ PMI ratio  count(a,b)*N / (count(a)*count(b)). Integer-safe. */
    public double assoc(String a, String b) {
        int ca = uni.getOrDefault(a, 0), cb = uni.getOrDefault(b, 0);
        if (ca == 0 || cb == 0) return 0;
        Map<String, Integer> m = big.get(a);
        int cab = m == null ? 0 : m.getOrDefault(b, 0);
        if (cab == 0) return 0;
        return (double) cab * total / ((double) ca * cb);
    }

    public record Arc(String head, String dep) {}
    public record Tree(String rootHead, List<Arc> arcs, String bracketed) {}

    /** Parse a sentence: agglomerative max-association merging into a binary tree; heads = rarer word. */
    public Tree parse(List<String> words) {
        List<String> heads = new ArrayList<>(words);     // current head word of each node
        List<String> text = new ArrayList<>(words);      // bracketed text of each node
        List<Arc> arcs = new ArrayList<>();
        while (heads.size() > 1) {
            int bestI = 0; double best = Double.NEGATIVE_INFINITY;
            for (int i = 0; i + 1 < heads.size(); i++) {
                double s = assoc(heads.get(i), heads.get(i + 1));
                if (s > best) { best = s; bestI = i; }
            }
            String lh = heads.get(bestI), rh = heads.get(bestI + 1);
            // head = the rarer (more contentful) word; the other attaches as dependent
            String head, dep;
            if (freq(lh) <= freq(rh)) { head = lh; dep = rh; } else { head = rh; dep = lh; }
            arcs.add(new Arc(head, dep));
            String merged = "(" + text.get(bestI) + " " + text.get(bestI + 1) + ")";
            heads.set(bestI, head); text.set(bestI, merged);
            heads.remove(bestI + 1); text.remove(bestI + 1);
        }
        return new Tree(heads.isEmpty() ? null : heads.get(0), arcs, text.isEmpty() ? "" : text.get(0));
    }

    /** Encode a parsed sentence as a VSA structure: bundle of ρ(headFingerprint) ⊕ depFingerprint arcs.
     *  Falls back gracefully if fingerprints are missing. The structured intent vector. */
    public Hypervector encode(Tree t, java.util.function.Function<String, Hypervector> fp, int dim) {
        List<Hypervector> parts = new ArrayList<>();
        for (Arc a : t.arcs()) {
            Hypervector h = fp.apply(a.head()), d = fp.apply(a.dep());
            if (h != null && d != null) parts.add(h.permute(1).bind(d));
        }
        if (parts.isEmpty()) return null;
        return Hypervector.bundle(parts.toArray(new Hypervector[0]));
    }
}
