package com.geomind.hdc;

/**
 * The spinal cord: words as geometry, never as stored text.
 *
 * <p>A word is built from 26 letter atoms (a&ndash;z) &mdash; fixed, quasi-orthogonal hypervectors
 * minted once. A word vector is the {@link Hypervector#bundle majority-bundle} of its letters, each
 * {@link Hypervector#permute rotated} by its position so {@code "act"} differs from {@code "cat"}:
 * <pre>
 *   encode(w) = bundle( ρ⁰(w[0]), ρ¹(w[1]), ρ²(w[2]), ... )
 * </pre>
 * No string is kept anywhere. The spelling is <i>reconstructed</i> on demand by undoing the rotation
 * at each position and asking the 26-letter cleanup memory which atom that slot most resembles:
 * <pre>
 *   decode()[p] = cleanup( ρ⁻ᵖ(wordVec) )   while confidence &gt; threshold
 * </pre>
 *
 * <p>This is Kanerva/Rahimi language geometry in the small: meaning and form live in <em>where</em> a
 * vector sits, not in characters. Two honest limits fall straight out of the math and are exposed by
 * the demo: (1) bundle crowding caps clean recovery at roughly 8&ndash;9 letters before a slot's true
 * letter loses to noise; (2) words that share letters in the same slots come out <em>geometrically
 * similar</em> &mdash; which is a feature (morphology for free: {@code king}&asymp;{@code kings}) as
 * much as a quirk.</p>
 */
public final class LetterGeometry {

    /** Best-of-26 cleanup on a random (past-the-end) slot sits near 0.5; real letters sit well above.
     *  0.56 cleanly separates the two up to the crowding limit. */
    public static final double DEFAULT_THRESHOLD = 0.56;

    private final ItemMemory letters = new ItemMemory();
    private final int dimension;

    /** Mints the 26 letter atoms from {@code space} (seed the space for reproducible geometry). */
    public LetterGeometry(Hyperspace space) {
        this.dimension = space.dimension();
        for (char c = 'a'; c <= 'z'; c++) {
            letters.define(space, String.valueOf(c));
        }
    }

    /** Lowercases and keeps only a&ndash;z; everything else (digits, punctuation) is dropped. */
    public static String normalize(String word) {
        StringBuilder sb = new StringBuilder(word.length());
        for (int i = 0; i < word.length(); i++) {
            char c = Character.toLowerCase(word.charAt(i));
            if (c >= 'a' && c <= 'z') sb.append(c);
        }
        return sb.toString();
    }

    /**
     * Encodes a word into a single hypervector by position-stamped majority bundle.
     * Returns {@code null} for a word with no a&ndash;z letters.
     */
    public Hypervector encode(String word) {
        String w = normalize(word);
        if (w.isEmpty()) return null;
        Hypervector[] parts = new Hypervector[w.length()];
        for (int p = 0; p < w.length(); p++) {
            Hypervector letter = letters.get(String.valueOf(w.charAt(p)));
            parts[p] = letter.permute(p);
        }
        return Hypervector.bundle(parts);
    }

    /** Reconstructs spelling with the default threshold and a 24-slot ceiling. */
    public String decode(Hypervector wordVec) {
        return decode(wordVec, 24, DEFAULT_THRESHOLD);
    }

    /**
     * Reconstructs spelling slot by slot: undo the position rotation, clean up to the nearest letter,
     * and stop when the match confidence falls below {@code threshold} (i.e. we've run off the end of
     * the word into noise).
     *
     * @param wordVec   a word vector (possibly noisy/blended)
     * @param maxLen    hard ceiling on letters to probe
     * @param threshold minimum cleanup similarity to accept a slot as a real letter
     */
    public String decode(Hypervector wordVec, int maxLen, double threshold) {
        StringBuilder sb = new StringBuilder();
        for (int p = 0; p < maxLen; p++) {
            ItemMemory.Match m = letters.cleanup(wordVec.permute(-p));
            if (m.similarity() < threshold) break;
            sb.append(m.name());
        }
        return sb.toString();
    }

    /** Confidence of the best letter at slot {@code p} (diagnostic for the crowding limit). */
    public double slotConfidence(Hypervector wordVec, int p) {
        return letters.cleanup(wordVec.permute(-p)).similarity();
    }

    /** Geometric closeness of two words' spellings in [0,1] (morphological similarity for free). */
    public double similarity(String a, String b) {
        Hypervector va = encode(a), vb = encode(b);
        if (va == null || vb == null) return 0.0;
        return va.similarity(vb);
    }

    /** @return the underlying letter cleanup memory (for callers that want to rank slots). */
    public ItemMemory letters() { return letters; }

    public int dimension() { return dimension; }
}
