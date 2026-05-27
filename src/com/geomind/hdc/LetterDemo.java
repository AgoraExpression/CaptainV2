package com.geomind.hdc;

/**
 * Proves the spinal cord: words go in as text, become pure geometry, and come back out as text that
 * was never stored anywhere. Reports exact round-trip recovery, the honest length-vs-crowding limit,
 * and the morphological-similarity side effect.
 */
public final class LetterDemo {

    public static void main(String[] args) {
        Hyperspace space = new Hyperspace(20260526L);
        LetterGeometry lg = new LetterGeometry(space);

        System.out.println("==================================================");
        System.out.println(" LETTER GEOMETRY  -- text from geometry, none stored");
        System.out.printf ("   dim=%,d, 26 letter atoms, position by rotation%n", space.dimension());
        System.out.println("==================================================");
        System.out.println();

        // 1) Round-trip on a spread of real words.
        String[] words = {
            "a", "to", "the", "king", "soul", "death", "honour", "knight",
            "wisdom", "battle", "kingdom", "covenant", "righteous", "fellowship"
        };
        System.out.println("ROUND-TRIP  (encode -> geometry -> decode):");
        int exact = 0;
        for (String w : words) {
            String back = lg.decode(lg.encode(w));
            boolean ok = back.equals(LetterGeometry.normalize(w));
            if (ok) exact++;
            System.out.printf("   %-12s len=%-2d -> %-14s %s%n",
                    w, LetterGeometry.normalize(w).length(), back, ok ? "ok" : "DRIFT");
        }
        System.out.printf("   exact: %d/%d%n%n", exact, words.length);

        // 2) Where crowding bites: confidence of the true letter as length grows.
        System.out.println("CROWDING LIMIT  (slot-0 confidence falls as the bundle fills):");
        for (int len : new int[]{1, 2, 4, 6, 8, 10, 12, 16}) {
            StringBuilder w = new StringBuilder();
            for (int i = 0; i < len; i++) w.append((char) ('a' + (i % 26)));
            Hypervector v = lg.encode(w.toString());
            String back = lg.decode(v);
            System.out.printf("   len=%-2d  slot0 conf=%.3f  recovered=%-18s %s%n",
                    len, lg.slotConfidence(v, 0), back,
                    back.equals(w.toString()) ? "exact" : "partial");
        }
        System.out.println();

        // 3) Morphology for free: shared letters in shared slots -> geometric closeness.
        System.out.println("MORPHOLOGY FOR FREE  (spelling similarity, ~0.5 = unrelated):");
        String[][] pairs = {
            {"king", "kings"}, {"king", "kingdom"}, {"war", "warrior"},
            {"soul", "soul"}, {"king", "fish"}, {"death", "wealth"}
        };
        for (String[] pr : pairs) {
            System.out.printf("   %-10s ~ %-10s : %.3f%n", pr[0], pr[1], lg.similarity(pr[0], pr[1]));
        }
        System.out.println();

        // 4) Robustness: decode survives a noisy/blended word vector (it's an attractor cue, not a string).
        System.out.println("NOISE TOLERANCE  (flip random bits of 'knight', then decode):");
        Hypervector clean = lg.encode("knight");
        java.util.random.RandomGenerator rng =
                java.util.random.RandomGeneratorFactory.of("L64X128MixRandom").create(7L);
        for (double frac : new double[]{0.0, 0.05, 0.10, 0.15, 0.20}) {
            Hypervector noisy = flip(clean, frac, rng);
            String back = lg.decode(noisy);
            System.out.printf("   noise=%2.0f%%  -> %-12s %s%n",
                    frac * 100, back, back.equals("knight") ? "exact" : "drift");
        }
        System.out.println();
        System.out.println("Text is understood and emitted; not one character is held as a string.");
        System.out.println("The word IS its position in the space.");
    }

    /** Flip {@code frac} of the bits at random (independent of the geometry). */
    private static Hypervector flip(Hypervector v, double frac, java.util.random.RandomGenerator rng) {
        int dim = v.dimension();
        long[] w = v.words();
        int flips = (int) Math.round(dim * frac);
        for (int i = 0; i < flips; i++) {
            int b = rng.nextInt(dim);
            w[b >>> 6] ^= (1L << (b & 63));
        }
        return Hypervector.of(dim, w);
    }
}
