package com.geomind.hdc;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * The kill-shot: does the crystal learn the <i>geometric rule</i> of a grammar, or just count
 * tokens like a parrot? The grammar is pure XOR parity (a Wolfram-style 1-D rule), which is
 * statistically flat &mdash; so a counter can never beat 50% on anything it did not literally
 * memorise, while a Tsetlin Machine fed clean ordered atoms should learn the rule and generalise.
 *
 * <h2>The hidden geometry</h2>
 * Every word carries one hidden binary property &mdash; <b>Hot</b> (1) or <b>Cold</b> (0) &mdash;
 * encoded as <i>shared</i> geometry: {@code word = corrupt(propertyPrototype, 0.25)}, so all Hot
 * words sit near the HOT prototype yet stay distinct. This is the linchpin: novel words can only be
 * generalised to because they share this structure. Random atoms would share nothing.
 *
 * <h2>The grammar</h2>
 * A 3-word phrase {@code (w0,w1,w2)} is <b>valid</b> iff
 * {@code property(w2) == property(w0) XOR property(w1)} &mdash; 3-bit parity, the canonical
 * non-linear function. The window is encoded with permutation ({@link SequenceWindow}).
 *
 * <h2>Three learners, one ruthless held-out</h2>
 * <ul>
 *   <li><b>COUNTER</b> (the N-gram parrot) &mdash; memorises token triples.</li>
 *   <li><b>TSETLIN / projection</b> &mdash; perception projects each recovered slot onto the
 *       property basis (one clean Hot/Cold bit), then the crystal learns the parity rule.</li>
 *   <li><b>TSETLIN / raw atoms</b> &mdash; the crystal reads the raw recovered slot vectors and
 *       must discover the geometry itself.</li>
 * </ul>
 * Each is scored on the training phrases, on <b>unseen combinations</b> of the same words, and on
 * phrases built from <b>entirely novel words</b> (zero token overlap).
 */
public final class SequenceGrammarDemo {

    private record Word(String id, Hypervector vec, boolean hot) { }
    private record Phrase(Word[] w, int label, Hypervector window) { }

    public static void main(String[] args) {
        long seed = 20260520L;
        int dim = 1536; // high-D but light enough for the raw-atom Tsetlin on a Celeron
        Hyperspace space = new Hyperspace(dim, seed);
        RandomGenerator rng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed ^ 0x6A11A1);

        Hypervector HOT = space.atom();
        Hypervector COLD = space.atom();

        // Train vocabulary and a DISJOINT novel vocabulary, both from the same two prototypes.
        List<Word> trainVocab = makeVocab(HOT, COLD, "t", 8, rng);   // 8 hot + 8 cold
        List<Word> novelVocab = makeVocab(HOT, COLD, "n", 8, rng);   // 8 hot + 8 cold, new tokens

        // Datasets. Training triples are tracked so the "unseen combo" set is genuinely unseen.
        Set<String> trainKeys = new HashSet<>();
        List<Phrase> train  = phrases(trainVocab, 180, trainKeys, null, rng);
        List<Phrase> combo  = phrases(trainVocab, 90,  new HashSet<>(), trainKeys, rng); // unseen combos
        List<Phrase> novel  = phrases(novelVocab, 90,  new HashSet<>(), null, rng);      // novel words

        System.out.println("==================================================");
        System.out.println(" SEQUENCE GRAMMAR  -- geometric rule vs token counting");
        System.out.printf ("   dim=%d, rule: valid iff property(w2) == property(w0) XOR property(w1)%n", dim);
        System.out.printf ("   train phrases=%d  unseen-combo=%d  novel-word=%d%n",
                train.size(), combo.size(), novel.size());
        System.out.println("==================================================");

        // Learn the property basis UNSUPERVISED from the training words (no Hot/Cold labels given).
        PropertyBasis basis = new PropertyBasis(dim, 0.55);
        for (Word w : trainVocab) basis.observe(w.vec);
        System.out.printf("   learned property basis: %d clusters discovered from %d words (unlabelled)%n",
                basis.size(), trainVocab.size());
        System.out.printf("   cluster purity (Hot vs Cold separated without labels): %.0f%%%n",
                100.0 * clusterPurity(trainVocab, basis));

        System.out.println();
        System.out.printf ("   %-24s| train | unseen combo | NOVEL words%n", "learner");
        System.out.println("   ------------------------+-------+--------------+------------");

        // 1) COUNTER -- the n-gram parrot: memorise token triples, else guess majority class.
        Map<String, Integer> table = new HashMap<>();
        int ones = 0;
        for (Phrase p : train) { table.put(key(p.w), p.label); ones += p.label; }
        int majority = (ones * 2 >= train.size()) ? 1 : 0;
        row("COUNTER (n-gram parrot)",
                counterAcc(train, table, majority),
                counterAcc(combo, table, majority),
                counterAcc(novel, table, majority));

        // 2) TSETLIN on raw recovered atoms (no perception step -- discover geometry from the smear)
        TsetlinMachine rawTm = new TsetlinMachine(3 * dim, 2, 30, 20, 8.0, 100, seed);
        rawTm.fit(rawX(train, dim), labels(train), 30);
        row("TSETLIN (raw atoms)",
                rawTm.accuracy(rawX(train, dim), labels(train)),
                rawTm.accuracy(rawX(combo, dim), labels(combo)),
                rawTm.accuracy(rawX(novel, dim), labels(novel)));

        // 3) TSETLIN on a GIVEN property basis (perception + logic; the basis is handed to it)
        TsetlinMachine givenTm = new TsetlinMachine(3, 2, 20, 15, 3.9, 100, seed);
        givenTm.fit(givenX(train, HOT, COLD), labels(train), 200);
        row("TSETLIN (given basis)",
                givenTm.accuracy(givenX(train, HOT, COLD), labels(train)),
                givenTm.accuracy(givenX(combo, HOT, COLD), labels(combo)),
                givenTm.accuracy(givenX(novel, HOT, COLD), labels(novel)));

        // 4) TSETLIN on the LEARNED property basis (perception is discovered, then logic)
        int feats = 3 * basis.size();
        TsetlinMachine learnedTm = new TsetlinMachine(feats, 2, 20, 15, 3.9, 100, seed);
        learnedTm.fit(learnedX(train, basis), labels(train), 200);
        row("TSETLIN (learned basis)",
                learnedTm.accuracy(learnedX(train, basis), labels(train)),
                learnedTm.accuracy(learnedX(combo, basis), labels(combo)),
                learnedTm.accuracy(learnedX(novel, basis), labels(novel)));

        System.out.println();
        System.out.println("Read-out: the counter is pinned near 50% off its memorised triples (XOR is flat).");
        System.out.println("Raw atoms can't generalise -- the crystal drowns in identities. With a property");
        System.out.println("basis it learns the parity rule and carries it to unseen combos AND novel words.");
        System.out.println("And the basis need not be given: Captain DISCOVERS it from geometry (learned row),");
        System.out.println("then the logic generalises just the same. Perception first, then logic.");
    }

    // ----- data ------------------------------------------------------------------------------

    private static List<Word> makeVocab(Hypervector HOT, Hypervector COLD, String prefix,
                                        int perClass, RandomGenerator rng) {
        List<Word> v = new ArrayList<>();
        for (int i = 0; i < perClass; i++) v.add(new Word(prefix + "h" + i, corrupt(HOT, 0.25, rng), true));
        for (int i = 0; i < perClass; i++) v.add(new Word(prefix + "c" + i, corrupt(COLD, 0.25, rng), false));
        return v;
    }

    /** Generate balanced valid/invalid phrases; skip keys in {@code avoid}; record into {@code seen}. */
    private static List<Phrase> phrases(List<Word> vocab, int count, Set<String> seen,
                                        Set<String> avoid, RandomGenerator rng) {
        List<Word> hot = vocab.stream().filter(Word::hot).toList();
        List<Word> cold = vocab.stream().filter(w -> !w.hot()).toList();
        List<Phrase> out = new ArrayList<>();
        int guard = 0;
        while (out.size() < count && guard++ < count * 50) {
            Word w0 = pick(vocab, rng), w1 = pick(vocab, rng);
            boolean wantValid = rng.nextBoolean();
            boolean parity = w0.hot() ^ w1.hot();              // property(w2) for a VALID phrase
            boolean w2hot = wantValid ? parity : !parity;       // flip for invalid
            Word w2 = pick(w2hot ? hot : cold, rng);
            String k = key(new Word[]{w0, w1, w2});
            if (avoid != null && avoid.contains(k)) continue;
            if (seen.contains(k)) continue;
            seen.add(k);
            Hypervector window = Hypervector.bundle(w0.vec.permute(0), w1.vec.permute(1), w2.vec.permute(2));
            out.add(new Phrase(new Word[]{w0, w1, w2}, wantValid ? 1 : 0, window));
        }
        return out;
    }

    private static Word pick(List<Word> v, RandomGenerator rng) { return v.get(rng.nextInt(v.size())); }
    private static String key(Word[] w) { return w[0].id() + "|" + w[1].id() + "|" + w[2].id(); }

    // ----- feature extraction ----------------------------------------------------------------

    private static void row(String label, double train, double combo, double novel) {
        System.out.printf("   %-24s| %5.1f | %12.1f | %10.1f%n",
                label, 100.0 * train, 100.0 * combo, 100.0 * novel);
    }

    /** GIVEN basis: project each recovered slot onto the known Hot/Cold prototypes (one bit/slot). */
    private static boolean[][] givenX(List<Phrase> ps, Hypervector HOT, Hypervector COLD) {
        boolean[][] X = new boolean[ps.size()][3];
        for (int i = 0; i < ps.size(); i++) {
            Hypervector win = ps.get(i).window;
            for (int j = 0; j < 3; j++) {
                Hypervector slot = win.permute(-j);
                X[i][j] = slot.similarity(HOT) > slot.similarity(COLD);
            }
        }
        return X;
    }

    /** LEARNED basis: project each recovered slot onto the discovered clusters (one-hot per slot). */
    private static boolean[][] learnedX(List<Phrase> ps, PropertyBasis basis) {
        int k = basis.size();
        boolean[][] X = new boolean[ps.size()][3 * k];
        for (int i = 0; i < ps.size(); i++) {
            Hypervector win = ps.get(i).window;
            for (int j = 0; j < 3; j++) {
                boolean[] code = basis.project(win.permute(-j));
                System.arraycopy(code, 0, X[i], j * k, k);
            }
        }
        return X;
    }

    /** Fraction of training words that land in a cluster whose majority matches their true class. */
    private static double clusterPurity(List<Word> vocab, PropertyBasis basis) {
        int k = basis.size();
        int[] hotInCluster = new int[k], coldInCluster = new int[k], assign = new int[vocab.size()];
        for (int i = 0; i < vocab.size(); i++) {
            boolean[] code = basis.project(vocab.get(i).vec());
            int c = 0; for (int p = 0; p < k; p++) if (code[p]) { c = p; break; }
            assign[i] = c;
            if (vocab.get(i).hot()) hotInCluster[c]++; else coldInCluster[c]++;
        }
        int correct = 0;
        for (int i = 0; i < vocab.size(); i++) {
            int c = assign[i];
            boolean clusterIsHot = hotInCluster[c] >= coldInCluster[c];
            if (clusterIsHot == vocab.get(i).hot()) correct++;
        }
        return (double) correct / vocab.size();
    }

    /** Raw bits of the three de-permuted slot views, concatenated. */
    private static boolean[][] rawX(List<Phrase> ps, int dim) {
        boolean[][] X = new boolean[ps.size()][3 * dim];
        for (int i = 0; i < ps.size(); i++) {
            Hypervector win = ps.get(i).window;
            for (int j = 0; j < 3; j++) {
                Hypervector slot = win.permute(-j);
                for (int b = 0; b < dim; b++) X[i][j * dim + b] = slot.getBit(b);
            }
        }
        return X;
    }

    private static int[] labels(List<Phrase> ps) {
        int[] y = new int[ps.size()];
        for (int i = 0; i < ps.size(); i++) y[i] = ps.get(i).label;
        return y;
    }

    private static double counterAcc(List<Phrase> ps, Map<String, Integer> table, int majority) {
        int correct = 0;
        for (Phrase p : ps) {
            int pred = table.getOrDefault(key(p.w), majority);
            if (pred == p.label) correct++;
        }
        return (double) correct / ps.size();
    }

    /** Flip approximately {@code frac} of the bits at random. */
    private static Hypervector corrupt(Hypervector v, double frac, RandomGenerator rng) {
        int dim = v.dimension();
        long[] mask = new long[dim / 64];
        for (int b = 0; b < dim; b++) if (rng.nextDouble() < frac) mask[b >>> 6] |= (1L << (b & 63));
        return v.bind(Hypervector.of(dim, mask));
    }
}
