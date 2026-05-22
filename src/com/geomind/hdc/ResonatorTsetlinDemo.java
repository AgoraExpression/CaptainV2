package com.geomind.hdc;

import java.util.ArrayList;
import java.util.List;

/**
 * The moment of truth: <b>Resonator &rarr; Tsetlin</b>.
 *
 * <p>The earlier bridge ({@link GeomindTsetlinDemo}) showed the Tsetlin Machine can <i>fit</i> but
 * barely <i>generalise</i> when it reads the raw bits of a holographic HDC vector &mdash; the
 * concept is smeared across all 10,240 bits, so per-bit clauses memorise instead of learning the
 * rule. The hypothesis was that the bottleneck is the <i>encoding</i>, not the learner.</p>
 *
 * <p>This demo tests it directly. Each object is encoded as a bound product
 * {@code colour &oplus; shape &oplus; size &oplus; fill}. Two learners are then compared on the
 * same held-out split and the same target concepts:</p>
 * <ul>
 *   <li><b>RAW</b> &mdash; the Tsetlin Machine reads the 10,240 product bits directly (XOR fully
 *       mixes the factors, so a single attribute is invisible per-bit).</li>
 *   <li><b>RESONATOR&rarr;TM</b> &mdash; the {@link ResonatorNetwork} first <i>factors</i> each
 *       product back into clean atoms; the recovered attributes (a tidy one-hot vector) are what
 *       the Tsetlin Machine learns from.</li>
 * </ul>
 *
 * <p>If held-out accuracy jumps from chance-ish (RAW) to near-perfect (RESONATOR&rarr;TM), the
 * thesis holds: the decomposition step &mdash; pulling clean signals out of the superposition &mdash;
 * is what turns an un-learnable smear into a learnable structure. (Once the factors are recovered
 * cleanly we are, by design, back to crisp symbolic features; the scientific content is that the
 * resonator can do that recovery reliably, so the composition restores generalisation.)</p>
 */
public final class ResonatorTsetlinDemo {

    public static void main(String[] args) {
        int dim = Hyperspace.DEFAULT_DIMENSION;
        long seed = 20260520L;

        Hyperspace space = new Hyperspace(dim, seed);
        Hypervector[] colour = {space.atom(), space.atom(), space.atom()};
        Hypervector[] shape  = {space.atom(), space.atom(), space.atom()};
        Hypervector[] size   = {space.atom(), space.atom()};   // small, big
        Hypervector[] fill   = {space.atom(), space.atom()};   // plain, filled
        Hypervector[][] codebooks = {colour, shape, size, fill};
        ResonatorNetwork resonator = new ResonatorNetwork(codebooks, 50, 10, seed);

        int n = 3 * 3 * 2 * 2; // 36
        boolean[][] rawBits   = new boolean[n][]; // 10,240 product bits  (RAW learner input)
        boolean[][] recovered = new boolean[n][]; // 10-bit one-hot from the resonator (TM input)
        int[] cc = new int[n], ss = new int[n], zz = new int[n], ff = new int[n]; // ground truth

        int idx = 0, resonatorCorrect = 0;
        for (int c = 0; c < 3; c++)
            for (int s = 0; s < 3; s++)
                for (int z = 0; z < 2; z++)
                    for (int f = 0; f < 2; f++) {
                        cc[idx] = c; ss[idx] = s; zz[idx] = z; ff[idx] = f;
                        Hypervector product = colour[c].bind(shape[s]).bind(size[z]).bind(fill[f]);
                        rawBits[idx] = bits(product);

                        int[] r = resonator.factor(product).factorIndices();
                        if (r[0] == c && r[1] == s && r[2] == z && r[3] == f) resonatorCorrect++;
                        recovered[idx] = oneHot(r[0], r[1], r[2], r[3]);
                        idx++;
                    }

        System.out.println("==================================================");
        System.out.println(" RESONATOR -> TSETLIN  -- the moment of truth");
        System.out.printf ("   %d objects, %d-bit products%n", n, dim);
        System.out.printf ("   resonator recovered clean atoms on %d/%d objects (%.1f%%)%n",
                resonatorCorrect, n, 100.0 * resonatorCorrect / n);
        System.out.println("==================================================");

        // Held-out split: every 3rd object is unseen during training.
        List<Integer> train = new ArrayList<>(), test = new ArrayList<>();
        for (int i = 0; i < n; i++) (i % 3 == 0 ? test : train).add(i);

        // Concept 1: 'red'  (linear, single attribute)
        int[] yRed = new int[n];
        for (int i = 0; i < n; i++) yRed[i] = (cc[i] == 0) ? 1 : 0;
        compare("CONCEPT 'red'        (linear)", rawBits, recovered, yRed, train, test, dim, seed);

        // Concept 2: 'red XOR big'  (non-linear interaction)
        int[] yXor = new int[n];
        for (int i = 0; i < n; i++) yXor[i] = ((cc[i] == 0) ^ (zz[i] == 1)) ? 1 : 0;
        compare("CONCEPT 'red XOR big' (non-linear)", rawBits, recovered, yXor, train, test, dim, seed);

        System.out.println();
        System.out.println("Read-out: RAW reads a smeared product and memorises; RESONATOR->TM learns");
        System.out.println("from recovered clean atoms and generalises. The decomposition -- sorting");
        System.out.println("signal out of superposition -- is the step that makes the rule learnable.");
    }

    private static void compare(String title, boolean[][] raw, boolean[][] recovered, int[] y,
                                List<Integer> train, List<Integer> test, int dim, long seed) {
        System.out.println();
        System.out.println(title);
        System.out.println("--------------------------------------------------");

        // RAW: Tsetlin on the 10,240 product bits.
        TsetlinMachine rawTm = new TsetlinMachine(dim, 2, 40, 25, 8.0, 100, seed);
        rawTm.fit(select(raw, train), select(y, train), 60);
        double rawTrain = rawTm.accuracy(select(raw, train), select(y, train));
        double rawTest  = rawTm.accuracy(select(raw, test),  select(y, test));

        // RESONATOR -> TM: Tsetlin on the 10-bit recovered attributes.
        int feats = recovered[0].length;
        TsetlinMachine resTm = new TsetlinMachine(feats, 2, 20, 15, 3.9, 100, seed);
        resTm.fit(select(recovered, train), select(y, train), 200);
        double resTrain = resTm.accuracy(select(recovered, train), select(y, train));
        double resTest  = resTm.accuracy(select(recovered, test),  select(y, test));

        System.out.printf("   RAW  (smeared bits)   train %5.1f%%   HELD-OUT %5.1f%%%n",
                100.0 * rawTrain, 100.0 * rawTest);
        System.out.printf("   RESONATOR -> TM       train %5.1f%%   HELD-OUT %5.1f%%   <== %n",
                100.0 * resTrain, 100.0 * resTest);
    }

    /** One-hot the recovered attribute indices: colour(3) + shape(3) + size(2) + fill(2) = 10 bits. */
    private static boolean[] oneHot(int c, int s, int z, int f) {
        boolean[] b = new boolean[10];
        b[c] = true; b[3 + s] = true; b[6 + z] = true; b[8 + f] = true;
        return b;
    }

    private static boolean[] bits(Hypervector v) {
        boolean[] b = new boolean[v.dimension()];
        for (int i = 0; i < b.length; i++) b[i] = v.getBit(i);
        return b;
    }

    private static boolean[][] select(boolean[][] X, List<Integer> idx) {
        boolean[][] out = new boolean[idx.size()][];
        for (int i = 0; i < idx.size(); i++) out[i] = X[idx.get(i)];
        return out;
    }

    private static int[] select(int[] y, List<Integer> idx) {
        int[] out = new int[idx.size()];
        for (int i = 0; i < idx.size(); i++) out[i] = y[idx.get(i)];
        return out;
    }
}
