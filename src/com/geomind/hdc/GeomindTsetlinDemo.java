package com.geomind.hdc;

import java.util.ArrayList;
import java.util.List;

/**
 * The bridge: a {@link TsetlinMachine} learning directly on Geomind <b>hypervectors</b>, not on
 * hand-made bits. This is what makes the Tsetlin Machine <i>Geomind's</i> learning layer rather
 * than a standalone classifier &mdash; it learns concepts in the 10,240-bit HDC space itself.
 *
 * <p>Each coloured-shape object is encoded the canonical HDC way: a <b>record</b> built by binding
 * every attribute to its role ({@code COLOUR&oplus;red}, {@code SHAPE&oplus;circle}, ...) and
 * bundling the four bound pairs into one holographic vector. The Tsetlin Machine then sees only the
 * raw bits of that vector and tries to recover the concept.</p>
 *
 * <h2>The honest result this demonstrates</h2>
 * <p>We train on a subset and test on <i>held-out</i> objects the machine never saw, because that
 * is the only way to tell rule-learning from memorisation:</p>
 * <ul>
 *   <li><b>Fitting is trivial (Cover's theorem).</b> Any handful of distinct points in a
 *       10,240-bit space is almost always separable, so training accuracy hits 100% even for XOR.
 *       That alone proves nothing &mdash; it is the high-dimensional geometry doing the work.</li>
 *   <li><b>Generalisation is the real test.</b> A single attribute ("red") leaves the same per-bit
 *       bias in every red record, so it transfers to unseen objects. A non-linear interaction
 *       ("red XOR big") is smeared across all bits by the bundle, so per-bit clauses generalise it
 *       far less well &mdash; which is precisely why the next organ is a recoverable encoding /
 *       resonator that hands the Tsetlin layer features it can actually factor.</li>
 * </ul>
 *
 * <p>The point is to show the learning organ operating on real Geomind geometry, and to make the
 * boundary measurable (held-out accuracy) instead of hand-waved.</p>
 */
public final class GeomindTsetlinDemo {

    private static final int RED = 0, BIG = 6;

    public static void main(String[] args) {
        long seed = 20260520L;
        int dim = Hyperspace.DEFAULT_DIMENSION; // 10,240-bit space

        // ---- the same 36-object world, but now encoded as HDC records -------------------------
        Hyperspace space = new Hyperspace(dim, seed);
        // Roles (one per attribute slot) and the value atoms that fill them.
        Hypervector ROLE_COLOUR = space.atom(), ROLE_SHAPE = space.atom(),
                    ROLE_SIZE = space.atom(),  ROLE_FILL  = space.atom();
        Hypervector[] colour = { space.atom(), space.atom(), space.atom() }; // red, green, blue
        Hypervector[] shape  = { space.atom(), space.atom(), space.atom() }; // circle, square, triangle
        Hypervector[] size   = { space.atom(), space.atom() };               // small, big
        Hypervector[] fill   = { space.atom(), space.atom() };               // plain, filled

        List<boolean[]> symbolic = new ArrayList<>(); // 8-bit ground truth, for labels
        List<boolean[]> encoded  = new ArrayList<>(); // dim-bit HDC record, what the TM learns from
        for (int c = 0; c < 3; c++)
            for (int s = 0; s < 3; s++)
                for (int bg = 0; bg < 2; bg++)
                    for (int fl = 0; fl < 2; fl++) {
                        boolean[] sym = new boolean[8];
                        sym[c] = true; sym[3 + s] = true; sym[BIG] = bg == 1; sym[7] = fl == 1;
                        symbolic.add(sym);

                        Hypervector record = Hypervector.bundle(
                                ROLE_COLOUR.bind(colour[c]),
                                ROLE_SHAPE.bind(shape[s]),
                                ROLE_SIZE.bind(size[bg]),
                                ROLE_FILL.bind(fill[fl]));
                        encoded.add(bits(record));
                    }
        boolean[][] X = encoded.toArray(new boolean[0][]);

        System.out.println("==================================================");
        System.out.println(" TSETLIN x HDC BRIDGE -- learning inside the geometry");
        System.out.printf ("   %d objects encoded as %d-bit HDC records%n", X.length, dim);
        System.out.println("==================================================");

        // Deterministic held-out split: every 3rd object is test, the rest are train.
        List<Integer> trainIdx = new ArrayList<>(), testIdx = new ArrayList<>();
        for (int i = 0; i < X.length; i++) (i % 3 == 0 ? testIdx : trainIdx).add(i);

        // Concept 1: a single attribute -- linear, should transfer to held-out objects.
        int[] yRed = new int[X.length];
        for (int i = 0; i < X.length; i++) yRed[i] = symbolic.get(i)[RED] ? 1 : 0;
        run("LINEAR  'red'        (one attribute)", X, yRed, trainIdx, testIdx, dim, seed);

        // Concept 2: red XOR big -- non-linear interaction, the hard case from a bundle.
        int[] yXor = new int[X.length];
        for (int i = 0; i < X.length; i++) yXor[i] = (symbolic.get(i)[RED] ^ symbolic.get(i)[BIG]) ? 1 : 0;
        run("NON-LIN 'red XOR big' (attribute interaction)", X, yXor, trainIdx, testIdx, dim, seed);

        System.out.println();
        System.out.println("Read-out: both FIT perfectly (Cover's theorem -- 10,240-D makes any few");
        System.out.println("points separable). The held-out column is the honest signal: the linear");
        System.out.println("concept transfers to unseen objects; the non-linear one generalises less");
        System.out.println("from a smeared holographic bundle -- which is where a recoverable encoding");
        System.out.println("/ resonator front-end becomes the next organ. Pure integer/bitwise throughout.");
    }

    private static void run(String title, boolean[][] X, int[] y,
                            List<Integer> trainIdx, List<Integer> testIdx, int dim, long seed) {
        System.out.println();
        System.out.println(title);
        System.out.println("--------------------------------------------------");

        boolean[][] Xtr = select(X, trainIdx); int[] ytr = select(y, trainIdx);
        boolean[][] Xte = select(X, testIdx);  int[] yte = select(y, testIdx);

        long t0 = System.nanoTime();
        TsetlinMachine tm = new TsetlinMachine(
                dim, /*classes*/ 2, /*clausesPerClass*/ 40,
                /*threshold T*/ 25, /*specificity s*/ 8.0, /*states N*/ 100, seed);
        tm.fit(Xtr, ytr, /*epochs*/ 60);
        double secs = (System.nanoTime() - t0) / 1e9;

        System.out.printf("   train (%d objects) : %.1f%%%n", Xtr.length, 100.0 * tm.accuracy(Xtr, ytr));
        System.out.printf("   HELD-OUT (%d unseen): %.1f%%   (trained in %.1fs)%n",
                Xte.length, 100.0 * tm.accuracy(Xte, yte), secs);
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

    /** Unpack a hypervector's bits into a boolean[] feature vector for the Tsetlin Machine. */
    private static boolean[] bits(Hypervector v) {
        boolean[] b = new boolean[v.dimension()];
        for (int i = 0; i < b.length; i++) b[i] = v.getBit(i);
        return b;
    }
}
