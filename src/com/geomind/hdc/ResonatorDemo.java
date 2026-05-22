package com.geomind.hdc;

import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * Demonstrates and stress-tests the {@link ResonatorNetwork}.
 *
 * <ol>
 *   <li><b>Decomposition</b> &mdash; encode a coloured-shape object as a single bound product
 *       {@code colour &oplus; shape &oplus; size &oplus; fill} and recover all four attributes by
 *       resonance alone, never enumerating combinations. This is the unbinding-without-a-dictionary
 *       that the Tsetlin/HDC bridge was missing.</li>
 *   <li><b>Robustness</b> &mdash; sweep the number of factors and codebook sizes (i.e. the size of
 *       the hidden search space), run many random trials with known answers, and report the
 *       exact-recovery rate and how many iterations it took.</li>
 * </ol>
 */
public final class ResonatorDemo {

    private static final String[] COLOURS = {"red", "green", "blue"};
    private static final String[] SHAPES  = {"circle", "square", "triangle"};
    private static final String[] SIZES   = {"small", "big"};
    private static final String[] FILLS   = {"plain", "filled"};

    public static void main(String[] args) {
        int dim = Hyperspace.DEFAULT_DIMENSION;
        long seed = 20260520L;

        System.out.println("==================================================");
        System.out.println(" RESONATOR NETWORK  (Frady/Sommer) -- factor a product");
        System.out.printf ("   dim=%,d, pure integer/bitwise%n", dim);
        System.out.println("==================================================");

        decompositionDemo(dim, seed);
        stressTest(dim, seed);

        System.out.println();
        System.out.println("The resonator recovers the exact factors of a bound product by mutual");
        System.out.println("cleanup -- no enumeration. This is the organ that hands clean, separated");
        System.out.println("atoms to the Tsetlin layer instead of a smeared bundle.");
    }

    /** Bind four attribute atoms into one vector, then recover all four. */
    private static void decompositionDemo(int dim, long seed) {
        System.out.println();
        System.out.println("1. DECOMPOSITION  (recover colour/shape/size/fill from one product)");
        System.out.println("--------------------------------------------------");

        Hyperspace space = new Hyperspace(dim, seed);
        Hypervector[] colour = atoms(space, COLOURS.length);
        Hypervector[] shape  = atoms(space, SHAPES.length);
        Hypervector[] size   = atoms(space, SIZES.length);
        Hypervector[] fill   = atoms(space, FILLS.length);
        Hypervector[][] codebooks = {colour, shape, size, fill};

        ResonatorNetwork resonator = new ResonatorNetwork(codebooks, 50, 10, seed);

        // A few objects to decompose (indices into each codebook).
        int[][] objects = {{0, 0, 1, 1}, {2, 1, 0, 1}, {1, 2, 1, 0}};
        for (int[] o : objects) {
            Hypervector composite = colour[o[0]].bind(shape[o[1]]).bind(size[o[2]]).bind(fill[o[3]]);
            ResonatorNetwork.Result r = resonator.factor(composite);
            boolean ok = r.factorIndices()[0] == o[0] && r.factorIndices()[1] == o[1]
                      && r.factorIndices()[2] == o[2] && r.factorIndices()[3] == o[3];
            System.out.printf("   %-6s %-8s %-5s %-6s  ->  recovered %-6s %-8s %-5s %-6s  [%s, %d iters]%n",
                    COLOURS[o[0]], SHAPES[o[1]], SIZES[o[2]], FILLS[o[3]],
                    COLOURS[r.factorIndices()[0]], SHAPES[r.factorIndices()[1]],
                    SIZES[r.factorIndices()[2]], FILLS[r.factorIndices()[3]],
                    ok ? "OK" : "WRONG", r.iterations());
        }
    }

    /** Sweep difficulty; for each setting run random trials with known answers and score recovery. */
    private static void stressTest(int dim, long seed) {
        System.out.println();
        System.out.println("2. ROBUSTNESS  (random codebooks, known answers, exact-recovery rate)");
        System.out.println("--------------------------------------------------");
        System.out.println("   factors x codebook |  search space |  recovered |  avg iters");

        RandomGenerator rng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed ^ 0xABCDEF);
        int[][] configs = {{2, 20}, {3, 15}, {4, 12}, {5, 15}};
        int trials = 15;
        int maxIter = 25;
        int maxRestarts = 10;

        for (int[] cfg : configs) {
            int F = cfg[0], K = cfg[1];
            int correct = 0;
            long totalIters = 0;
            for (int t = 0; t < trials; t++) {
                // fresh random codebooks for this trial
                Hypervector[][] codebooks = new Hypervector[F][];
                for (int f = 0; f < F; f++) codebooks[f] = atomsRandom(dim, K, rng);

                // pick a known answer and bind it into a composite
                int[] truth = new int[F];
                Hypervector composite = null;
                for (int f = 0; f < F; f++) {
                    truth[f] = rng.nextInt(K);
                    composite = (composite == null) ? codebooks[f][truth[f]]
                                                    : composite.bind(codebooks[f][truth[f]]);
                }
                ResonatorNetwork resonator = new ResonatorNetwork(codebooks, maxIter, maxRestarts, rng.nextLong());
                ResonatorNetwork.Result r = resonator.factor(composite);
                totalIters += r.iterations();
                boolean ok = true;
                for (int f = 0; f < F; f++) if (r.factorIndices()[f] != truth[f]) { ok = false; break; }
                if (ok) correct++;
            }
            double searchSpace = Math.pow(K, F);
            System.out.printf("        %d x %-3d        | %,15.0f |   %5.1f%%   |   %.1f%n",
                    F, K, searchSpace, 100.0 * correct / trials, (double) totalIters / trials);
        }
        System.out.println("   (one product vector; the resonator never enumerates the search space)");
        System.out.println("   capacity note: this pure-integer outer-product resonator is solid through");
        System.out.println("   ~4 factors; beyond that the search space outgrows it. Extending capacity");
        System.out.println("   needs OLS weights (matrix inversion = floating point) -- skipped on purpose.");
    }

    private static Hypervector[] atoms(Hyperspace space, int n) {
        Hypervector[] a = new Hypervector[n];
        for (int i = 0; i < n; i++) a[i] = space.atom();
        return a;
    }

    private static Hypervector[] atomsRandom(int dim, int n, RandomGenerator rng) {
        Hypervector[] a = new Hypervector[n];
        for (int i = 0; i < n; i++) a[i] = Hypervector.random(dim, rng);
        return a;
    }
}
