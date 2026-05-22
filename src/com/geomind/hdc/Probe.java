package com.geomind.hdc;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * A diagnostic harness that probes the limits of the substrate itself: how orthogonal random atoms
 * really are, how much a cleanup memory can hold under noise, how many vectors can be superposed
 * before they blur, how deep a permuted sequence can go, and how fast the core operations run on
 * this machine. Pure measurement &mdash; no claims, just numbers.
 */
public final class Probe {

    static final int DIM = Hyperspace.DEFAULT_DIMENSION; // 10,240
    static final RandomGenerator RNG = RandomGeneratorFactory.of("L64X128MixRandom").create(20260521L);

    public static void main(String[] args) {
        System.out.println("==================================================");
        System.out.printf (" CAPTAIN PROBE   dim=%,d bits  (%,d bytes/vector)%n", DIM, DIM / 8);
        System.out.println("==================================================");
        orthogonality();
        cleanupCapacity();
        bundleCapacity();
        sequenceDepth();
        throughput();
        voice();
        System.out.println();
        System.out.println("Probe complete.");
    }

    /** How quasi-orthogonal are independent random atoms? (the whole substrate rests on this) */
    static void orthogonality() {
        section("1. SUBSTRATE: quasi-orthogonality of random atoms");
        int k = 300;
        Hypervector[] a = new Hypervector[k];
        for (int i = 0; i < k; i++) a[i] = Hypervector.random(DIM, RNG);
        double sum = 0, sumsq = 0, min = 1, max = 0; int n = 0;
        for (int i = 0; i < k; i++)
            for (int j = i + 1; j < k; j++) {
                double s = a[i].similarity(a[j]);
                sum += s; sumsq += s * s; n++;
                if (s < min) min = s; if (s > max) max = s;
            }
        double mean = sum / n, sd = Math.sqrt(sumsq / n - mean * mean);
        System.out.printf("   %,d random atoms, %,d pairs%n", k, n);
        System.out.printf("   similarity: mean %.4f  sd %.4f  min %.4f  max %.4f%n", mean, sd, min, max);
        System.out.printf("   => two random concepts are ~%.1f%% apart, almost never closer than %.1f%%%n",
                100 * (1 - mean), 100 * (1 - max));
    }

    /** How many named atoms can a cleanup memory hold and still recall under noise? */
    static void cleanupCapacity() {
        section("2. CLEANUP MEMORY: recall N stored atoms from a noisy cue");
        int[] sizes = {1000, 5000, 20000};
        double[] noises = {0.0, 0.15, 0.30, 0.45};
        int queries = 200;
        System.out.print("   stored \\ noise |");
        for (double nz : noises) System.out.printf("  %2.0f%%  ", nz * 100);
        System.out.println();
        for (int N : sizes) {
            ItemMemory mem = new ItemMemory();
            Hypervector[] store = new Hypervector[N];
            for (int i = 0; i < N; i++) { store[i] = Hypervector.random(DIM, RNG); mem.put("a" + i, store[i]); }
            System.out.printf("   %,12d |", N);
            for (double nz : noises) {
                int correct = 0;
                for (int q = 0; q < queries; q++) {
                    int idx = RNG.nextInt(N);
                    Hypervector cue = corrupt(store[idx], nz);
                    if (mem.cleanup(cue).name().equals("a" + idx)) correct++;
                }
                System.out.printf("  %4.0f%% ", 100.0 * correct / queries);
            }
            System.out.println();
        }
        System.out.println("   (cleanup snaps a corrupted cue back to the exact stored symbol)");
    }

    /** How many atoms can be bundled (superposed) and still be told apart from non-members? */
    static void bundleCapacity() {
        section("3. SUPERPOSITION: how many atoms fit in one bundle before it blurs");
        int distractors = 2000;
        int[] counts = {2, 4, 8, 16, 32, 64, 128, 256};
        System.out.println("   bundled | member recall | avg member-similarity");
        for (int M : counts) {
            int trials = 20, recalled = 0, total = 0; double simSum = 0;
            for (int t = 0; t < trials; t++) {
                List<Hypervector> members = new ArrayList<>();
                for (int i = 0; i < M; i++) members.add(Hypervector.random(DIM, RNG));
                Hypervector bundle = Hypervector.bundle(members.toArray(new Hypervector[0]));
                // build distractor similarities ceiling
                double distMax = 0;
                for (int d = 0; d < distractors; d++)
                    distMax = Math.max(distMax, bundle.similarity(Hypervector.random(DIM, RNG)));
                for (Hypervector m : members) {
                    double s = bundle.similarity(m);
                    simSum += s; total++;
                    if (s > distMax) recalled++;
                }
            }
            System.out.printf("   %5d   |    %5.1f%%     |      %.3f%n",
                    M, 100.0 * recalled / total, simSum / total);
        }
        System.out.println("   (member recall = stays more similar to the bundle than any of 2,000 distractors)");
    }

    /** How long a sequence can permutation encode in one vector before slots stop reading back? */
    static void sequenceDepth() {
        section("4. SEQUENCE: depth of a permutation-encoded sequence in one vector");
        int vocab = 1000;
        Hypervector[] words = new Hypervector[vocab];
        for (int i = 0; i < vocab; i++) words[i] = Hypervector.random(DIM, RNG);
        int[] lengths = {2, 3, 4, 6, 8, 12, 16};
        System.out.println("   length | per-slot recovery");
        for (int L : lengths) {
            int trials = 40, correct = 0, total = 0;
            for (int t = 0; t < trials; t++) {
                int[] seq = new int[L];
                Hypervector[] terms = new Hypervector[L];
                for (int i = 0; i < L; i++) { seq[i] = RNG.nextInt(vocab); terms[i] = words[seq[i]].permute(i); }
                Hypervector enc = Hypervector.bundle(terms);
                for (int j = 0; j < L; j++) {
                    Hypervector cue = enc.permute(-j);
                    int best = 0; double bestSim = -1;
                    for (int w = 0; w < vocab; w++) { double s = cue.similarity(words[w]); if (s > bestSim) { bestSim = s; best = w; } }
                    total++; if (best == seq[j]) correct++;
                }
            }
            System.out.printf("   %4d   |    %5.1f%%%n", L, 100.0 * correct / total);
        }
        System.out.println("   (odd lengths recover cleanly; the bundle blurs as the window grows)");
    }

    /** Raw speed of the core ops on this machine. */
    static void throughput() {
        section("5. THROUGHPUT: core ops on this CPU");
        Hypervector a = Hypervector.random(DIM, RNG), b = Hypervector.random(DIM, RNG), c = Hypervector.random(DIM, RNG);
        int iters = 200_000;
        long t0 = System.nanoTime(); long sink = 0;
        for (int i = 0; i < iters; i++) sink += a.bind(b).getBit(0) ? 1 : 0;
        rate("bind (XOR)        ", iters, System.nanoTime() - t0);
        t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) sink += a.hammingDistance(b);
        rate("similarity        ", iters, System.nanoTime() - t0);
        t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) sink += a.permute(7).getBit(0) ? 1 : 0;
        rate("permute (rotate)  ", iters, System.nanoTime() - t0);
        int bi = 40_000; t0 = System.nanoTime();
        for (int i = 0; i < bi; i++) sink += Hypervector.bundle(a, b, c).getBit(0) ? 1 : 0;
        rate("bundle of 3       ", bi, System.nanoTime() - t0);
        if (sink == -1) System.out.print(""); // keep JIT honest
    }

    /** What does the trained voice actually produce? (load the corpus brain if present) */
    static void voice() {
        section("6. VOICE: the live conversational brain");
        Path brainFile = Path.of("corpus", "enoch-brain.bin");
        try {
            Brain brain = Brain.load(brainFile);
            System.out.println("   " + brain.stats());
            String[] seeds = {"and it came to pass", "the lord said", "in those days", "behold"};
            for (String s : seeds) {
                String g = brain.generate(s, 18);
                System.out.printf("   :gen %-22s -> %s%n", "'" + s + "'", g == null || g.isBlank() ? "(nothing)" : g);
            }
            System.out.println("   :recall 'what did the angels do' -> " + describe(brain.recall("what did the angels do")));
        } catch (Exception e) {
            System.out.println("   (could not load " + brainFile + ": " + e.getMessage() + ")");
        }
    }

    // ----- helpers ---------------------------------------------------------------------------

    static String describe(EpisodicMemory.Recall r) {
        return r == null ? "(no memories)" : String.format("\"%s\" (~%.2f)", r.text(), r.similarity());
    }

    static Hypervector corrupt(Hypervector v, double frac) {
        if (frac <= 0) return v;
        long[] mask = new long[DIM / 64];
        for (int b = 0; b < DIM; b++) if (RNG.nextDouble() < frac) mask[b >>> 6] |= (1L << (b & 63));
        return v.bind(Hypervector.of(DIM, mask));
    }

    static void rate(String name, int iters, long nanos) {
        double perSec = iters / (nanos / 1e9);
        System.out.printf("   %s %,12.0f ops/sec  (%.2f us each)%n", name, perSec, nanos / 1e3 / iters);
    }

    static void section(String title) {
        System.out.println();
        System.out.println(title);
        System.out.println("--------------------------------------------------");
    }
}
