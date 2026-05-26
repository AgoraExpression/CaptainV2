package com.geomind.hdc;

import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * The V2 organs working together:
 *  A. SDM (long-term vault) + Hopfield (settling) -- recall under heavy noise, compounded.
 *  B. ART vigilance gate (via PropertyBasis) -- categories form, stay stable, and only split on real novelty.
 *  C. Surprise + Kauffman homeostat -- the self-regulation signals.
 */
public final class V2Demo {

    public static void main(String[] args) {
        int dim = 2048;
        RandomGenerator rng = RandomGeneratorFactory.of("L64X128MixRandom").create(20260521L);

        System.out.println("==================================================");
        System.out.println(" CAPTAIN V2 ORGANS  -- settle / vault / regulate");
        System.out.printf ("   dim=%d, pure integer/bitwise%n", dim);
        System.out.println("==================================================");

        sdmPlusHopfield(dim, rng);
        artVigilance(dim, rng);
        homeostat(dim, rng);

        System.out.println();
        System.out.println("Hopfield settles, SDM is the capacity vault (not a pre-filter), ART gates plasticity,");
        System.out.println("the homeostat watches the order/chaos balance. The pipeline is becoming a self-regulating loop.");
    }

    /** SDM is the noise-robust vault; Hopfield settles its output into a clean attractor. */
    private static void sdmPlusHopfield(int dim, RandomGenerator rng) {
        System.out.println();
        System.out.println("A. SDM (vault) + HOPFIELD (settle)  -- recovery at hard 40% noise");
        System.out.println("   (50% is the orthogonality floor -- no signal survives there; 40% is the real stress test)");
        int K = 200;
        SparseDistributedMemory sdm = new SparseDistributedMemory(dim, 1500, 18, 20260521L);
        HopfieldMemory hop = new HopfieldMemory(dim);
        List<Hypervector> store = new ArrayList<>();
        for (int i = 0; i < K; i++) {
            Hypervector v = Hypervector.random(dim, rng);
            store.add(v); sdm.write(v, v); hop.store(v);
        }
        int q = 30, sdmOk = 0, hopOk = 0, comboOk = 0;
        for (int t = 0; t < q; t++) {
            int idx = rng.nextInt(K);
            Hypervector cue = corrupt(store.get(idx), 0.40, rng); // 40% flipped -- hard but signal survives
            if (nearest(sdm.read(cue), store) == idx) sdmOk++;
            if (hop.nearestIndex(hop.settle(cue, 30).state()) == idx) hopOk++;
            Hypervector combo = hop.settle(sdm.read(cue), 30).state();
            if (hop.nearestIndex(combo) == idx) comboOk++;
        }
        System.out.printf("   SDM read alone        : %.1f%%   (lossy denoiser at this noise)%n", 100.0 * sdmOk / q);
        System.out.printf("   Hopfield settle alone : %.1f%%   (the real denoiser/settler)%n", 100.0 * hopOk / q);
        System.out.printf("   SDM -> Hopfield        : %.1f%%   (stacking HURTS: SDM's lossy read discards signal)%n", 100.0 * comboOk / q);
        System.out.println("   FINDING: they are NOT a denoising stack. Hopfield denoises+settles; SDM is the");
        System.out.println("   high-capacity VAULT for patterns beyond Hopfield's ~0.14*D limit. Complementary, not serial.");
    }

    /** PropertyBasis is an ART-style categorizer: vigilance gates whether to conform or spawn. */
    private static void artVigilance(int dim, RandomGenerator rng) {
        System.out.println();
        System.out.println("B. ART VIGILANCE GATE  (categories form, stay stable, split only on real novelty)");
        // 4 hidden prototypes, 8 noisy members each
        List<Hypervector> protos = new ArrayList<>();
        for (int p = 0; p < 4; p++) protos.add(Hypervector.random(dim, rng));
        List<Hypervector> members = new ArrayList<>();
        for (Hypervector p : protos) for (int m = 0; m < 8; m++) members.add(corrupt(p, 0.20, rng));

        PropertyBasis art = new PropertyBasis(dim, 0.60); // vigilance = 0.60
        for (Hypervector m : members) art.observe(m);
        int afterLearn = art.size();
        for (Hypervector m : members) art.observe(m);       // re-feed the SAME domain
        int afterRefeed = art.size();
        Hypervector p5 = Hypervector.random(dim, rng);       // a genuinely new concept
        for (int m = 0; m < 8; m++) art.observe(corrupt(p5, 0.20, rng));
        int afterNovel = art.size();

        System.out.printf("   learned 4 hidden categories from 32 noisy members -> %d regions%n", afterLearn);
        System.out.printf("   re-fed the SAME 32 members           -> %d regions  (STABLE: no thrash, no drift)%n", afterRefeed);
        System.out.printf("   fed a genuinely NEW 5th concept      -> %d regions  (PLASTIC: split only when novel)%n", afterNovel);

        System.out.print("   vigilance sweep (higher = pickier): ");
        for (double v : new double[]{0.55, 0.60, 0.66}) {
            PropertyBasis a = new PropertyBasis(dim, v);
            for (Hypervector m : members) a.observe(m);
            System.out.printf("v=%.2f->%d  ", v, a.size());
        }
        System.out.println();
    }

    /** Surprise drive + Kauffman order index. */
    private static void homeostat(int dim, RandomGenerator rng) {
        System.out.println();
        System.out.println("C. HOMEOSTAT  (surprise drive + Kauffman order/chaos index)");
        Hypervector proto = Hypervector.random(dim, rng);
        List<Hypervector> known = new ArrayList<>();
        known.add(proto);
        for (int i = 0; i < 3; i++) known.add(Hypervector.random(dim, rng));

        Hypervector familiar = corrupt(proto, 0.20, rng);
        Hypervector novel = Hypervector.random(dim, rng);
        System.out.printf("   surprise(familiar input) : %.3f  (low -> known, no learning needed)%n",
                Homeostat.surprise(familiar, known));
        System.out.printf("   surprise(novel input)    : %.3f  (high -> curiosity, open plasticity)%n",
                Homeostat.surprise(novel, known));

        List<Hypervector> tight = new ArrayList<>();
        for (int i = 0; i < 12; i++) tight.add(corrupt(proto, 0.20, rng));
        List<Hypervector> loose = new ArrayList<>();
        for (int i = 0; i < 12; i++) loose.add(Hypervector.random(dim, rng));
        double oTight = Homeostat.coherence(tight, proto);
        double oLoose = Homeostat.coherence(loose, proto);
        System.out.printf("   order index, tight cluster : %.3f  -> %s%n", oTight, Homeostat.regime(oTight));
        System.out.printf("   order index, random set    : %.3f  -> %s%n", oLoose, Homeostat.regime(oLoose));
    }

    private static int nearest(Hypervector q, List<Hypervector> store) {
        int best = -1; double bestSim = -1;
        for (int i = 0; i < store.size(); i++) { double s = q.similarity(store.get(i)); if (s > bestSim) { bestSim = s; best = i; } }
        return best;
    }

    private static Hypervector corrupt(Hypervector v, double frac, RandomGenerator rng) {
        long[] mask = new long[v.dimension() / 64];
        for (int b = 0; b < v.dimension(); b++) if (rng.nextDouble() < frac) mask[b >>> 6] |= (1L << (b & 63));
        return v.bind(Hypervector.of(v.dimension(), mask));
    }
}
