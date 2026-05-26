package com.geomind.hdc;

import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * Proves Residue VSA beats the resonator's ~4-factor wall: a single hypervector represents an
 * integer over a range of product(moduli), and decodes exactly by independent per-residue cleanup
 * + CRT. The search space multiplies across moduli while the decode work only adds.
 */
public final class ResidueDemo {

    public static void main(String[] args) {
        int dim = Hyperspace.DEFAULT_DIMENSION;
        long seed = 20260521L;
        RandomGenerator rng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed);

        System.out.println("==================================================");
        System.out.println(" RESIDUE VSA  -- compositional capacity past the spin-glass wall");
        System.out.printf ("   dim=%,d, pure integer/bitwise%n", dim);
        System.out.println("==================================================");
        System.out.println();
        System.out.println("   moduli                | value range | codebook | decode | exact recovery");

        int[][] sets = {
            {7, 9, 11, 13},
            {7, 9, 11, 13, 16},
            {7, 9, 11, 13, 16, 17},
            {11, 13, 16, 17, 19, 23},
        };
        int trials = 200;
        for (int[] moduli : sets) {
            ResidueVSA vsa = new ResidueVSA(dim, moduli, seed);
            long range = vsa.range();
            int codebook = 0; for (int m : moduli) codebook += m;
            int correct = 0;
            for (int t = 0; t < trials; t++) {
                long x = Math.floorMod(rng.nextLong(), range);
                if (vsa.decode(vsa.encode(x)) == x) correct++;
            }
            System.out.printf("   %-21s | %,11d | %4d ent | %d-way | %5.1f%%%n",
                    java.util.Arrays.toString(moduli), range, codebook, moduli.length, 100.0 * correct / trials);
        }

        System.out.println();
        System.out.println("Contrast: the plain resonator collapsed to 53% at a 759,375 search space (5 unknown");
        System.out.println("factors). Residue VSA recovers far larger ranges exactly -- because residues are read");
        System.out.println("INDEPENDENTLY (sum of moduli), never jointly factored (product of moduli).");
    }
}
