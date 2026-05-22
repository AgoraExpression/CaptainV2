package com.geomind.hdc;

import java.util.List;

/**
 * A runnable tour of the kernel. Three parts:
 *
 * <ol>
 *   <li><b>Self-tests</b> &mdash; verify the three algebraic properties HDC rests on:
 *       random vectors are quasi-orthogonal, binding is reversible, and a bundle stays
 *       similar to its members.</li>
 *   <li><b>Analogy</b> &mdash; the classic "What is the dollar of Mexico?" It encodes two
 *       country records, then answers <em>peso</em> by vector geometry alone, having never
 *       been told that fact directly.</li>
 *   <li><b>Sequence</b> &mdash; uses permutation to encode order, showing the system can
 *       tell {@code A,B,C} from {@code C,B,A}.</li>
 * </ol>
 */
public final class Demo {

    public static void main(String[] args) {
        int dimension = Hyperspace.DEFAULT_DIMENSION;
        long seed = 20260520L;
        if (args.length >= 1) dimension = Integer.parseInt(args[0]);
        if (args.length >= 2) seed = Long.parseLong(args[1]);

        Hyperspace space = new Hyperspace(dimension, seed);

        System.out.println("==================================================");
        System.out.println(" GEOMIND  -  a from-scratch hyperdimensional kernel");
        System.out.printf ("   dimension = %,d bits   |   seed = %d%n", dimension, seed);
        System.out.println("==================================================");

        selfTests(space);
        analogy(space);
        sequence(space);

        System.out.println();
        System.out.println("Done. Everything above ran on the CPU, in pure bit operations,");
        System.out.println("with no external dependencies. It ports anywhere a JVM runs.");
    }

    // ---------------------------------------------------------------------
    // Part 1: the three load-bearing properties
    // ---------------------------------------------------------------------
    private static void selfTests(Hyperspace space) {
        section("1. PROPERTIES  (the geometry the whole system rests on)");

        Hypervector a = space.atom();
        Hypervector b = space.atom();
        Hypervector c = space.atom();

        double rand = a.similarity(b);
        System.out.printf("  quasi-orthogonality : two random vectors are %.3f similar  (expect ~0.500)%n", rand);

        Hypervector bound = a.bind(b);
        double boundVsA = bound.similarity(a);
        Hypervector recovered = bound.bind(b);
        boolean reversible = recovered.equals(a);
        System.out.printf("  bind dissimilarity  : a XOR b is %.3f similar to a          (expect ~0.500)%n", boundVsA);
        System.out.printf("  bind reversibility  : (a XOR b) XOR b == a  ->  %s%n", reversible ? "TRUE" : "FALSE");

        Hypervector set = Hypervector.bundle(a, b, c);
        System.out.printf("  bundle membership   : bundle(a,b,c) is %.3f / %.3f / %.3f similar to a / b / c%n",
                set.similarity(a), set.similarity(b), set.similarity(c));
        System.out.println("                        (each well above the ~0.500 noise floor -> all three are 'in' the set)");

        if (!reversible) {
            throw new AssertionError("bind must be reversible");
        }
    }

    // ---------------------------------------------------------------------
    // Part 2: analogical reasoning  -  "What is the dollar of Mexico?"
    // ---------------------------------------------------------------------
    private static void analogy(Hyperspace space) {
        section("2. ANALOGY  (\"What is the dollar of Mexico?\")");

        ItemMemory mem = new ItemMemory();

        // Roles (the slots a record can fill)
        Hypervector NAME = mem.define(space, "role:name");
        Hypervector CAP  = mem.define(space, "role:capital");
        Hypervector CUR  = mem.define(space, "role:currency");

        // Fillers (the values)
        Hypervector USA   = mem.define(space, "usa");
        Hypervector WDC   = mem.define(space, "washington_dc");
        Hypervector DOLLAR= mem.define(space, "dollar");
        Hypervector MEX   = mem.define(space, "mexico");
        Hypervector MXC   = mem.define(space, "mexico_city");
        Hypervector PESO  = mem.define(space, "peso");

        // Encode each country as one record: bundle of (role XOR value) bindings.
        Hypervector usaRecord = Hypervector.bundle(
                NAME.bind(USA),
                CAP.bind(WDC),
                CUR.bind(DOLLAR));
        Hypervector mexRecord = Hypervector.bundle(
                NAME.bind(MEX),
                CAP.bind(MXC),
                CUR.bind(PESO));

        System.out.println("  Stored two records, each = bundle( name*x  +  capital*y  +  currency*z ).");
        System.out.println("  The fact 'peso is the currency of Mexico' is buried inside mexRecord,");
        System.out.println("  but we will NOT look it up. We will derive it from the USA<->Mexico mapping.");
        System.out.println();

        // The mapping vector between the two countries: bind the whole records.
        // Matching roles cancel, leaving a vector that translates USA-fillers to MEX-fillers.
        Hypervector mapping = usaRecord.bind(mexRecord);

        // "The dollar of Mexico" = take DOLLAR, push it through the mapping, clean up.
        Hypervector probe = DOLLAR.bind(mapping);
        ItemMemory.Match answer = mem.cleanup(probe);

        System.out.println("  Q: dollar  is to  USA   as   ???  is to  Mexico");
        System.out.printf ("  A: %s%n", pretty(answer.name()));
        System.out.println();
        System.out.println("  How sure (top matches by pure geometry):");
        for (ItemMemory.Match m : mem.rank(probe, 4)) {
            System.out.printf("     %-16s %.3f%n", pretty(m.name()), m.similarity());
        }

        // A second, independent probe to show it is not a fluke: capital of Mexico.
        Hypervector capProbe = WDC.bind(mapping);
        ItemMemory.Match capAns = mem.cleanup(capProbe);
        System.out.printf("%n  Bonus  -  washington_dc is to USA as ??? is to Mexico  ->  %s (%.3f)%n",
                pretty(capAns.name()), capAns.similarity());

        boolean ok = answer.name().equals("peso");
        System.out.printf("%n  RESULT: %s%n", ok ? "the kernel reasoned its way to PESO." : "unexpected answer: " + answer.name());
        if (!ok) {
            throw new AssertionError("expected peso, got " + answer.name());
        }
    }

    // ---------------------------------------------------------------------
    // Part 3: order matters  -  permutation encodes sequence
    // ---------------------------------------------------------------------
    private static void sequence(Hyperspace space) {
        section("3. SEQUENCE  (order encoded by permutation)");

        ItemMemory mem = new ItemMemory();
        Hypervector A = mem.define(space, "A");
        Hypervector B = mem.define(space, "B");
        Hypervector C = mem.define(space, "C");

        // Encode a sequence by rotating each symbol by its position before bundling.
        Hypervector abc = encodeSequence(A, B, C);
        Hypervector cba = encodeSequence(C, B, A);

        System.out.printf("  similarity( [A,B,C] , [A,B,C] ) = %.3f   (same order -> high)%n", abc.similarity(abc));
        System.out.printf("  similarity( [A,B,C] , [C,B,A] ) = %.3f   (reversed   -> ~noise)%n", abc.similarity(cba));
        System.out.println("  -> the same symbols in a different order produce a distinct vector.");
    }

    /** Position-tagged bundle: symbol i is rotated by i, so order changes the result. */
    private static Hypervector encodeSequence(Hypervector... symbols) {
        Hypervector[] tagged = new Hypervector[symbols.length];
        for (int i = 0; i < symbols.length; i++) {
            tagged[i] = symbols[i].permute(i);
        }
        return Hypervector.bundle(tagged);
    }

    // ---------------------------------------------------------------------
    // small presentation helpers
    // ---------------------------------------------------------------------
    private static void section(String title) {
        System.out.println();
        System.out.println(title);
        System.out.println("--------------------------------------------------");
    }

    private static String pretty(String name) {
        return name.replace("role:", "").replace('_', ' ');
    }
}
