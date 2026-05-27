package com.geomind.hdc;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * Captain on the command line. Type {@code allaboardcaptain}, talk to {@code cap}, say
 * {@code byecap} to leave. Pure terminal -- no browser, no server, no network, no dependencies.
 * Anyone can clone the repo and run this with any JDK 17+.
 *
 * <p>Same mind as the web build: distributional perception, property regions, constraint-clamped
 * generation grounded by attention and the "thick of now" field, honest abstention, live learning,
 * and persistence (taught words survive a restart). Commands: {@code :why :field :dream :gen :stats}.</p>
 */
public final class Captain {

    public static void main(String[] args) throws IOException {
        int dim = Hyperspace.DEFAULT_DIMENSION;
        Path brainFile = args.length >= 1 ? Path.of(args[0])
                : Path.of(System.getProperty("user.home"), "geomind", "brain.bin");
        Brain brain = Files.exists(brainFile) ? Brain.load(brainFile) : new Brain(dim, 20260520L);
        Path learned = Path.of("corpus", "learned.bin");

        System.out.println();
        System.out.println("  ============================================");
        System.out.println("     C A P T A I N      you're talking to cap");
        System.out.println("  ============================================");
        System.out.print("  all aboard -- cap is waking up (digesting the corpus)... ");
        System.out.flush();
        SemanticReactor reactor = trainReactor();
        if (reactor != null) reactor.loadLearned(learned);
        LetterGeometry lg = new LetterGeometry(new Hyperspace(20260526L)); // the spinal cord: text from geometry
        System.out.println(reactor != null ? "ready (" + reactor.regionCount() + " property regions)." : "ready (n-gram only).");
        System.out.println("  talk to it. commands: :why <words>  :think <words>  :spell <word>  :field  :dream  :gen <seed>  :stats");
        System.out.println("  say  byecap  to leave (it saves on the way out).");
        System.out.println();

        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        String line;
        System.out.print("  you> "); System.out.flush();
        while ((line = in.readLine()) != null) {
            line = line.strip();
            if (line.isEmpty()) { System.out.print("  you> "); System.out.flush(); continue; }
            if (line.equalsIgnoreCase("byecap") || line.equals(":quit")) break;
            System.out.println("  cap> " + dispatch(line, brain, reactor, learned, lg));
            System.out.println();
            System.out.print("  you> "); System.out.flush();
        }

        try { synchronized (brain) { brain.save(brainFile); } } catch (IOException ignored) { }
        if (reactor != null) reactor.saveLearned(learned);
        System.out.println();
        System.out.println("  cap> fair winds. (memory saved)");
    }

    private static String dispatch(String input, Brain brain, SemanticReactor reactor, Path learned, LetterGeometry lg) {
        if (!input.startsWith(":")) {
            brain.ingest(input); // keep the n-gram brain learning too
            if (reactor == null) return orElse(brain.respond(input), "(still learning -- say more)");
            List<String> toks = Tokenizer.tokenize(input);
            String r = reactor.respond(toks, 60);
            reactor.saveLearned(learned); // persist learning after every turn
            return (r == null || r.isBlank())
                    ? "I don't have anything to ground that in yet -- tell me about it and I'll learn."
                    : prettify(r);
        }
        String[] parts = input.split("\\s+", 2);
        String cmd = parts[0];
        String arg = parts.length > 1 ? parts[1] : "";
        try {
            switch (cmd) {
                case ":stats":
                    return brain.stats() + (reactor != null ? " | reactor regions=" + reactor.regionCount() : "");
                case ":gen":
                    return orElse(brain.generate(arg, 40), "(not enough learned yet)");
                case ":why": {
                    if (reactor == null) return "(reactor not loaded)";
                    List<String> t = Tokenizer.tokenize(arg);
                    if (t.size() < 2) return "usage: :why <a few words>  (explains the next-word choice)";
                    return reactor.explain(t.get(t.size() - 2), t.get(t.size() - 1));
                }
                case ":field": {
                    if (reactor == null) return "(reactor not loaded)";
                    List<String> f = reactor.fieldResonance(8);
                    return f.isEmpty() ? "(no field yet -- say a few things first)"
                            : "the field is resonating with: " + String.join(", ", f);
                }
                case ":dream": {
                    if (reactor == null) return "(reactor not loaded)";
                    int[] ba = reactor.consolidate(4);
                    return String.format("dreamed: %d regions -> %d substantive", ba[0], ba[1]);
                }
                case ":mind":
                    return reactor == null ? "(reactor not loaded)" : reactor.deliberation();
                case ":workspace":
                    return reactor == null ? "(reactor not loaded)" : reactor.workspace();
                case ":think": {
                    if (reactor == null) return "(reactor not loaded)";
                    List<String> seed = Tokenizer.tokenize(arg);
                    if (seed.isEmpty()) return "usage: :think <a few words>  (a self-directed train of thought)";
                    List<SemanticReactor.Thought> trace = reactor.think(seed, 6);
                    if (trace.isEmpty()) return "(nothing to think about there yet)";
                    StringBuilder sb = new StringBuilder("train of thought:");
                    int step = 1;
                    for (SemanticReactor.Thought t : trace) {
                        sb.append(String.format("%n   %d. region %d {%s} surprise %.2f -> %s",
                                step++, t.region(), String.join(", ", t.words()), t.surprise(), t.move()));
                    }
                    return sb.toString();
                }
                case ":spell": {
                    // The spinal cord: encode the word to a hypervector, then read it BACK out of pure
                    // geometry. Nothing about the word is stored as a string -- it IS its position.
                    String word = LetterGeometry.normalize(arg.split("\\s+")[0]);
                    if (word.isEmpty()) return "usage: :spell <word>  (round-trips it through pure geometry)";
                    Hypervector v = lg.encode(word);
                    String back = lg.decode(v);
                    return String.format("'%s' -> [%d-bit vector] -> '%s'  %s (slot0 conf %.2f)",
                            word, v.dimension(), back, back.equals(word) ? "exact" : "drift", lg.slotConfidence(v, 0));
                }
                case ":parse": {
                    if (reactor == null || !reactor.hasParser()) return "(parser not loaded)";
                    List<String> t = Tokenizer.tokenize(arg);
                    if (t.isEmpty()) return "usage: :parse <a sentence>  (unsupervised constituency parse)";
                    Parser.Tree tree = reactor.parse(t);
                    return tree == null ? "(nothing to parse)"
                            : tree.bracketed() + "   [head: " + tree.rootHead() + "]";
                }
                case ":help":
                    return "commands: :why :mind :think :parse :spell :field :dream :gen :stats  --  say byecap to leave";
                default:
                    return "unknown command: " + cmd;
            }
        } catch (Exception e) {
            return "error: " + e.getMessage();
        }
    }

    /** Build cap's reactor from the corpus, if present. Trains on the library AND, if present, the
     *  chat log on top of it -- so cap's own conversations fold into the same geometry as the books.
     *  (chatlog.txt is gitignored; a fresh clone simply trains on the library alone.) */
    private static SemanticReactor trainReactor() {
        try {
            Path corpus = Files.exists(Path.of("corpus", "library.txt"))
                    ? Path.of("corpus", "library.txt") : Path.of("corpus", "enoch.txt");
            if (!Files.exists(corpus)) return null;
            List<String> tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
            Path chat = Path.of("corpus", "chatlog.txt");
            if (Files.exists(chat)) tokens.addAll(Tokenizer.tokenize(Files.readString(chat, StandardCharsets.UTF_8)));
            SemanticMemory sm = new SemanticMemory(2048, 20260521L, 2);
            sm.train(tokens, 8);
            SemanticReactor r = new SemanticReactor(sm);
            r.build(tokens, 0.58);
            // NOTE: the POS-legality gate (enableSyntax) was measured redundant -- the trigram fluency
            // model only ever proposes attested transitions, so the gate never fires (GateDemo: gate
            // on==off, 100% attested word-bigrams). Unwired to avoid its boot cost. SyntaxMemory's POS
            // classes remain a validated representation (SyntaxDemo), just not used in generation.
            // CHUNK ORGAN (measured +6.4 attested-trigram): load persisted chunks, else induce + save.
            Path chunkFile = Path.of("corpus", "chunks.txt");
            Chunks chunks = Chunks.load(chunkFile);
            if (chunks == null) { chunks = Chunks.induce(tokens, 800, 20, 4); chunks.save(chunkFile); }
            r.enableChunks(chunks);
            r.enableParser(tokens); // unsupervised parser: structural head-weighting + :parse capability
            return r;
        } catch (Exception e) {
            return null;
        }
    }

    /** Shape the raw word-order into something that reads like written prose. */
    private static String prettify(String raw) {
        String[] w = raw.split("\\s+");
        if (w.length == 0) return raw;
        StringBuilder sb = new StringBuilder();
        boolean capNext = true; int sinceBreak = 0;
        for (int i = 0; i < w.length; i++) {
            String t = w[i];
            if (t.equals("i")) t = "I";
            if (capNext && !t.isEmpty()) { t = Character.toUpperCase(t.charAt(0)) + t.substring(1); capNext = false; }
            if (i > 0) sb.append(' ');
            sb.append(t);
            if (++sinceBreak >= 12 && i < w.length - 1) { sb.append('.'); capNext = true; sinceBreak = 0; }
        }
        return sb.append('.').toString();
    }

    private static String orElse(String s, String fallback) {
        return (s == null || s.isBlank()) ? fallback : s;
    }
}
