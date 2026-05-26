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
        System.out.println(reactor != null ? "ready (" + reactor.regionCount() + " property regions)." : "ready (n-gram only).");
        System.out.println("  talk to it. commands: :why <words>  :field  :dream  :gen <seed>  :stats");
        System.out.println("  say  byecap  to leave (it saves on the way out).");
        System.out.println();

        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        String line;
        System.out.print("  you> "); System.out.flush();
        while ((line = in.readLine()) != null) {
            line = line.strip();
            if (line.isEmpty()) { System.out.print("  you> "); System.out.flush(); continue; }
            if (line.equalsIgnoreCase("byecap") || line.equals(":quit")) break;
            System.out.println("  cap> " + dispatch(line, brain, reactor, learned));
            System.out.println();
            System.out.print("  you> "); System.out.flush();
        }

        try { synchronized (brain) { brain.save(brainFile); } } catch (IOException ignored) { }
        if (reactor != null) reactor.saveLearned(learned);
        System.out.println();
        System.out.println("  cap> fair winds. (memory saved)");
    }

    private static String dispatch(String input, Brain brain, SemanticReactor reactor, Path learned) {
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
                case ":help":
                    return "commands: :why :mind :field :dream :gen :stats  --  say byecap to leave";
                default:
                    return "unknown command: " + cmd;
            }
        } catch (Exception e) {
            return "error: " + e.getMessage();
        }
    }

    /** Build cap's reactor from the corpus, if present. */
    private static SemanticReactor trainReactor() {
        try {
            Path corpus = Files.exists(Path.of("corpus", "library.txt"))
                    ? Path.of("corpus", "library.txt") : Path.of("corpus", "enoch.txt");
            if (!Files.exists(corpus)) return null;
            List<String> tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
            SemanticMemory sm = new SemanticMemory(2048, 20260521L, 2);
            sm.train(tokens, 8);
            SemanticReactor r = new SemanticReactor(sm);
            r.build(tokens, 0.58);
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
