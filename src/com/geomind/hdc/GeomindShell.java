package com.geomind.hdc;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * Interactive shell for a {@link Brain}. Type to it and it learns from every line, replies
 * in its own (Markov-quality) voice, remembers what you said, and recalls by meaning.
 * Its state auto-loads on start and auto-saves on exit, so it develops across sessions.
 *
 * <p>Commands (everything else is treated as conversation):</p>
 * <pre>
 *   :learn &lt;path&gt;            ingest a whole text file
 *   :gen [seed words...]     generate a passage (optionally seeded)
 *   :recall &lt;text&gt;           show the most similar memory
 *   :teach &lt;label&gt; &lt;text&gt;    add a classification example
 *   :classify &lt;text&gt;         classify text by nearest learned prototype
 *   :stats                   show what it knows
 *   :save [path] / :load [path]
 *   :help    :quit
 * </pre>
 */
public final class GeomindShell {

    private static final Path DEFAULT_BRAIN = Path.of(
            System.getProperty("user.home"), "geomind", "brain.bin");

    public static void main(String[] args) throws IOException {
        Path brainFile = args.length >= 1 ? Path.of(args[0]) : DEFAULT_BRAIN;

        Brain brain;
        if (Files.exists(brainFile)) {
            brain = Brain.load(brainFile);
            System.out.println("Loaded brain from " + brainFile);
        } else {
            brain = new Brain(Hyperspace.DEFAULT_DIMENSION, 20260520L);
            System.out.println("New brain (will save to " + brainFile + ")");
        }
        System.out.println("  " + brain.stats());
        System.out.println("Talk to it. Type :help for commands, :quit to save and exit.");
        System.out.println();

        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        String line;
        while ((line = in.readLine()) != null) {
            line = line.strip();
            if (line.isEmpty()) {
                continue;
            }
            if (line.startsWith(":")) {
                if (handleCommand(brain, brainFile, line)) {
                    break; // :quit
                }
            } else {
                brain.ingest(line);
                System.out.println("> " + brain.respond(line));
            }
        }

        brain.save(brainFile);
        System.out.println("Saved. " + brain.stats());
    }

    /** @return true if the shell should exit */
    private static boolean handleCommand(Brain brain, Path brainFile, String line) throws IOException {
        String[] parts = line.split("\\s+", 2);
        String cmd = parts[0];
        String arg = parts.length > 1 ? parts[1] : "";

        switch (cmd) {
            case ":quit", ":q", ":exit" -> {
                return true;
            }
            case ":help", ":h" -> System.out.println("""
                  :learn <path>          ingest a text file
                  :gen [seed words]      generate a passage
                  :recall <text>         most similar memory
                  :teach <label> <text>  add a classification example
                  :classify <text>       classify by nearest prototype
                  :stats                 what it knows
                  :save [path] / :load [path]
                  :quit                  save and exit""");
            case ":stats" -> System.out.println("  " + brain.stats());
            case ":learn" -> {
                if (arg.isEmpty()) { System.out.println("  usage: :learn <path>"); break; }
                Path p = Path.of(arg);
                if (!Files.exists(p)) { System.out.println("  no such file: " + p); break; }
                int lines = 0;
                for (String l : Files.readAllLines(p)) {
                    if (!l.isBlank()) { brain.ingest(l); lines++; }
                }
                System.out.println("  learned from " + lines + " lines. " + brain.stats());
            }
            case ":read" -> {
                if (arg.isEmpty()) { System.out.println("  usage: :read <path>  (bulk corpus, trains voice)"); break; }
                Path p = Path.of(arg);
                if (!Files.exists(p)) { System.out.println("  no such file: " + p); break; }
                String text = Files.readString(p, StandardCharsets.UTF_8);
                long t0 = System.currentTimeMillis();
                int[] r = brain.readCorpus(text);
                long ms = System.currentTimeMillis() - t0;
                System.out.printf("  read %,d words in %.1fs -> %s%n", r[0], ms / 1000.0, brain.stats());
            }
            case ":gen" -> System.out.println("> " + safe(brain.generate(arg, 40)));
            case ":recall" -> {
                EpisodicMemory.Recall r = brain.recall(arg);
                System.out.println(r == null ? "  (no memories yet)"
                        : String.format("  \"%s\"  (~%.2f)", r.text(), r.similarity()));
            }
            case ":teach" -> {
                String[] tp = arg.split("\\s+", 2);
                if (tp.length < 2) { System.out.println("  usage: :teach <label> <text>"); break; }
                brain.teach(tp[0], tp[1]);
                System.out.println("  taught class '" + tp[0] + "'. " + brain.stats());
            }
            case ":classify" -> {
                Classifier.Result res = brain.classify(arg);
                System.out.println(res == null ? "  (nothing taught yet)"
                        : String.format("  -> %s  (~%.2f)", res.label(), res.similarity()));
            }
            case ":save" -> {
                Path p = arg.isEmpty() ? brainFile : Path.of(arg);
                brain.save(p);
                System.out.println("  saved to " + p);
            }
            case ":load" -> System.out.println(
                    "  (restart with the path as the first argument to load a different brain)");
            default -> System.out.println("  unknown command: " + cmd + "  (try :help)");
        }
        return false;
    }

    private static String safe(String s) {
        return (s == null || s.isBlank()) ? "(not enough learned yet to generate)" : s;
    }
}
