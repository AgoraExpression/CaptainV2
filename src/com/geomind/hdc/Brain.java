package com.geomind.hdc;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * The whole living system, tied together: a growing {@link Lexicon}, an online
 * {@link NgramModel} voice, a holographic {@link EpisodicMemory}, and an HDC
 * {@link Classifier}. Everything it learns it keeps; saved to disk it develops across
 * sessions.
 */
public final class Brain {

    private static final int MAGIC = 0x47454F4D; // "GEOM"
    private static final int VERSION = 1;

    private final int dimension;
    private final long seed;
    private final Hyperspace space;
    private final Lexicon lexicon;
    private final NgramModel ngram;
    private final EpisodicMemory episodic;
    private final Classifier classifier;
    private final RandomGenerator genRng; // separate stream for generation

    public Brain(int dimension, long seed) {
        this.dimension = dimension;
        this.seed = seed;
        this.space = new Hyperspace(dimension, seed);
        this.lexicon = new Lexicon(space);
        this.ngram = new NgramModel();
        this.episodic = new EpisodicMemory();
        this.classifier = new Classifier(dimension);
        this.genRng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed ^ 0xABCDEF);
    }

    /** Learns from one line of live text: grows vocabulary, trains the voice, remembers it. */
    public void ingest(String text) {
        List<String> tokens = Tokenizer.tokenize(text);
        if (tokens.isEmpty()) {
            return;
        }
        for (String t : tokens) {
            lexicon.encode(t); // mint atoms for any new words
        }
        ngram.train(tokens);
        episodic.add(text.strip(), encodeUtterance(tokens));
    }

    /**
     * Bulk-trains the voice from a large corpus: grows vocabulary and the n-gram model from
     * the whole token stream, but does NOT store each line as an episode. This keeps memory
     * bounded when reading something big, and is how you bootstrap a "voice".
     *
     * @return [tokenCount, vocabularySize]
     */
    public int[] readCorpus(String text) {
        List<String> tokens = Tokenizer.tokenize(text);
        for (String t : tokens) {
            lexicon.encode(t);
        }
        ngram.train(tokens); // trained as one continuous sequence so trigrams span lines
        return new int[] { tokens.size(), lexicon.size() };
    }

    /** Replies in its own voice (seeded by your last words) and surfaces a related memory. */
    public String respond(String text) {
        List<String> tokens = Tokenizer.tokenize(text);
        String voice = ngram.generate(tokens, 24, genRng);

        StringBuilder sb = new StringBuilder();
        if (!voice.isBlank()) {
            sb.append(voice);
        }
        if (!tokens.isEmpty()) {
            EpisodicMemory.Recall r = episodic.recall(encodeUtterance(tokens));
            // Only surface a memory if it is meaningfully above the noise floor and not the
            // exact line we just ingested.
            if (r != null && r.similarity() > 0.55 && !r.text().equalsIgnoreCase(text.strip())) {
                if (sb.length() > 0) sb.append("\n");
                sb.append("  (that reminds me: \"").append(r.text())
                  .append("\"  ~").append(String.format("%.2f", r.similarity())).append(")");
            }
        }
        return sb.length() == 0 ? "(nothing learned yet)" : sb.toString();
    }

    /** Free-form generation from an optional seed. */
    public String generate(String seedText, int maxWords) {
        return ngram.generate(Tokenizer.tokenize(seedText), maxWords, genRng);
    }

    /** Recall the most similar past utterance to a query. */
    public EpisodicMemory.Recall recall(String text) {
        List<String> tokens = Tokenizer.tokenize(text);
        return tokens.isEmpty() ? null : episodic.recall(encodeUtterance(tokens));
    }

    public void teach(String label, String text) {
        List<String> tokens = Tokenizer.tokenize(text);
        if (tokens.isEmpty()) return;
        for (String t : tokens) lexicon.encode(t);
        classifier.teach(label, encodeUtterance(tokens));
    }

    public Classifier.Result classify(String text) {
        List<String> tokens = Tokenizer.tokenize(text);
        if (tokens.isEmpty()) return null;
        return classifier.classify(encodeUtterance(tokens));
    }

    /** Encodes an utterance as a position-tagged bundle of its word atoms. */
    private Hypervector encodeUtterance(List<String> tokens) {
        Hypervector[] tagged = new Hypervector[tokens.size()];
        for (int i = 0; i < tokens.size(); i++) {
            tagged[i] = lexicon.encode(tokens.get(i)).permute(i);
        }
        return Hypervector.bundle(tagged);
    }

    public String stats() {
        return String.format(
                "vocabulary=%d words | contexts=%d | memories=%d | classes=%d | dim=%d",
                lexicon.size(), ngram.contextCount(), episodic.size(),
                classifier.classCount(), dimension);
    }

    // ------------------------------------------------------------------
    // Persistence: a simple, robust, dependency-free binary format.
    // ------------------------------------------------------------------

    public void save(Path file) throws IOException {
        try (DataOutputStream out = new DataOutputStream(
                new BufferedOutputStream(Files.newOutputStream(file)))) {
            out.writeInt(MAGIC);
            out.writeInt(VERSION);
            out.writeInt(dimension);
            out.writeLong(seed);

            // lexicon
            out.writeInt(lexicon.size());
            for (Map.Entry<String, Hypervector> e : lexicon.entries().entrySet()) {
                out.writeUTF(e.getKey());
                for (long w : e.getValue().words()) out.writeLong(w);
            }
            // ngram table
            out.writeInt(ngram.table().size());
            for (Map.Entry<String, Map<String, Integer>> e : ngram.table().entrySet()) {
                out.writeUTF(e.getKey());
                out.writeInt(e.getValue().size());
                for (Map.Entry<String, Integer> n : e.getValue().entrySet()) {
                    out.writeUTF(n.getKey());
                    out.writeInt(n.getValue());
                }
            }
            // starters
            out.writeInt(ngram.starters().size());
            for (Map.Entry<String, Integer> e : ngram.starters().entrySet()) {
                out.writeUTF(e.getKey());
                out.writeInt(e.getValue());
            }
            // episodic
            out.writeInt(episodic.size());
            for (EpisodicMemory.Episode ep : episodic.all()) {
                out.writeUTF(ep.text());
                for (long w : ep.vector().words()) out.writeLong(w);
            }
            // classifier
            out.writeInt(classifier.classCount());
            for (Map.Entry<String, short[]> e : classifier.sums().entrySet()) {
                out.writeUTF(e.getKey());
                out.writeInt(classifier.counts().getOrDefault(e.getKey(), 0));
                for (short s : e.getValue()) out.writeShort(s);
            }
        }
    }

    public static Brain load(Path file) throws IOException {
        try (DataInputStream in = new DataInputStream(
                new BufferedInputStream(Files.newInputStream(file)))) {
            if (in.readInt() != MAGIC) throw new IOException("not a Geomind brain file");
            int version = in.readInt();
            if (version != VERSION) throw new IOException("unsupported version " + version);
            int dim = in.readInt();
            long seed = in.readLong();
            int wordsLen = dim / 64;

            Brain b = new Brain(dim, seed);

            int lexN = in.readInt();
            for (int i = 0; i < lexN; i++) {
                String word = in.readUTF();
                long[] w = new long[wordsLen];
                for (int j = 0; j < wordsLen; j++) w[j] = in.readLong();
                b.lexicon.put(word, Hypervector.of(dim, w));
            }
            int ctxN = in.readInt();
            for (int i = 0; i < ctxN; i++) {
                String key = in.readUTF();
                int dN = in.readInt();
                java.util.Map<String, Integer> dist = new java.util.LinkedHashMap<>();
                for (int j = 0; j < dN; j++) {
                    String word = in.readUTF();
                    dist.put(word, in.readInt());
                }
                b.ngram.putContext(key, dist);
            }
            int stN = in.readInt();
            for (int i = 0; i < stN; i++) {
                b.ngram.putStarter(in.readUTF(), in.readInt());
            }
            int epN = in.readInt();
            for (int i = 0; i < epN; i++) {
                String text = in.readUTF();
                long[] w = new long[wordsLen];
                for (int j = 0; j < wordsLen; j++) w[j] = in.readLong();
                b.episodic.add(text, Hypervector.of(dim, w));
            }
            int clN = in.readInt();
            for (int i = 0; i < clN; i++) {
                String label = in.readUTF();
                int count = in.readInt();
                short[] acc = new short[dim];
                for (int j = 0; j < dim; j++) acc[j] = in.readShort();
                b.classifier.put(label, acc, count);
            }
            return b;
        }
    }
}
