package com.geomind.hdc;

/**
 * The arrow of time, as geometry. A short "thick now" window of words is encoded into one
 * hypervector using the permutation operator &rho; ({@link Hypervector#permute}) to stamp each
 * word with its position:
 *
 * <pre>  window(w0,w1,w2) = bundle( &rho;^0(w0), &rho;^1(w1), &rho;^2(w2) )</pre>
 *
 * <p>Permutation makes position part of the geometry: {@code window(A,B,C)} is quasi-orthogonal to
 * {@code window(C,B,A)}, so order is preserved inside a single static vector &mdash; no recurrence,
 * no floats. Because permutation distributes exactly over the majority bundle, the word at any slot
 * {@code j} is recovered by de-permuting the whole window and cleaning up against the vocabulary:
 * {@code recover(window, j) = Lexicon.nearest( &rho;^{-j}(window) )}. The target word re-aligns to
 * itself (~0.75 similarity inside a 3-bundle) while the others stay permuted into ~0.5 noise, so the
 * cleanup snaps to the right word even over a vocabulary of tens of thousands &mdash; one XOR-class
 * operation plus one nearest-neighbour scan, never a joint search.</p>
 *
 * <p>Kept deliberately small (3 words): that sits under the Resonator's ~4-factor frustration
 * ceiling and matches the ~3-4 chunk span of working memory. Longer text is handled by sliding the
 * window one word at a time.</p>
 */
public final class SequenceWindow {

    private SequenceWindow() { }

    /** Encode an ordered window of words into one position-stamped hypervector. */
    public static Hypervector encode(Lexicon lex, String... words) {
        Hypervector[] terms = new Hypervector[words.length];
        for (int i = 0; i < words.length; i++) {
            terms[i] = lex.encode(words[i]).permute(i); // rho^i stamps position i
        }
        return Hypervector.bundle(terms);
    }

    /** Recover the word at slot {@code j}: de-permute, then clean up against the vocabulary. */
    public static ItemMemory.Match recover(Lexicon lex, Hypervector window, int j) {
        return lex.nearest(window.permute(-j));
    }
}
