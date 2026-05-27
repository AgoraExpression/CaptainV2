package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Seq frontier -- the generalizing predictor (the only thing that can beat the sparsity wall). When a
 * literal word-context was never seen on held-out text, back off not to a SHORTER literal context but
 * to the CLASS-abstracted context: the (region of the previous word(s)) -> next word. Classes recur
 * constantly, so an unseen "old grey florgle ->" still matches the seen "[adj][adj][noun] ->". This is
 * the cheap, integer realization of SDM-style generalization across similar contexts.
 *
 * <p>Held-out next-word top-1/top-5. Baseline: pure word-bigram (the ~10% wall). Candidate: a full
 * generalizing backoff: word-trigram -&gt; word-bigram -&gt; region-trigram -&gt; region-bigram -&gt; unigram.</p>
 */
public final class SeqGeneralize {

    static final int MIN = 2;

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        List<String> toks = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        SemanticMemory sm = new SemanticMemory(2048, 20260521L, 2);
        sm.train(toks, 8);
        SemanticReactor r = new SemanticReactor(sm);
        r.build(toks, 0.58);
        int K = r.regionCount(), OOV = K;

        int n = toks.size(), split = (int) (n * 0.9);
        int[] reg = new int[n];
        for (int i = 0; i < n; i++) { int g = r.regionOf(toks.get(i)); reg[i] = g < 0 ? OOV : g; }

        Map<String, Map<String,Integer>> wBi = new HashMap<>(), wTri = new HashMap<>();
        Map<String, Map<String,Integer>> rBi = new HashMap<>(), rTri = new HashMap<>();
        Map<String,Integer> uni = new HashMap<>();
        for (int i = 0; i < split; i++) {
            String w = toks.get(i); uni.merge(w, 1, Integer::sum);
            if (i >= 1) {
                put(wBi, toks.get(i-1), w);
                put(rBi, "" + reg[i-1], w);
            }
            if (i >= 2) {
                put(wTri, toks.get(i-2) + "|" + toks.get(i-1), w);
                put(rTri, reg[i-2] + "|" + reg[i-1], w);
            }
        }
        String uniTop = top1(uni);

        int total=0, biHit=0, biTop5=0, genHit=0, genTop5=0;
        int[] srcUse = new int[5]; // which tier fired: 0 wTri,1 wBi,2 rTri,3 rBi,4 uni
        for (int i = split; i < n; i++) {
            if (i < 2) continue;
            String truth = toks.get(i); total++;

            Map<String,Integer> wb = wBi.get(toks.get(i-1));
            String bp = top1OrNull(wb); if (bp == null) bp = uniTop;
            if (bp.equals(truth)) biHit++;
            if (wb != null ? inTop(wb, truth, 5) : truth.equals(uniTop)) biTop5++;

            // generalizing backoff
            Map<String,Integer> chosen; int tier;
            Map<String,Integer> wt = wTri.get(toks.get(i-2) + "|" + toks.get(i-1));
            Map<String,Integer> rt = rTri.get(reg[i-2] + "|" + reg[i-1]);
            Map<String,Integer> rb = rBi.get("" + reg[i-1]);
            if (sum(wt) >= MIN) { chosen = wt; tier = 0; }
            else if (sum(wb) >= MIN) { chosen = wb; tier = 1; }
            else if (sum(rt) >= MIN) { chosen = rt; tier = 2; }
            else if (sum(rb) >= MIN) { chosen = rb; tier = 3; }
            else { chosen = null; tier = 4; }
            srcUse[tier]++;
            String gp = chosen != null ? top1(chosen) : uniTop;
            if (gp.equals(truth)) genHit++;
            if (chosen != null ? inTop(chosen, truth, 5) : truth.equals(uniTop)) genTop5++;
        }

        System.out.println("==================================================");
        System.out.println(" SEQ generalizing predictor -- held-out next-word");
        System.out.printf ("   %,d tokens, %d regions, %,d preds%n", n, K, total);
        System.out.println("==================================================");
        System.out.printf("   word-bigram (wall):          top-1 %5.2f%%   top-5 %5.1f%%%n", pct(biHit,total), pct(biTop5,total));
        System.out.printf("   GENERALIZING backoff:        top-1 %5.2f%%   top-5 %5.1f%%%n", pct(genHit,total), pct(genTop5,total));
        System.out.printf("   tiers used: wTri %.0f%%  wBi %.0f%%  rTri %.0f%%  rBi %.0f%%  uni %.0f%%%n",
                pct(srcUse[0],total), pct(srcUse[1],total), pct(srcUse[2],total), pct(srcUse[3],total), pct(srcUse[4],total));
        double lift = pct(genHit,total) - pct(biHit,total);
        System.out.printf("%n   generalizer vs bigram top-1: %+.2f points -> %s%n", lift,
                lift >= 1.0 ? "GENERALIZATION beats the wall" : lift > 0.1 ? "marginal" : "no gain");
    }

    private static void put(Map<String,Map<String,Integer>> m, String k, String w) {
        m.computeIfAbsent(k, x -> new HashMap<>()).merge(w, 1, Integer::sum);
    }
    private static int sum(Map<String,Integer> d){ int s=0; if(d!=null) for(int v:d.values()) s+=v; return s; }
    private static String top1(Map<String,Integer> d){ String b=null; int bc=-1; for(Map.Entry<String,Integer> e:d.entrySet()) if(e.getValue()>bc){bc=e.getValue(); b=e.getKey();} return b; }
    private static String top1OrNull(Map<String,Integer> d){ return d==null||d.isEmpty()?null:top1(d); }
    private static boolean inTop(Map<String,Integer> d, String t, int k){ if(d==null) return false; Integer v=d.get(t); if(v==null) return false; int b=0; for(int x:d.values()) if(x>v) b++; return b<k; }
    private static double pct(int a,int b){ return b==0?0:100.0*a/b; }
}
