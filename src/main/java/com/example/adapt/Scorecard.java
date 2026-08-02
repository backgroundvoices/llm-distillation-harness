package com.example.adapt;

import java.util.List;
import java.util.Map;

/**
 * What one model scored on the held-out set.
 *
 * <p>Accuracy alone cannot justify distillation — a smaller model is only worth shipping
 * if it is cheaper or faster by more than it is worse, so the quality and the cost of a
 * decision are measured in the same pass and reported together.
 *
 * @param model        which model produced this
 * @param n            held-out examples scored
 * @param accuracy     exact-match against constructed ground truth, 0.0–1.0
 * @param byExpected   per-label breakdown, to expose a model that is right only on the easy class
 * @param misses       the actual wrong answers, capped for readability
 * @param meanMillis   mean end-to-end latency per decision
 * @param p50Millis    median latency
 * @param p95Millis    tail latency — the number an SLA is written against
 * @param costPer1kUsd compute cost of 1,000 decisions at {@link #COMPUTE_USD_PER_HOUR}
 */
public record Scorecard(
        String model,
        int n,
        double accuracy,
        Map<TriageDecision.Action, String> byExpected,
        List<String> misses,
        long meanMillis,
        long p50Millis,
        long p95Millis,
        double costPer1kUsd) {

    /**
     * Both models run locally and free, so a dollar figure needs a stated assumption:
     * this is roughly a small on-demand cloud CPU instance. The absolute number is only
     * as good as this rate — the ratio between the two models is the real result, and it
     * holds whatever the rate is.
     */
    public static final double COMPUTE_USD_PER_HOUR = 0.10;

    public static double costPer1k(long meanMillis) {
        return meanMillis / 1000.0 * 1_000 / 3_600.0 * COMPUTE_USD_PER_HOUR;
    }

    public String pretty() {
        StringBuilder sb = new StringBuilder();
        sb.append("── scorecard: ").append(model).append(" ──\n");
        sb.append(String.format("  accuracy       %.0f%%  (%d held-out examples)%n", accuracy * 100, n));
        sb.append("  by expected    ").append(byExpected).append("\n");
        sb.append(String.format("  latency        mean %dms · p50 %dms · p95 %dms%n",
                meanMillis, p50Millis, p95Millis));
        sb.append(String.format("  cost / 1k      $%.4f  (at $%.2f/compute-hour)%n",
                costPer1kUsd, COMPUTE_USD_PER_HOUR));
        if (!misses.isEmpty()) {
            sb.append("  misses\n");
            for (String miss : misses) {
                sb.append("    - ").append(miss).append("\n");
            }
        }
        return sb.toString();
    }
}
