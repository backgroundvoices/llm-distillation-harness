package com.example.adapt;

import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;

import org.springframework.stereotype.Service;

import com.example.adapt.TriageDecision.Action;

/**
 * Scores a model on the held-out set: quality and cost in one pass.
 *
 * <p>The system under test is a whole model rather than a prompt, but nothing here knows
 * that: swap {@link ModelUnderTest} for any pair of models that turn an input into a
 * checkable output and the harness is unchanged.
 */
@Service
public class Evaluator {

    /** Enough misses to see the pattern, not so many that the scorecard is unreadable. */
    private static final int MAX_REPORTED_MISSES = 8;

    private final TriageClassifier classifier;

    public Evaluator(TriageClassifier classifier) {
        this.classifier = classifier;
    }

    public Scorecard evaluate(ModelUnderTest model, List<LabeledTransaction> heldOut) {
        int correct = 0;
        Map<Action, int[]> perExpected = new EnumMap<>(Action.class); // [correct, total]
        List<String> misses = new ArrayList<>();
        List<Long> latencies = new ArrayList<>(heldOut.size());

        for (LabeledTransaction example : heldOut) {
            TimedDecision timed = classifier.classify(example.transaction(), model);
            latencies.add(timed.latencyMillis());

            int[] tally = perExpected.computeIfAbsent(example.expected(), action -> new int[2]);
            tally[1]++;
            if (timed.decision().action() == example.expected()) {
                correct++;
                tally[0]++;
            } else if (misses.size() < MAX_REPORTED_MISSES) {
                misses.add(example.id() + ": expected " + example.expected()
                        + ", got " + timed.decision().action());
            }
        }

        Map<Action, String> byExpected = new EnumMap<>(Action.class);
        perExpected.forEach((action, tally) -> byExpected.put(action, tally[0] + "/" + tally[1]));

        Collections.sort(latencies);
        long meanMillis = Math.round(latencies.stream().mapToLong(Long::longValue).average().orElseThrow());

        return new Scorecard(
                model.name(),
                heldOut.size(),
                correct / (double) heldOut.size(),
                byExpected,
                misses,
                meanMillis,
                percentile(latencies, 0.50),
                percentile(latencies, 0.95),
                Scorecard.costPer1k(meanMillis));
    }

    /** Nearest-rank percentile over an already-sorted list. */
    private static long percentile(List<Long> sortedLatencies, double fraction) {
        int index = (int) Math.ceil(fraction * sortedLatencies.size()) - 1;
        return sortedLatencies.get(Math.max(0, Math.min(index, sortedLatencies.size() - 1)));
    }
}
