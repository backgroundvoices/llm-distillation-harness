package com.example.adapt;

import java.nio.file.Path;

/**
 * What the teacher produced.
 *
 * <p>{@code kept / total} is also a free read on the teacher's own accuracy over the
 * training split, which is worth knowing before trusting anything distilled from it.
 *
 * @param total   transactions sent to the teacher
 * @param kept    teacher outputs that matched the constructed ground truth
 * @param dropped teacher outputs discarded because the teacher got the label wrong
 * @param output  the JSONL file handed to the Python trainer
 */
public record LabelingSummary(int total, int kept, int dropped, Path output) {

    public double teacherAccuracy() {
        return kept / (double) total;
    }
}
