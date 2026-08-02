package com.example.adapt;

/**
 * The definition of a dataset split. The seed is the contract: these three fields
 * reproduce a split exactly, so the JSON written to {@code data/} is an inspectable
 * artefact rather than an input, and nothing drifts if that file is edited or deleted.
 *
 * @param idPrefix prefix for generated ids
 * @param count    number of transactions, balanced across the three actions
 * @param seed     reproducibility seed
 */
public record DatasetSpec(String idPrefix, int count, long seed) {

    /** Distillation data: teacher-labeled, never used for scoring. */
    public static final DatasetSpec TRAIN = new DatasetSpec("train", 450, 20260801L);

    /**
     * Held-out scoring data, generated from a different seed so no eval transaction is
     * one the student was trained on.
     */
    public static final DatasetSpec EVAL = new DatasetSpec("eval", 120, 99991L);
}
