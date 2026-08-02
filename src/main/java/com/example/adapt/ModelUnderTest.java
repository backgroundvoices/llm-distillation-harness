package com.example.adapt;

/**
 * A model plus the prompt it needs to do the task.
 *
 * <p>The two are bound together on purpose. Distillation moves knowledge out of the
 * prompt and into the weights, so the teacher and the student do not need the same
 * instructions: the teacher has to be told the triage rules every single call, while the
 * student was trained on them and only needs to be told the output shape. That
 * difference is not incidental — the prompt the teacher must resend on every request is
 * a per-call input-token cost the student simply does not pay.
 *
 * @param name        label for the scorecard
 * @param ollamaModel the tag Ollama serves it under
 * @param system      the system prompt this model needs
 */
public record ModelUnderTest(String name, String ollamaModel, String system) {

    /**
     * The teacher: a general 3B model steered entirely by prompt. The student is
     * distilled from this exact behaviour, so editing these rules means distilling from
     * something else — retrain after any change here.
     *
     * <p>The closing field contract is not decoration. Left to itself this model answers
     * with {@code {"classification": ...}}, and the student answers with
     * {@code {"action": ...}} because that is what it was trained to emit. The generalist
     * has to be told the schema on every call; the specialist knows it. That is the same
     * asymmetry as the rules themselves, and it is billed the same way — in input tokens.
     */
    public static final ModelUnderTest TEACHER = new ModelUnderTest("teacher-qwen2.5:3b", "qwen2.5:3b", """
            You are a fraud-triage engine. Classify the transaction as approve, review,
            or block, and give a one-sentence rationale citing the signals you used.
            Rules:
            - block on strong fraud signals: high velocity (several purchases in minutes),
              gift cards, or card-not-present shipping to a new or foreign address.
            - review on moderate uncertainty: an unfamiliar merchant, a larger-than-usual
              amount, or card-not-present without 3-D Secure — but no strong signal.
            - approve routine, in-pattern purchases (usual merchants, chip present, small
              amounts, billing-address shipping).
            Respond with a JSON object containing exactly two fields: "action", one of
            "approve", "review" or "block"; and "rationale", one sentence.""");

    /** The student: a 0.5B model that learned the rules, so the prompt is just the task. */
    public static final ModelUnderTest STUDENT = new ModelUnderTest("student-qwen2.5:0.5b-lora",
            "fraud-triage-student", """
                    You are a fraud-triage engine. Classify the transaction as approve, review,
                    or block, and give a one-sentence rationale.""");
}
