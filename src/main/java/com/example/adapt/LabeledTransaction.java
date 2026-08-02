package com.example.adapt;

/**
 * One transaction and the action that is correct for it.
 *
 * <p>The label comes from the template that produced the text (see
 * {@link TransactionGenerator}), never from a model. That independence is what makes a
 * teacher-vs-student comparison meaningful: if the teacher had labeled the eval set it
 * would score 100% by definition and the student could only ever look worse.
 */
public record LabeledTransaction(String id, String transaction, TriageDecision.Action expected) {
}
