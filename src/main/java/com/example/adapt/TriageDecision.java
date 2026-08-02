package com.example.adapt;

/** A triage decision, from either the teacher or the distilled student. */
public record TriageDecision(Action action, String rationale) {

    public enum Action {
        approve,
        review,
        block
    }
}
