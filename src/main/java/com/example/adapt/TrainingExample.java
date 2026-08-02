package com.example.adapt;

import java.util.List;

/** One chat-formatted training row, serialised as a single JSONL line for the trainer. */
public record TrainingExample(List<ChatTurn> messages) {

    /** A single turn in the chat template the student is trained against. */
    public record ChatTurn(String role, String content) {
    }
}
