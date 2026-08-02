package com.example.adapt;

/**
 * A decision and how long the call took.
 *
 * <p>Latency is captured at the call site rather than derived later: the whole point of
 * distillation is trading a little accuracy for a lot of speed, and a number nobody
 * measured is not a trade you can defend.
 */
public record TimedDecision(TriageDecision decision, long latencyMillis) {
}
