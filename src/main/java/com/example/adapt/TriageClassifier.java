package com.example.adapt;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.ollama.api.OllamaChatOptions;
import org.springframework.stereotype.Service;

import tools.jackson.databind.ObjectMapper;

/**
 * Runs the triage task against whichever Ollama model it is handed.
 *
 * <p>One client, model chosen per call, so the teacher and the student go through
 * identical code with identical decoding settings. Anything else and a measured
 * difference between them could be an artefact of the harness rather than the models.
 *
 * <p><b>Why this parses the response by hand</b> rather than calling Spring AI's
 * {@code .entity()}. That helper appends a JSON-schema instruction block to the prompt,
 * which quietly breaks the premise of this experiment. A general model ignores the extra
 * text; a distilled 0.5B student trained on one exact prompt shape does not — it began
 * fencing its JSON in Markdown, and worse, returning decisions that contradicted their
 * own rationale ({@code block} justified by "routine purchase at familiar merchant").
 * Measuring that would have charged distillation for damage the harness caused.
 *
 * <p>So the prompt sent here is byte-identical to the one the student trained on, and
 * validity is enforced where it belongs — {@code spring.ai.ollama.chat.options.format=json}
 * constrains the decoder, making malformed JSON unreachable rather than merely discouraged.
 * Note that this must be set as a default option: provider-specific fields set on a
 * per-request builder do not survive Spring AI's merge with the defaults.
 */
@Service
public class TriageClassifier {

    private static final Logger log = LoggerFactory.getLogger(TriageClassifier.class);

    /** Greedy decoding: a scorecard that moves when nothing changed is not a scorecard. */
    private static final double TEMPERATURE = 0.0;

    /** A decision plus one sentence needs nowhere near this; it is a runaway guard. */
    private static final int MAX_OUTPUT_TOKENS = 200;

    /**
     * Retries cover transient Ollama failures — a dropped socket, a model still loading.
     * They cannot fix a bad response: decoding is greedy, so a malformed reply is
     * reproduced byte-for-byte on every attempt. That is the correct division of labour;
     * output shape is the decoder's job, not the retry loop's.
     */
    private static final int MAX_ATTEMPTS = 3;

    private final ChatClient chatClient;
    private final ObjectMapper mapper;

    public TriageClassifier(ChatModel chatModel, ObjectMapper mapper) {
        this.chatClient = ChatClient.builder(chatModel).build();
        this.mapper = mapper;
    }

    /**
     * Classifies one transaction, retrying transient Ollama failures before giving up.
     *
     * @throws IllegalStateException if every attempt fails, carrying the last error
     */
    public TimedDecision classify(String transaction, ModelUnderTest model) {
        RuntimeException lastError = null;

        for (int attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
            long startNanos = System.nanoTime();
            try {
                String json = chatClient.prompt()
                        .options(OllamaChatOptions.builder()
                                .model(model.ollamaModel())
                                .temperature(TEMPERATURE)
                                .numPredict(MAX_OUTPUT_TOKENS))
                        .system(model.system())
                        .user("Transaction:\n" + transaction)
                        .call()
                        .content();

                TriageDecision decision = parse(json, model);

                return new TimedDecision(decision, (System.nanoTime() - startNanos) / 1_000_000L);
            } catch (RuntimeException e) {
                lastError = e;
                log.warn("triage call failed, retrying: model={} attempt={}/{} transaction={} error={}",
                        model.ollamaModel(), attempt, MAX_ATTEMPTS, transaction, e.toString());
            }
        }

        throw new IllegalStateException(
                "triage failed after " + MAX_ATTEMPTS + " attempts: model=" + model.ollamaModel()
                        + " transaction=" + transaction,
                lastError);
    }

    /**
     * Parses a decision, rejecting one whose action is absent.
     *
     * <p>Jackson is happy to bind {@code {"classification": "approve"}} to a decision with
     * a null action, and a null action silently loses every comparison it is put through.
     * That produced a complete, plausible scorecard reading 0% on all 120 examples and
     * every class — a number with no defect in it anywhere, describing nothing. An
     * unreadable answer is a failure and has to be raised as one.
     */
    private TriageDecision parse(String json, ModelUnderTest model) {
        TriageDecision decision = mapper.readValue(json, TriageDecision.class);
        if (decision.action() == null) {
            throw new IllegalStateException(
                    "no 'action' field in response: model=" + model.ollamaModel() + " response=" + json);
        }
        return decision;
    }
}
