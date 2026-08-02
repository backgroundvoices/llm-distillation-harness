package com.example.adapt;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import com.example.adapt.TrainingExample.ChatTurn;

import tools.jackson.databind.ObjectMapper;

/**
 * Runs the teacher over the training split and writes the distillation set.
 *
 * <p>Two decisions shape what comes out of here.
 *
 * <p><b>Rejection sampling.</b> A teacher output is kept only when it matches the
 * constructed ground truth. Distilling raw teacher output would teach the student the
 * teacher's mistakes as diligently as its successes; since the generator already knows
 * the right answer, discarding the wrong ones costs nothing but training rows and buys a
 * student that can, in principle, exceed the teacher it learned from.
 *
 * <p><b>The student's prompt, the teacher's answer.</b> Each row pairs the teacher's
 * reasoned output with the <i>student's</i> short system prompt — not the long rule list
 * the teacher needed to produce it. That pairing is the distillation: the rules stop
 * being instructions resent on every call and become weights.
 */
@Service
public class TeacherLabeler {

    private static final Logger log = LoggerFactory.getLogger(TeacherLabeler.class);

    private final TriageClassifier classifier;
    private final ObjectMapper mapper;

    public TeacherLabeler(TriageClassifier classifier, ObjectMapper mapper) {
        this.classifier = classifier;
        this.mapper = mapper;
    }

    public LabelingSummary label(List<LabeledTransaction> split, Path output) {
        List<TrainingExample> kept = new ArrayList<>(split.size());

        for (int i = 0; i < split.size(); i++) {
            LabeledTransaction example = split.get(i);
            TriageDecision decision = classifier.classify(example.transaction(), ModelUnderTest.TEACHER).decision();

            if (decision.action() == example.expected()) {
                kept.add(toTrainingExample(example, decision));
            } else {
                log.info("dropping teacher miss: id={} expected={} got={}",
                        example.id(), example.expected(), decision.action());
            }
            if ((i + 1) % 25 == 0) {
                log.info("teacher progress: labeled={}/{} kept={}", i + 1, split.size(), kept.size());
            }
        }

        write(kept, output);
        return new LabelingSummary(split.size(), kept.size(), split.size() - kept.size(), output);
    }

    private TrainingExample toTrainingExample(LabeledTransaction example, TriageDecision decision) {
        return new TrainingExample(List.of(
                new ChatTurn("system", ModelUnderTest.STUDENT.system()),
                new ChatTurn("user", "Transaction:\n" + example.transaction()),
                new ChatTurn("assistant", mapper.writeValueAsString(decision))));
    }

    private void write(List<TrainingExample> examples, Path output) {
        try {
            Files.createDirectories(output.getParent());
            try (Writer writer = Files.newBufferedWriter(output, StandardCharsets.UTF_8)) {
                for (TrainingExample example : examples) {
                    writer.write(mapper.writeValueAsString(example));
                    writer.write('\n');
                }
            }
        } catch (IOException e) {
            throw new UncheckedIOException("failed writing training data to " + output.toAbsolutePath(), e);
        }
    }
}
