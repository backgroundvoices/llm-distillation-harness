package com.example.adapt;

import java.nio.file.Path;
import java.util.List;

import org.springframework.boot.CommandLineRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Profile;

/**
 * Two commands, run in order:
 *
 * <pre>
 *   ./gradlew bootRun --args='distill'    teacher labels the training split -> data/train.jsonl
 *   ./gradlew bootRun --args='evaluate'   teacher vs student on the held-out set
 * </pre>
 *
 * <p>Between the two, {@code training/} fine-tunes the student on that JSONL and
 * registers it with Ollama — the one step Java cannot do, because LoRA training exists
 * only in the Python ecosystem.
 */
@SpringBootApplication
public class AdaptationApplication {

    private static final Path TRAINING_DATA = Path.of("data", "train.jsonl");

    public static void main(String[] args) {
        SpringApplication.run(AdaptationApplication.class, args);
    }

    @Bean
    @Profile("!test")
    CommandLineRunner cli(TeacherLabeler labeler, Evaluator evaluator) {
        return args -> {
            if (args.length != 1) {
                throw new IllegalArgumentException("usage: bootRun --args='distill' | --args='evaluate'");
            }
            switch (args[0]) {
                case "distill" -> distill(labeler);
                case "evaluate" -> evaluate(evaluator);
                default -> throw new IllegalArgumentException(
                        "unknown command '" + args[0] + "', expected 'distill' or 'evaluate'");
            }
        };
    }

    private static void distill(TeacherLabeler labeler) {
        List<LabeledTransaction> split = TransactionGenerator.generate(
                DatasetSpec.TRAIN.idPrefix(), DatasetSpec.TRAIN.count(), DatasetSpec.TRAIN.seed());

        System.out.printf("%nteacher labeling %d transactions — this is the slow step%n", split.size());
        LabelingSummary summary = labeler.label(split, TRAINING_DATA);

        System.out.printf("""
                %nteacher-labeled training set written to %s
                  kept     %d rows (teacher agreed with ground truth)
                  dropped  %d rows (teacher was wrong — not taught to the student)
                  teacher accuracy on the training split: %.0f%%

                next: cd training && ./distill.sh
                %n""",
                summary.output(), summary.kept(), summary.dropped(), summary.teacherAccuracy() * 100);
    }

    private static void evaluate(Evaluator evaluator) {
        List<LabeledTransaction> heldOut = TransactionGenerator.generate(
                DatasetSpec.EVAL.idPrefix(), DatasetSpec.EVAL.count(), DatasetSpec.EVAL.seed());

        System.out.printf("%nscoring %d held-out transactions against both models...%n%n", heldOut.size());
        Scorecard teacher = evaluator.evaluate(ModelUnderTest.TEACHER, heldOut);
        Scorecard student = evaluator.evaluate(ModelUnderTest.STUDENT, heldOut);

        System.out.println(teacher.pretty());
        System.out.println(student.pretty());

        System.out.printf("""
                ── distillation trade ──
                  accuracy   %+.0f points   (%.0f%% -> %.0f%%)
                  p95        %.1fx faster   (%dms -> %dms)
                  cost/1k    %.0f%% cheaper  ($%.4f -> $%.4f)
                %n""",
                (student.accuracy() - teacher.accuracy()) * 100,
                teacher.accuracy() * 100, student.accuracy() * 100,
                teacher.p95Millis() / (double) student.p95Millis(),
                teacher.p95Millis(), student.p95Millis(),
                (1 - student.costPer1kUsd() / teacher.costPer1kUsd()) * 100,
                teacher.costPer1kUsd(), student.costPer1kUsd());
    }
}
