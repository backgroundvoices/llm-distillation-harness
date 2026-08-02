package com.example.adapt;

import static org.assertj.core.api.Assertions.assertThat;

import java.net.InetSocketAddress;
import java.net.Socket;
import java.util.List;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.ActiveProfiles;

/**
 * The claim of this repo, as a test — real calls to both models, no mocks.
 *
 * <p>It asserts the two halves of the distillation trade separately, because only
 * together do they justify shipping a smaller model: the student must still be usefully
 * accurate, <i>and</i> it must actually be faster than the teacher it replaces. A student
 * that is quick and wrong, or accurate and no cheaper, is not worth the pipeline.
 *
 * <p>Deliberately a smaller slice than the full evaluation: this is a build gate, not the
 * scorecard, and both models are being driven on CPU.
 */
@SpringBootTest
@ActiveProfiles("test")
class DistillationTest {

    /** Enough to catch a broken or untrained student, few enough to finish on CPU. */
    private static final int SAMPLE_SIZE = 24;

    private static final long SAMPLE_SEED = 4242L;

    /**
     * A floor, not a target. A 0.5B student distilled from a few hundred rows is not
     * expected to match its teacher; it is expected to be far better than guessing, which
     * on three balanced classes is 33%.
     */
    private static final double ACCURACY_FLOOR = 0.60;

    @Autowired
    private Evaluator evaluator;

    @Test
    void studentIsUsefullyAccurateAndFasterThanTheTeacher() {
        Assumptions.assumeTrue(ollamaReachable(), "Ollama not reachable at 127.0.0.1:11434");

        List<LabeledTransaction> sample = TransactionGenerator.generate("smoke", SAMPLE_SIZE, SAMPLE_SEED);
        Scorecard student = evaluator.evaluate(ModelUnderTest.STUDENT, sample);
        Scorecard teacher = evaluator.evaluate(ModelUnderTest.TEACHER, sample);

        assertThat(student.n()).isEqualTo(sample.size());

        assertThat(student.accuracy())
                .as("the distilled student must clear the release floor on held-out data; misses=%s",
                        student.misses())
                .isGreaterThanOrEqualTo(ACCURACY_FLOOR);

        assertThat(student.meanMillis())
                .as("distillation is only worth it if the student is actually cheaper to run")
                .isLessThan(teacher.meanMillis());
    }

    private static boolean ollamaReachable() {
        try (Socket socket = new Socket()) {
            socket.connect(new InetSocketAddress("127.0.0.1", 11434), 1500);
            return true;
        } catch (Exception e) {
            return false;
        }
    }
}
